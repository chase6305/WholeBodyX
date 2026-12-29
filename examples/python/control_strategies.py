"""Compare task conflicts and joint previews using only the core dependencies."""

import argparse
import json

import numpy as np

from wholebodyx import (BackendRegistry, FrameTrackingMPC, JointLimits, JointTrajectory, LinearTask,
                       RobotState, VelocitySession)
from wholebodyx.experiments import INITIAL_Q
from wholebodyx.model import PlanarDualArm
from wholebodyx.simulation import JointIntegrator
from wholebodyx.tasks import FramePositionTask


def task_commands(tasks):
    """Compare controllers on identical requests for one joint."""
    registry = BackendRegistry()
    limits = JointLimits([-2.], [2.], [1.])
    state = RobotState([0.], [0.])
    commands = {}
    for name in ("python", "hierarchical", "minimax", "huber", "task-scaling"):
        controller = registry.create_controller(name, limits)
        result = controller.step(state, tasks, .02)
        if result.command is None:
            raise RuntimeError(result.solver.detail)
        commands[name] = float(result.command.velocity[0])
    return commands


def task_conflict():
    return task_commands([LinearTask([[1.]], [1.], 4.), LinearTask([[1.]], [-1.])])


def task_outlier():
    return task_commands([LinearTask([[1.]], [v]) for v in (.1, .1, 10.)])


def preserve_direction():
    """Two outputs share three joints with different speed limits."""
    limits = JointLimits([-1.]*3, [1.]*3, [.2, 1., .8])
    task = LinearTask([[1., 1., 0.], [0., 0., 1.]], [2., 1.])
    state = RobotState([0.]*3, [0.]*3)
    registry = BackendRegistry()
    results = {}
    for name in ("python", "task-scaling"):
        controller = registry.create_controller(name, limits)
        result = controller.step(state, [task], .02)
        if result.command is None:
            raise RuntimeError(result.solver.detail)
        velocity = result.command.velocity
        results[name] = {
            "velocity_rad_s": velocity.tolist(),
            "task_output": (task.jacobian @ velocity).tolist(),
        }
        if name == "task-scaling":
            results[name]["scale"] = controller.last_scale
    return results


def rest_target():
    """Use the same six intervals to approach a point with or without rest."""
    limits = JointLimits([-1., -2.], [1., 1.], [1., 2.], [4., 10.])
    state = RobotState([0., 0.], [0., 0.])
    results = {}
    registry = BackendRegistry()
    for name in ("python", "stopping", "reach"):
        planner = registry.create_planner(name, limits, horizon=6, dt=.1)
        result = planner.solve(state, [.32, .1])
        if result.plan is None:
            raise RuntimeError(result.solver.detail)
        results[name] = {
            "final_position_rad": result.plan.positions[-1].tolist(),
            "velocities_rad_s": result.plan.velocities.tolist(),
        }
    return results


def retract(backend):
    """Two straight arms have no first-order velocity towards these targets."""
    model, dt = PlanarDualArm(), .05
    frames = ("left_ee", "right_ee")
    targets = np.array([[.65, .4, 0.], [.63, -.4, 0.]])
    state = RobotState(np.zeros(6), np.zeros(6))
    initial = model.frame_kinematics(state.q[None], frames)[0][0]
    controller = BackendRegistry().create_controller(backend, model.limits)
    tasks = [FramePositionTask(f, p).linearize(model, state) for f, p in zip(frames, targets)]
    baseline = controller.step(state, tasks, dt)
    if baseline.command is None:
        raise RuntimeError(baseline.solver.detail)
    controller.reset()
    driver = JointIntegrator(model.limits, state, control_dt=dt)
    planner = FrameTrackingMPC(model, frames, horizon=20, dt=dt)
    commands = [state.v]
    for _ in range(60):
        state = driver.read()
        outcome = planner.solve_positions(state, targets)
        if outcome.plan is None:
            raise RuntimeError(outcome.solver.detail)
        track = LinearTask(np.eye(6), outcome.plan.velocities[0])
        step = controller.step(state, [track], dt)
        if step.command is None:
            raise RuntimeError(step.solver.detail)
        driver.write(step.command, dt)
        commands.append(step.command.velocity)
    points = model.frame_kinematics(driver.read().q[None], frames)[0][0]
    return {
        "local_peak_speed_rad_s": float(np.max(abs(baseline.command.velocity))),
        "initial_distances_m": np.linalg.norm(initial - targets, axis=1).tolist(),
        "final_distances_m": np.linalg.norm(points - targets, axis=1).tolist(),
        "peak_speed_rad_s": float(np.max(np.abs(commands))),
        "peak_acceleration_rad_s2": float(np.max(np.abs(np.diff(commands, axis=0))) / dt),
    }


def position_at(stamp):
    # Both arms sweep out and back. Hold still beyond the final target.
    phase = min(stamp, 4.) * np.pi / 2.
    sweep = 1. - np.cos(phase * np.array([1., 2., 3.]))
    offset = np.array([.24, -.18, .10]) * sweep
    return np.asarray(INITIAL_Q) + np.r_[offset, -offset]


def track(name, controller_name):
    model = PlanarDualArm()
    dt, horizon = .02, 20
    driver = JointIntegrator(model.limits, RobotState(INITIAL_Q, np.zeros(6)), control_dt=dt)
    registry = BackendRegistry()
    controller = registry.create_controller(controller_name, model.limits)
    if name == "full":
        # A position-only preview with one free command per interval.
        planner = registry.create_planner("blocked", model.limits, dt=dt, horizon=horizon,
                                          block_lengths=(1,) * horizon)
    else:
        planner = registry.create_planner(name, model.limits, dt=dt, horizon=horizon)
    session = VelocitySession(model, driver, controller, dt, planner=planner)
    session.reset()
    trajectory = JointTrajectory(position_at)
    errors, commands, terminal = [], [np.zeros(6)], []
    for _ in range(200):
        step = session.step(trajectory)
        state = driver.read()
        errors.append(state.q - trajectory.sample(state.stamp))
        commands.append(state.v)
        if step.reference.replanned:
            terminal.append(np.max(np.abs(session.plan.velocities[-1])))
    changes = np.diff(commands, axis=0)
    return {
        "decisions": len(planner.block_lengths) * 6,
        "replans": len(terminal),
        "joint_rms_rad": float(np.sqrt(np.mean(np.square(errors)))),
        "delta_v_rms_rad_s": float(np.sqrt(np.mean(changes**2))),
        "peak_terminal_rad_s": float(max(terminal)),
        "peak_speed_rad_s": float(np.max(np.abs(commands))),
        "peak_acceleration_rad_s2": float(np.max(np.abs(changes)) / dt),
    }


def run(backend="python"):
    names = ("full", "smooth", "blocked", "stopping", "feedforward")
    return {
        "conflict_velocity_rad_s": task_conflict(),
        "outlier_velocity_rad_s": task_outlier(),
        "direction": preserve_direction(),
        "rest_target": rest_target(),
        "retract": retract(backend),
        "tracking_wbc": backend,
        "tracking": {name: track(name, backend) for name in names},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BackendRegistry().names("controller"), default="python")
    print(json.dumps(run(parser.parse_args().backend), indent=2, allow_nan=False))
