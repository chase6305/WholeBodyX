"""Track a two-hand midpoint while bounding motion in the left-hand frame."""

import json

import numpy as np

from wholebodyx import (
    BackendRegistry, FramePoint, LinearTask, RobotState, VelocityConstraint, VelocitySession,
)
from wholebodyx.model import PlanarDualArm
from wholebodyx.simulation import JointIntegrator


def trial(tolerance):
    model, dt = PlanarDualArm(), .02
    q0 = np.array([.3, -1.7, 1., -.3, 1.7, -1.])
    plant = JointIntegrator(model.limits, RobotState(q0, np.zeros(6)), control_dt=dt)
    point = FramePoint("right_ee", relative_to="left_ee")
    initial, _ = point.kinematics(model, q0)
    gain = 6.

    def midpoint(q):
        return .5 * (model.pose(q, "left_ee").translation + model.pose(q, "right_ee").translation)

    center = midpoint(q0)

    def goal(time):
        phase = time * np.pi / 2.
        offset = np.array([.04, .09, 0.])
        return center + offset*.5*(1. - np.cos(phase)), offset*(np.pi/4.)*np.sin(phase)

    def relative(state):
        position, jac = point.kinematics(model, state.q)
        return jac, gain*(initial - position)

    def constraints(state, dt):
        # Each axis allows tolerance m/s of deviation from the correction.
        jac, velocity = relative(state)
        return [VelocityConstraint(jac, velocity - tolerance, velocity + tolerance)]

    def tasks(model, state):
        target, velocity = goal(state.stamp)
        jac = .5 * (model.jacobian(state.q, "left_ee") + model.jacobian(state.q, "right_ee"))
        # The secondary posture preference tends to separate the two hands.
        posture = .5*(q0 - state.q) + np.array([.1, .08, 0., -.1, -.08, 0.])
        return [
            LinearTask(jac[:3], velocity + gain*(target - midpoint(state.q)), 10.),
            LinearTask(*relative(state)),
            LinearTask(np.eye(6), posture, .1),
        ]

    controller = BackendRegistry().create_controller(
        "constrained", model.limits, constraints=() if tolerance is None else constraints
    )
    session = VelocitySession(model, plant, controller, dt, task_factory=tasks)
    session.reset()
    rate_errors, point_errors, center_errors = [], [], []
    commands = [np.zeros(6)]
    for _ in range(200):
        jac, desired = relative(plant.read())
        command = session.step().command.velocity
        commands.append(command)
        rate_errors.append(jac @ command - desired)
        state = plant.read()
        actual, _ = point.kinematics(model, state.q)
        point_errors.append(np.linalg.norm(actual - initial))
        center_errors.append(np.linalg.norm(midpoint(state.q) - goal(state.stamp)[0]))
    return {
        "peak_axis_velocity_error_m_s": float(np.max(np.abs(rate_errors))),
        "peak_relative_error_mm": float(1000.*max(point_errors)),
        "peak_midpoint_error_mm": float(1000.*max(center_errors)),
        "peak_speed_rad_s": float(np.max(np.abs(commands))),
        "peak_acceleration_rad_s2": float(np.max(np.abs(np.diff(commands, axis=0))) / dt),
    }


def run():
    return {"soft": trial(None), "bounded": trial(.003), "equality": trial(0.)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
