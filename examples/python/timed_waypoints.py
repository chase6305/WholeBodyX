"""Reach three timed mirrored arm postures under bounded position perturbations."""

import argparse
import json

import numpy as np

from wholebodyx import (ConstrainedWBC, CorridorWBC, IntervalTask, JointCorridor, LinearTask,
                        MinimaxJointMPC, RobotState)
from wholebodyx.model import PlanarDualArm
from wholebodyx.simulation import JointIntegrator


DT, OFFSET = .02, .0005
PHASES = (20, 30, 30)
TIMES = np.cumsum(PHASES)
HOME = np.array([.4, -1., .2, -.4, 1., -.2])
PAIR = np.hstack((np.eye(3), np.eye(3)))


def references():
    """Interpolate from home to two opposite extremes and back to home."""
    parts = []
    for n, start, end in zip(PHASES, (0., 1., -1.), (1., -1., 0.)):
        t = np.arange(1, n+1)/n
        parts.append(start + (end-start)*(.5-.5*np.cos(np.pi*t)))
    amplitude = .165*np.array([.85, .7, 1., -.85, -.7, -1.])
    return HOME + np.concatenate(parts)[:, None]*amplitude


def _execute(limits, goals, offsets, *, policy=None, controller=None, mirror_tolerance=0.):
    if policy is None and controller is None:
        raise ValueError("choose a feedback policy or a task controller")
    plant = JointIntegrator(limits, RobotState(HOME, np.zeros_like(HOME)), control_dt=DT)
    q, v = [], [plant.read().v]
    for t, offset in enumerate(offsets):
        state = plant.read()
        if policy is None:
            previous = goals[t-1] if t else HOME
            target = (goals[t]-previous)/DT + 7.*(previous-state.q)
        else:
            command = policy.command(state)
            target = command.velocity
        if controller is not None:
            center = -(PAIR @ state.q)/DT
            if mirror_tolerance:
                half_width = mirror_tolerance/DT
                mirror = IntervalTask(PAIR, center-half_width, center+half_width)
            else:
                mirror = LinearTask(PAIR, center)
            posture = LinearTask(np.eye(len(target)), target)
            result = controller.step_levels(state, [[mirror], [posture]], DT)
            if result.solver.status == "infeasible":
                return {"status": "infeasible", "completed": t}
            if result.command is None:
                raise RuntimeError(result.solver.detail)
            command = result.command
        plant.write(command)
        plant.inject_configuration_offset(offset)
        q.append(plant.read().q)
        v.append(command.velocity)

    q, v = np.array(q), np.array(v)
    errors = abs(q-goals)
    metrics = {
        "status": "solved",
        "waypoint_errors_mrad": (1000.*errors[TIMES-1].max(axis=1)).tolist(),
        "peak_tracking_mrad": float(1000.*errors.max()),
        "tracking_rms_mrad": float(1000.*np.sqrt(np.mean(errors**2))),
        "mirror_rms_mrad": float(1000.*np.sqrt(np.mean((q @ PAIR.T)**2))),
        "terminal_speed_rad_s": float(abs(v[-1]).max()),
        "peak_speed_rad_s": float(abs(v).max()),
        "peak_acceleration_rad_s2": float(abs(np.diff(v, axis=0)).max()/DT),
    }
    if policy is not None:
        bound = policy.error_bounds*policy.error_profile
        if policy.error_limit is not None:
            bound = np.minimum(bound, policy.error_limit)
        if (errors > bound+1e-8).any():
            raise RuntimeError("tracking corridor exceeded")
        metrics["waypoint_bound_mrad"] = float(1000.*bound[TIMES-1].max())
        metrics["tracking_bounds_mrad"] = (1000.*bound.max(axis=0)).tolist()
    return metrics


def compare(backend, seeds, *, waypoint_scale=.04, tolerance=.001, mirror_tolerance=.001):
    """Prepare each plan once, then replay identical offsets across policies."""
    if any(not np.isfinite(t) or t < 0. for t in (tolerance, mirror_tolerance)):
        raise ValueError("expected nonnegative finite tolerances")
    if backend == "native":
        from wholebodyx.native import NativeJointCorridor, NativeMinimaxJointMPC
        corridor, planner = NativeJointCorridor, NativeMinimaxJointMPC
    elif backend == "python":
        corridor, planner = JointCorridor, MinimaxJointMPC
    else:
        raise ValueError("expected python or native")
    limits = PlanarDualArm().limits
    goals = references()
    # The fixed corridor constrains just the three observation times.
    lower = np.broadcast_to(limits.lower, goals.shape).copy()
    upper = np.broadcast_to(limits.upper, goals.shape).copy()
    lower[TIMES-1] = goals[TIMES-1]-tolerance
    upper[TIMES-1] = goals[TIMES-1]+tolerance
    timed = corridor(limits, lower, upper, DT, disturbance=OFFSET)
    policies = {
        "reactive": (None, ConstrainedWBC(limits)),
        "waypoints": (None, CorridorWBC(timed)),
    }
    cap = np.full(len(goals), np.inf)
    cap[TIMES-1] = tolerance
    for name, scale, deadline in (("uniform", 1., None), ("focused", waypoint_scale, None),
                                  ("deadline", 1., cap)):
        profile = np.ones(len(goals))
        profile[TIMES-1] = scale
        mpc = planner(limits, len(goals), DT, disturbance=OFFSET, error_profile=profile,
                      error_limit=deadline)
        result = mpc.solve_trajectory(RobotState(HOME, np.zeros_like(HOME)), goals)
        if not result.solver.success and result.solver.status != "infeasible":
            raise RuntimeError(result.solver.detail)
        policies[name] = (mpc, None)
        if name != "uniform":
            wbc = CorridorWBC(mpc.corridor) if mpc.corridor is not None else None
            policies[name+"_coordinated"] = (mpc, wbc)
            if name == "deadline":
                policies["deadline_band"] = (mpc, wbc)

    for seed in seeds:
        if seed is None:
            phase = .191*np.arange(len(goals))[:, None] + .83*np.arange(6)
            offsets = OFFSET*np.sign(np.cos(phase))
        else:
            offsets = np.random.default_rng(seed).choice([-OFFSET, OFFSET], goals.shape)
        results = {}
        for name, (policy, controller) in policies.items():
            if policy is not None and policy.corridor is None:
                results[name] = {"status": "infeasible", "completed": 0}
                continue
            if controller is not None:
                controller.reset()
            results[name] = _execute(
                limits, goals, offsets, policy=policy, controller=controller,
                mirror_tolerance=mirror_tolerance if name == "deadline_band" else 0.
            )
        yield seed, results


def run(backend="python", *, waypoint_scale=.04, seed=None, tolerance=.001, mirror_tolerance=.001):
    return next(compare(backend, [seed], waypoint_scale=waypoint_scale, tolerance=tolerance,
                        mirror_tolerance=mirror_tolerance))[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("python", "native"), default="python")
    parser.add_argument("--seed", type=int, help="use random disturbance signs")
    parser.add_argument("--cases", type=int, help="stream consecutive random seeds as JSON lines")
    parser.add_argument("--waypoint-scale", type=float, default=.04)
    parser.add_argument("--tolerance", type=float, default=.001, help="hard waypoint tolerance in rad")
    parser.add_argument("--mirror-tolerance", type=float, default=.001,
                        help="soft mirror tolerance in rad for the deadline_band policy")
    args = parser.parse_args()
    options = dict(waypoint_scale=args.waypoint_scale, tolerance=args.tolerance,
                   mirror_tolerance=args.mirror_tolerance)
    if args.cases is None:
        print(json.dumps(run(args.backend, seed=args.seed, **options), allow_nan=False, indent=2))
    else:
        if args.cases < 1:
            parser.error("--cases must be positive")
        start = args.seed or 0
        for seed, metrics in compare(args.backend, range(start, start+args.cases), **options):
            print(json.dumps(dict(seed=seed, backend=args.backend, **options, results=metrics),
                             allow_nan=False), flush=True)
