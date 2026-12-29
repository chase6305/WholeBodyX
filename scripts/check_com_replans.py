"""Replay periodic CoM replanning with ideal tracking and changing targets.

Timing covers manager.update, including validation and any solver retries.
The optional outside workload deliberately requests unreachable positions.
A rejected plan stops that case and is recorded in the output.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from wholebodyx import CoMReference, CoMReferenceManager, CoMState
from wholebodyx.centroidal import CoMPreviewMPC


def replay(horizon, mode, dt, count, capture_reserve=0.):
    support = [[-.12, -.09], [-.12, .09], [.12, .09], [.12, -.09]]
    options = dict(capture_reserve=capture_reserve) if capture_reserve else {}
    planner = CoMPreviewMPC(support, .8, horizon=horizon, **options)
    manager = CoMReferenceManager(planner)
    state = CoMState([0., 0., .8], np.zeros(3), np.zeros(3), 0.)
    period = round(manager.replan_period / dt)
    timings = []
    violation = jump = 0.
    min_clearance = None
    failure = None
    for tick in range(count * period):
        t, k = state.stamp, len(timings)
        if mode == "circle":
            target = [.11 * np.cos(2.2 * t), .08 * np.sin(2.2 * t), .8]
        elif mode == "switch":
            target = [.082 * (-1)**(k // 10), .06 * (-1)**(k // 16), .8]
        else:
            target = [.13 * (-1)**(k // 20), .105 * (-1)**(k // 28), .8]
        command = CoMReference(target, t, t + dt)
        start = time.perf_counter_ns()
        update = manager.update(state, command, dt)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if not update.success or update.replanned != (tick % period == 0):
            failure = dict(tick=tick, detail=update.detail or "unexpected replan tick",
                           elapsed_ms=elapsed)
            break
        if update.replanned:
            timings.append(elapsed)
            error = planner.validate_plan(manager.plan)
            if not 0 <= error <= 1e-6:
                raise AssertionError((tick, error))
            violation = max(violation, error)
            states = manager.plan.states[1:]
            capture = states[:, 0] + np.sqrt(planner.height / planner.gravity) * states[:, 1]
            clearance = float(np.min(planner.offsets - capture @ planner.normals.T))
            min_clearance = clearance if min_clearance is None else min(min_clearance, clearance)
            jump = max(jump, float(np.abs(state.acceleration[:2] - manager.plan.states[0, 2]).max()))
        p, v, a = manager.plan.sample(t + dt)
        state = CoMState([*p, .8], [*v, 0.], [*a, 0.], t + dt)
    return dict(horizon=horizon, mode=mode, control_dt=dt, requested=count, replans=len(timings),
                capture_reserve=capture_reserve, min_predicted_capture_clearance=min_clearance,
                failure=failure, max_violation=violation, max_acceleration_jump=jump,
                direct=planner._direct_solves, interior=getattr(planner, "_interior_solves", 0),
                osqp_calls=planner._qp_solves, continuity_fallbacks=manager.continuity_fallbacks,
                replan_ms=dict(zip(("p50", "p95", "max"), np.percentile(timings, [50, 95, 100])))
                if timings else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", nargs="+", type=int, default=[20, 60, 100])
    parser.add_argument("--modes", nargs="+", choices=["circle", "switch", "outside"],
                        default=["circle", "switch"])
    parser.add_argument("--replans", type=int, default=120)
    parser.add_argument("--capture-reserve", type=float, default=0., help="extra inset in metres at each predicted knot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replans < 1:
        parser.error("--replans must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for n in args.horizons:
        for mode in args.modes:
            for dt in (.005, .01):
                row = replay(n, mode, dt, args.replans, args.capture_reserve)
                results.append(row)
                args.output.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
                print(json.dumps(row), flush=True)
    if any(row["failure"] for row in results):
        raise SystemExit(1)
