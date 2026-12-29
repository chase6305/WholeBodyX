"""Exercise capture reserve with rotated polygons and repeated target reversals.

Each plan advances the exact model by one prediction interval. This checks
the planner independently of the faster command sampling in check_com_replans.
The output contains one JSON record per trajectory, including any first failure.
"""

import argparse
from itertools import product
import json
from pathlib import Path
from time import thread_time_ns

import numpy as np

from wholebodyx.centroidal import CoMPreviewMPC


def _support(edges, angle):
    if edges == 4:
        vertices = np.array([[-.12, -.09], [.12, -.09], [.12, .09], [-.12, .09]])
        c, s = np.cos(angle), np.sin(angle)
        return vertices @ [[c, s], [-s, c]]
    theta = np.arange(edges)*2*np.pi/edges + angle
    return np.column_stack((.15*np.cos(theta), .12*np.sin(theta)))


def _commands(rng, count):
    for step in range(count):
        k = step % 200
        if k in (0, 80):
            angle = rng.uniform(0., 2*np.pi)
        if k < 80:
            goal = (.18 if k < 40 else -.18) * np.array([np.cos(angle), np.sin(angle)])
        elif k < 150:
            phase = angle + (k-80)*.09
            goal = .165*np.array([np.cos(phase), np.sin(phase)])
        elif k % 5 == 0:
            goal = rng.uniform(-.165, .165, 2)
        yield goal


def replay(horizon, edges, dt, height, reserve, seed, count):
    rng = np.random.default_rng(seed)
    support = _support(edges, rng.uniform(-np.pi, np.pi))
    planner = CoMPreviewMPC(support, height, horizon=horizon, dt=dt, capture_reserve=reserve)
    initial = np.zeros((3, 2))
    timings = []
    violation = 0.
    clearance = None
    failure = None
    for k, goal in enumerate(_commands(rng, count)):
        targets = np.tile(goal, (horizon, 1))
        start = thread_time_ns()
        try:
            plan = planner.plan(*initial, targets, stamp=k*dt)
        except RuntimeError as exc:
            failure = dict(step=k, initial=initial.tolist(), goal=goal.tolist(), detail=str(exc))
            break
        timings.append((thread_time_ns() - start)/1e6)
        if not np.array_equal(plan.states[0], initial):
            raise AssertionError("discontinuous initial state")
        error = planner.validate_plan(plan)
        capture = plan.states[1:, 0] + np.sqrt(height / planner.gravity)*plan.states[1:, 1]
        distance = float((planner.offsets - capture @ planner.normals.T).min())
        if not 0 <= error <= 1e-6 or not distance >= reserve - 1e-6:
            raise AssertionError((k, error, distance))
        violation = max(violation, error)
        clearance = distance if clearance is None else min(clearance, distance)
        initial = plan.states[1]
    return dict(horizon=horizon, edges=edges, dt=dt, height=height, reserve=reserve,
                seed=seed, requested=count, completed=len(timings), failure=failure,
                max_violation=violation, min_capture_clearance=clearance,
                free=planner._direct_solves, interior=planner._interior_solves,
                backend=planner._qp_solves,
                cpu_ms=dict(zip(("p50", "p95", "p99", "max"),
                                np.percentile(timings, [50, 95, 99, 100]))) if timings else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 32, 60, 100])
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--replans", type=int, default=400)
    parser.add_argument("--output", type=Path, required=True, help="JSON Lines file")
    args = parser.parse_args()
    if args.seed < 0 or min(args.seeds, args.replans) < 1:
        parser.error("seed must be nonnegative and counts must be positive")
    if not all(2 <= n <= 100 for n in args.horizons):
        parser.error("horizons must be in [2, 100]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = product(range(args.seed, args.seed+args.seeds), (4, 3, 5, 8, 11),
                    (.1, .05, .15, .075), (.8, .55, 1.1), args.horizons, (.005, .001, .01))
    completed = failures = backend = 0
    with args.output.open("w") as stream:
        for seed, edges, dt, height, horizon, reserve in cases:
            row = replay(horizon, edges, dt, height, reserve, seed+100*edges, args.replans)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            completed += row["completed"]
            failures += int(row["failure"] is not None)
            backend += row["backend"]
    print(json.dumps(dict(completed=completed, failures=failures, backend=backend)))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
