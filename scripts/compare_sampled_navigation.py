"""Compare fixed and goal-aware clearance penalties on matched navigation problems."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/python"))
from sampled_navigation import GOAL, BallObstacle, trial


def compare(seed, cases):
    for i in range(cases):
        rng = np.random.default_rng([seed, i])
        center = rng.uniform([.05, -.12], [.18, .12]).round(5)
        gap = float(rng.uniform(.003, .065))
        radius = float(np.linalg.norm(GOAL - center) - gap - .03)
        ball = BallObstacle(center, radius, padding=.03)
        for method in ("cem", "mppi"):
            for cap in (False, True):
                metrics, _ = trial(method, [ball], seed + i, cap_buffer=cap, steps=36)
                yield dict(case=i, seed=seed+i, center=center.tolist(), radius=radius,
                           gap_at_goal_mm=1000.*gap, method=method, cap_buffer=cap, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=29947)
    parser.add_argument("--cases", type=int, default=108)
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    for row in compare(args.seed, args.cases):
        print(json.dumps(row, allow_nan=False), flush=True)
