"""Replay a fixed H1 disturbance with uniform and knee-specific approach rates."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from compare_contact_wbc import trial, write_replay


KNEES = (("left_knee_joint", 3.), ("right_knee_joint", 3.))
# All profiles use the same physical bounds, except the last torque step limit.
PROFILES = {
    "uniform5": (5., (), .5),
    "uniform8": (8., (), .5),
    "knees": (8., KNEES, .5),
    "tight": (8., KNEES, .25),
}
CASES = 96


def scenarios():
    """Alternate 50 mm and sampled amplitudes, visiting each force-box corner four times."""
    rng = np.random.default_rng(824118)
    corners = list(product((-1., 1.), repeat=3))
    budget = np.array([1., 5., 3.])
    for i in range(CASES):
        direction = rng.uniform(-1., 1., 3) if i % 3 else corners[i//3 % len(corners)]
        amplitude = .05 if i % 2 == 0 else rng.uniform(.03, .05)
        start = .005*int(rng.integers(0, 1561))
        yield dict(amplitude=amplitude, push=budget*direction, budget=budget, push_start=start)


def compare(index, scenario, html=None):
    runs, results = [], []
    for profile, (rate, overrides, limit) in PROFILES.items():
        frames = [] if html is not None else None
        report = trial("priority", **scenario, reference="mpc", periodic_feedback=.1,
                       posture_radius=.5, posture_rate=rate, joint_rates=overrides,
                       torque_step_limit=limit, torque_step_weight=.1, frames=frames)
        report.update(case=index, profile=profile)
        if frames is not None:
            runs.append(dict(report=report, frames=frames))
        results.append(report)
    if html is not None:
        write_replay(html, runs)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, default=0, help="scenario index (0–95, default 0)")
    group.add_argument("--all", action="store_true", help="run all 384 trials sequentially")
    parser.add_argument("--html", type=Path, help="write a single scenario's offline replay")
    args = parser.parse_args()
    if not 0 <= args.case < CASES:
        parser.error(f"--case must be in [0, {CASES-1}]")
    if args.all and args.html is not None:
        parser.error("select a single --case for --html")
    for index, scenario in enumerate(scenarios()):
        if args.all or index == args.case:
            for row in compare(index, scenario, args.html):
                print(json.dumps(row, allow_nan=False), flush=True)
