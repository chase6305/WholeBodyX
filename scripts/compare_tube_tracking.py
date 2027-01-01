"""Replay identical joint offsets with and without robust planning and task corrections."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/python"))
from tube_tracking import trial


MODES = ("positive", "negative", "split", "alternating", "reverse", "sine", "random", "corner", "zero")


def offsets(mode, amplitude, rng):
    k = np.arange(160)[:, None]
    if mode == "random":
        return rng.uniform(-amplitude, amplitude, (160, 6))
    if mode == "corner":
        return rng.choice([-amplitude, amplitude], (160, 6))
    signal = {
        "positive": 1., "negative": -1., "zero": 0.,
        "split": np.array([1., -1., 1., -1., 1., -1.]),
        "alternating": (-1.)**k, "reverse": (-1.)**(k//14),
        "sine": np.sin(k*2.*np.pi/42. + np.arange(6)),
    }[mode]
    return np.broadcast_to(signal, (160, 6)) * amplitude


def compare(seed, mode=None):
    parameters = product(MODES, (.00025, .0005), (.15, .25, .5, .75), (4, 10, 20))
    for index, (pattern, amplitude, feedback, replan) in enumerate(parameters):
        if mode is not None and pattern != mode:
            continue
        disturbance = offsets(pattern, amplitude, np.random.default_rng([seed, index]))
        configs = (("nominal", 0., 0., False), ("feedback", amplitude, 0., False),
                   ("reserved", amplitude, .01, False), ("mirrored", amplitude, .01, True))
        for name, budget, reserve, mirror in configs:
            metrics = trial(budget=budget, reserve=reserve, mirror=mirror,
                            feedback=feedback, replan=replan, offsets=disturbance)
            yield dict(seed=seed, case=index, pattern=pattern, amplitude_rad=amplitude,
                       feedback=feedback, replan_steps=replan, policy=name, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=938748)
    parser.add_argument("--mode", choices=MODES, help="restrict replay to one disturbance pattern")
    args = parser.parse_args()
    for row in compare(args.seed, args.mode):
        print(json.dumps(row, allow_nan=False), flush=True)
