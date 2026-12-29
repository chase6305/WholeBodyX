"""Separate forecast, velocity feedforward and prediction-grid effects on H1."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np

from wholebodyx import (BackendRegistry, FeedforwardJointMPC, JointTrajectory,
                        KernelJointPredictor, MPCReferenceManager)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/python"))
from h1_mpc_wbc import DEFAULT_URDF, H1Session


def trial(urdf, backend, amplitude, dt, horizon, forecast, gain, noise_std=0., seed=0, slew_weight=0.):
    session = H1Session(urdf, motion="march", backend=backend, amplitude=amplitude, preview=True)
    planner = FeedforwardJointMPC(session.limits, dt=dt, horizon=horizon,
                                  feedforward_gain=gain, slew_weight=slew_weight)
    session.manager = MPCReferenceManager(planner, session.limits)

    # Use one realization on the control clock, including the extra knots
    # after the last tick. Overlapping previews see the same noisy sample.
    if not isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise standard deviation must be finite and nonnegative")
    count = 400 + round(horizon * dt / session.dt) + 1
    noise = np.random.default_rng(seed).normal(0., noise_std, (count, session.limits.lower.size))

    def reference(stamp):
        return session.goal(stamp) + noise[round(stamp / session.dt)]

    def predict(stamp):
        if forecast == "hold":
            return current
        if forecast == "linear":
            return current + rate * (stamp - now)
        return reference(stamp)

    # Keep one path identity for all methods. Reference sampling happens
    # only on replans. The forecast is anchored at the current control tick.
    history = KernelJointPredictor() if forecast == "kernel" else None
    if history is None:
        session.trajectory = JointTrajectory(predict)
    session.reset()
    errors, changes = [], []
    counts = Counter()
    for _ in range(400):
        state = session.plant.read()
        now = state.stamp
        current = reference(now)
        if history is not None:
            session.trajectory = history.observe(now, current)
        elif forecast == "linear":
            rate = session.goal_velocity(now)
        row = session.step()
        errors.append(row["foot_error_m"] * 1000.)
        counts[row["replan_reason"]] += 1
        next_state = session.plant.read()
        changes.append(next_state.v - state.v)
        limits = session.limits
        if (np.any(next_state.q < limits.lower - 1e-6)
                or np.any(next_state.q > limits.upper + 1e-6)
                or np.any(abs(next_state.v) > limits.velocity + 1e-6)
                or np.any(abs(next_state.v - state.v) > session.dt * limits.acceleration + 1e-6)
                or np.any(abs(next_state.q - state.q - session.dt * next_state.v) > 1e-8)):
            raise RuntimeError(f"invalid integration step at {now} s")
    return {
        "prediction_dt_s": dt, "horizon": horizon,
        "forecast": forecast, "feedforward_gain": gain,
        "foot_peak_mm": max(errors), "foot_rms_mm": float(np.sqrt(np.mean(np.square(errors)))),
        "delta_v_rms_rad_s": float(np.sqrt(np.mean(np.square(changes)))),
        "replans": session.replans, "tracking_replans": counts["tracking_error"],
    }


def compare(urdf, backend="python", amplitude=1.25, noise_std=0., seed=0, slew_weight=0.):
    rows = []
    digest = sha256(urdf.read_bytes()).hexdigest()
    for dt, horizon in ((.02, 15), (.1, 3)):
        for forecast in ("hold", "linear", "kernel", "preview"):
            # A held forecast has zero feedforward on every interval.
            for gain in ((0.,) if forecast == "hold" else (0., .5, 1.)):
                rows.append(trial(urdf, backend, amplitude, dt, horizon, forecast, gain,
                                  noise_std, seed, slew_weight))
    if digest != sha256(urdf.read_bytes()).hexdigest():
        raise RuntimeError("URDF changed during comparison")
    return {"urdf_sha256": digest, "wbc": backend, "amplitude": amplitude, "steps": 400,
            "control_dt_s": H1Session.dt, "noise_std_rad": noise_std, "seed": seed,
            "slew_weight": slew_weight, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--amplitude", type=float, default=1.25)
    parser.add_argument("--backend", choices=BackendRegistry().names("controller"), default="python")
    parser.add_argument("--noise-std", type=float, default=0.,
                        help="Standard deviation of independent joint position reference noise, rad")
    parser.add_argument("--seed", type=int, default=0, help="Seed for paired reference noise")
    parser.add_argument("--slew-weight", type=float, default=0., help="Penalty on velocity changes")
    args = parser.parse_args()
    print(json.dumps(compare(args.urdf, args.backend, args.amplitude, args.noise_std,
                             args.seed, args.slew_weight), indent=2, allow_nan=False))
