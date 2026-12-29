"""Separate forecast, velocity feedforward and prediction-grid effects on H1."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from wholebodyx import (BackendRegistry, FeedforwardJointMPC, JointTrajectory,
                        MoveBlockingMPC, MPCReferenceManager)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/python"))
from h1_mpc_wbc import DEFAULT_URDF, H1Session


def trial(urdf, backend, amplitude, dt, horizon, forecast, feedforward):
    session = H1Session(urdf, motion="march", backend=backend, amplitude=amplitude, preview=True)
    if feedforward:
        planner = FeedforwardJointMPC(session.limits, dt=dt, horizon=horizon)
    else:
        # Identical position cost and a free velocity on every interval.
        planner = MoveBlockingMPC(session.limits, dt=dt, horizon=horizon,
                                  block_lengths=(1,) * horizon)
    session.manager = MPCReferenceManager(planner, session.limits)

    def predict(stamp):
        if forecast == "hold":
            return current
        if forecast == "linear":
            return current + rate * (stamp - now)
        return session.goal(stamp)

    # Keep one path identity for all methods. Reference sampling happens
    # only on replans. The forecast is anchored at the current control tick.
    session.trajectory = JointTrajectory(predict)
    session.reset()
    errors = []
    counts = Counter()
    for _ in range(400):
        state = session.plant.read()
        now = state.stamp
        current = session.goal(now)
        rate = session.goal_velocity(now)
        row = session.step()
        errors.append(row["foot_error_m"] * 1000.)
        counts[row["replan_reason"]] += 1
        next_state = session.plant.read()
        limits = session.limits
        if (np.any(next_state.q < limits.lower - 1e-6)
                or np.any(next_state.q > limits.upper + 1e-6)
                or np.any(abs(next_state.v) > limits.velocity + 1e-6)
                or np.any(abs(next_state.v - state.v) > session.dt * limits.acceleration + 1e-6)
                or np.any(abs(next_state.q - state.q - session.dt * next_state.v) > 1e-8)):
            raise RuntimeError(f"invalid integration step at {now} s")
    return {
        "prediction_dt_s": dt, "horizon": horizon,
        "forecast": forecast, "feedforward": feedforward,
        "foot_peak_mm": max(errors), "foot_rms_mm": float(np.sqrt(np.mean(np.square(errors)))),
        "replans": session.replans, "tracking_replans": counts["tracking_error"],
    }


def compare(urdf, backend="python", amplitude=1.25):
    rows = []
    digest = sha256(urdf.read_bytes()).hexdigest()
    for dt, horizon in ((.02, 15), (.1, 3)):
        for forecast in ("hold", "linear", "preview"):
            # A held forecast has zero feedforward on every interval.
            for use_velocity in ((False,) if forecast == "hold" else (False, True)):
                rows.append(trial(urdf, backend, amplitude, dt, horizon, forecast, use_velocity))
    if digest != sha256(urdf.read_bytes()).hexdigest():
        raise RuntimeError("URDF changed during comparison")
    return {"urdf_sha256": digest, "wbc": backend, "amplitude": amplitude, "steps": 400,
            "control_dt_s": H1Session.dt, "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--amplitude", type=float, default=1.25)
    parser.add_argument("--backend", choices=BackendRegistry().names("controller"), default="python")
    args = parser.parse_args()
    print(json.dumps(compare(args.urdf, args.backend, args.amplitude), indent=2, allow_nan=False))
