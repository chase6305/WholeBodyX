"""Paired H1 runs isolating the position observer and scheduled MPC velocity feedback."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from compare_contact_noise import scenario
from compare_contact_rates import KNEES
from compare_contact_wbc import trial, write_replay


@dataclass(frozen=True)
class Profile:
    gain: float | None
    velocity_feedback: float = 0.
    tracking_rate: float | None = None
    jerk_preview: bool = False
    torque_weight: float = .1
    kalman_alpha: float | None = None


PROFILES = {
    "difference": Profile(None, .1),
    "hold_velocity": Profile(None),
    "observer": Profile(.4, .1),
    "combined": Profile(.4),
    "low_gain": Profile(.25),
}
PREVIEW_PROFILES = {
    "difference": PROFILES["difference"],
    "combined": PROFILES["combined"],
    "jerk_only": Profile(.4, jerk_preview=True),
    "rate_only": Profile(.4, tracking_rate=32.),
    "jerk_rate": Profile(.4, tracking_rate=32., jerk_preview=True),
    "smooth": Profile(.4, tracking_rate=32., jerk_preview=True, torque_weight=8.),
    "quiet": Profile(.22, tracking_rate=32., jerk_preview=True, torque_weight=16.),
}
KALMAN_PROFILES = {
    "difference": PROFILES["difference"],
    "smooth": PREVIEW_PROFILES["smooth"],
    "quiet": PREVIEW_PROFILES["quiet"],
    "kalman34": Profile(None, 0., 32., True, 16., .34),
    "kalman41": Profile(None, 0., 32., True, 16., .41),
    "kalman50": Profile(None, 0., 32., True, 16., .50),
    "kalman55": Profile(None, 0., 32., True, 8., .55),
}
CASES = 96


def compare(index, sigma, *, preview=False, kalman=False, html=None, projection_start="active",
            projection_solver="python"):
    # Use a separate set of force, velocity and position samples for each study.
    if kalman and preview:
        raise ValueError("choose only one study")
    if kalman:
        study, profiles, seed, noise_seed = "kalman", KALMAN_PROFILES, 825703, 496193
    elif preview:
        study, profiles, seed, noise_seed = "preview", PREVIEW_PROFILES, 612804, 894259
    else:
        study, profiles, seed, noise_seed = "observer", PROFILES, 508341, 709456
    options = scenario(index, seed=seed)
    velocity = options["joint_velocity_noise"]
    rng = np.random.default_rng(noise_seed+index)
    noise = rng.normal(0., sigma, velocity.shape)
    runs = []
    for profile, config in profiles.items():
        frames = [] if html is not None else None
        difference = config.gain is None and config.kalman_alpha is None
        row = trial(
            "priority", **options, reference="mpc", periodic_feedback=.1,
            periodic_velocity_feedback=config.velocity_feedback, posture_radius=.5,
            posture_rate=8., joint_rates=KNEES, torque_step_limit=.5, torque_step_weight=config.torque_weight,
            com_bias_limit=.2, com_bias_alpha=.1 if difference else 1.,
            com_kalman_alpha=config.kalman_alpha, projection_start=projection_start,
            projection_solver=projection_solver,
            com_observer_gain=config.gain, com_tracking_rate=config.tracking_rate,
            jerk_preview=config.jerk_preview, budget=[1., 5., 3.], contact_reserve=.25,
            joint_velocity_error=.015, joint_position_noise=noise, frames=frames,
        )
        row.update(case=index, profile=profile, study=study,
                   position_sigma_rad=sigma,
                   peak_velocity_noise_rad_s=float(np.max(np.abs(velocity))),
                   peak_position_noise_rad=float(np.max(np.abs(noise))))
        if row["completed_steps"]:
            row["posture_excess_rad"] = max(0., row["peak_joint_change_rad"]-.5)
        if frames is not None:
            runs.append(dict(report=row, frames=frames))
        yield row
    if html is not None:
        write_replay(html, runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, choices=range(CASES), default=2, metavar="0..95")
    group.add_argument("--all", action="store_true", help="all 96 scenarios")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--kalman", action="store_true",
                       help="compare four Kalman gains with pole placement and velocity differencing")
    study.add_argument("--preview", action="store_true",
                        help="compare jerk references and discrete tracking gains on seven profiles")
    parser.add_argument("--position-sigma", type=float, default=1.e-6,
                        help="standard deviation of independent position measurement noise in rad")
    parser.add_argument("--html", type=Path, help="write a single scenario's offline replay")
    parser.add_argument("--projection-solver", choices=("python", "native"), default="python")
    parser.add_argument("--projection-start", choices=("active", "crossed"), default="active")
    args = parser.parse_args()
    if args.all and args.html is not None:
        parser.error("select a single --case for --html")
    if not np.isfinite(args.position_sigma) or args.position_sigma < 0.:
        parser.error("position noise must be finite and nonnegative")
    for case in range(CASES) if args.all else (args.case,):
        for result in compare(case, args.position_sigma, preview=args.preview,
                              kalman=args.kalman, html=args.html, projection_start=args.projection_start,
                              projection_solver=args.projection_solver):
            print(json.dumps(result, allow_nan=False), flush=True)
