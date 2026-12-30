"""Paired H1 runs isolating the position observer and scheduled MPC velocity feedback."""

import argparse
import json

import numpy as np

from compare_contact_noise import scenario
from compare_contact_rates import KNEES
from compare_contact_wbc import trial


# (observer gain, periodic velocity feedback). Position feedback stays at .1.
PROFILES = {
    "difference": (None, .1),
    "hold_velocity": (None, 0.),
    "observer": (.4, .1),
    "combined": (.4, 0.),
    "low_gain": (.25, 0.),
}
CASES = 96


def compare(index, sigma):
    options = scenario(index, seed=508341)
    velocity = options["joint_velocity_noise"]
    noise = np.random.default_rng(709456+index).normal(0., sigma, velocity.shape)
    for profile, (gain, velocity_feedback) in PROFILES.items():
        row = trial(
            "priority", **options, reference="mpc", periodic_feedback=.1,
            periodic_velocity_feedback=velocity_feedback, posture_radius=.5,
            posture_rate=8., joint_rates=KNEES, torque_step_limit=.5, torque_step_weight=.1,
            com_bias_limit=.2, com_bias_alpha=.1 if gain is None else 1.,
            com_observer_gain=gain, budget=[1., 5., 3.], contact_reserve=.25,
            joint_velocity_error=.015, joint_position_noise=noise,
        )
        row.update(case=index, profile=profile, position_sigma_rad=sigma,
                   peak_velocity_noise_rad_s=float(np.max(np.abs(velocity))),
                   peak_position_noise_rad=float(np.max(np.abs(noise))))
        if row["completed_steps"]:
            row["posture_excess_rad"] = max(0., row["peak_joint_change_rad"]-.5)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, choices=range(CASES), default=2, metavar="0..95")
    group.add_argument("--all", action="store_true", help="all 96 scenarios, five profiles each")
    parser.add_argument("--position-sigma", type=float, default=1.e-6,
                        help="standard deviation of independent position measurement noise in rad")
    args = parser.parse_args()
    if not np.isfinite(args.position_sigma) or args.position_sigma < 0.:
        parser.error("position noise must be finite and nonnegative")
    for case in range(CASES) if args.all else (args.case,):
        for result in compare(case, args.position_sigma):
            print(json.dumps(result, allow_nan=False), flush=True)
