"""Compare joint velocity error bounds on paired H1 trajectories with correlated noise."""

import argparse
import json

import numpy as np

from compare_contact_rates import KNEES
from compare_contact_wbc import trial


def scenario(index, *, seed=982314):
    rng = np.random.default_rng(seed+index)
    amplitude = .05 if index % 2 == 0 else float(rng.uniform(.035, .05))
    duration = (.2, 1., 8.)[index % 3]
    direction = rng.choice([-1., 1.], 3) if (index//2) % 2 else rng.uniform(-1., 1., 3)
    start = .005*int(rng.integers(0, 1601-round(duration/.005)))
    # Stationary AR(1) with a marginal standard deviation of .003 rad/s.
    rho = .95
    noise = rng.normal(size=(1600, 19))
    scale = np.sqrt(1.-rho**2)
    for k in range(1, len(noise)):
        noise[k] = rho*noise[k-1] + scale*noise[k]
    return dict(amplitude=amplitude, push=np.array([1., 5., 3.])*direction,
                push_start=start, push_duration=duration, joint_velocity_noise=.003*noise)


def compare(index):
    options = scenario(index)
    peak = float(np.abs(options["joint_velocity_noise"]).max())
    for alpha in (0., .02, .1):
        for bound in (None, .015):
            row = trial("priority", **options, reference="mpc", periodic_feedback=.1,
                        posture_radius=.5, posture_rate=8., joint_rates=KNEES,
                        torque_step_limit=.5, torque_step_weight=.1,
                        com_bias_limit=.2 if alpha else None, com_bias_alpha=alpha or 1.,
                        budget=[1., 5., 3.], contact_reserve=.25, joint_velocity_error=bound)
            row.update(case=index, joint_velocity_error_rad_s=bound, peak_noise_rad_s=peak)
            if row["completed_steps"]:
                row["posture_excess_rad"] = max(0., row["peak_joint_change_rad"]-.5)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, choices=range(96), default=2, metavar="0..95")
    group.add_argument("--all", action="store_true", help="run all 576 trials sequentially")
    args = parser.parse_args()
    for case in range(96) if args.all else (args.case,):
        for result in compare(case):
            print(json.dumps(result, allow_nan=False), flush=True)
