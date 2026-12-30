"""Compare filtered-error decay and contact velocity fitting on paired H1 trials."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from wholebodyx import JointEncoderFilter

from compare_contact_noise import scenario
from compare_contact_rates import KNEES
from compare_contact_wbc import trial, write_replay


@dataclass(frozen=True)
class Profile:
    com_decay: float | None
    posture_decay: float | None
    damping: float | None = None
    reserve: float = .02
    radius: float = .004
    velocity_error: float = .015
    tracking_rate: float = 32.
    period: float = .1
    position_damping: float | None = None
    fusion: bool = False
    reference_alpha: float = 1.


PROFILES = {
    "coupled": Profile(None, None),
    "coupled_fit": Profile(None, None, .003),
    "split": Profile(24., 32.),
    "split_fit": Profile(24., 32., .003),
    "split_margin": Profile(24., 32., reserve=.05),
    "split_fast": Profile(32., 32., .003),
}
VALIDATION = {
    "coupled_fit": PROFILES["coupled_fit"],
    "split_fit": PROFILES["split_fit"],
    "split_fast": PROFILES["split_fast"],
    "buffered": Profile(32., 32., .003, radius=.00398),
}
TIGHTER = replace(VALIDATION["buffered"], velocity_error=.018)
TRACKING = {
    "buffered": VALIDATION["buffered"],
    "track32": TIGHTER,
    "track36": replace(TIGHTER, tracking_rate=36.),
    "track44": replace(TIGHTER, tracking_rate=44.),
    "track48": replace(TIGHTER, tracking_rate=48.),
    "half36": replace(TIGHTER, tracking_rate=36., period=.05),
    "half48": replace(TIGHTER, tracking_rate=48., period=.05),
}
SENSORS = {
    "half36": TRACKING["half36"],
    "pose36": replace(TRACKING["half36"], position_damping=.01),
    "half48": TRACKING["half48"],
    "pose48": replace(TRACKING["half48"], position_damping=.01),
}
MARGINS = {
    "pose36": SENSORS["pose36"],
    "pose48": SENSORS["pose48"],
    "wide36": replace(SENSORS["pose36"], reserve=.025),
    "wide48": replace(SENSORS["pose48"], reserve=.025),
}
FUSION = {
    "wide36": MARGINS["wide36"],
    "fused36": replace(MARGINS["wide36"], fusion=True),
    "wide48": MARGINS["wide48"],
    "fused48": replace(MARGINS["wide48"], fusion=True),
}
TRANSFER = {
    "fused48": FUSION["fused48"],
    "blend20": replace(FUSION["fused48"], reference_alpha=.2),
    "blend40": replace(FUSION["fused48"], reference_alpha=.4),
    "fast10": replace(FUSION["fused48"], period=.01),
}
CASES = 96


def compare(index, *, clean=False, validation=False, tracking=False, sensors=None, cycles=1,
            projection_solver="python", html=None, margins=False, fusion=None, transfer=False):
    if type(cycles) is not int or not 1 <= cycles <= 12:
        raise ValueError("cycles must be an integer in [1, 12]")
    if sum((validation, clean, tracking, sensors is not None, margins, fusion is not None, transfer)) > 1:
        raise ValueError("choose only one study")
    if sensors is not None and sensors not in (10, 25, 50, 100):
        raise ValueError("sensors must be 10, 25, 50 or 100 µrad")
    if fusion is not None:
        if fusion not in (10, 100, 200):
            raise ValueError("fusion must be 10, 100 or 200 µrad")
        index += 3*CASES
        sensors = fusion
    if transfer:
        index += 4*CASES
        sensors = 100
    if margins:
        # Use a separate range of force and sensor seeds for the
        # single-cycle margin comparison.
        index += 2*CASES
        sensors = 100
    if tracking or sensors is not None:
        profiles = TRACKING if tracking else SENSORS
        if margins:
            profiles = MARGINS
        elif fusion is not None:
            profiles = FUSION
        elif transfer:
            profiles = TRANSFER
        force_seed, position_seed = 243107, 314251
    elif validation:
        profiles, force_seed, position_seed = VALIDATION, 952301, 862057
    else:
        profiles, force_seed, position_seed = PROFILES, 739621, 401382
    options = scenario(index, seed=force_seed)
    velocity = options.pop("joint_velocity_noise")
    steps = len(velocity)*cycles
    sigma = 0. if clean else 1.e-5
    # Repeat the force episode each cycle with fresh, paired sensor noise.
    if not clean:
        if cycles > 1:
            velocity = np.vstack([velocity] + [
                scenario(index+k*CASES, seed=force_seed)["joint_velocity_noise"]
                for k in range(1, cycles)
            ])
        position = np.random.default_rng(position_seed+index).normal(0., sigma, velocity.shape)
        if sensors is not None:
            position *= sensors/10.
            sigma = sensors*1.e-6
        options.update(joint_velocity_noise=velocity, joint_position_noise=position)
    runs = []
    for name, config in profiles.items():
        if clean and config.damping is not None:
            continue
        frames = [] if html is not None else None
        # Match the fraction of a fixed position error left after 100 ms.
        feedback = .1 if config.period == .1 else 1.-.9**(config.period/.1)
        encoder = None
        if config.fusion:
            # Match the stationary rate noise and one-step correlation in scenario().
            encoder = JointEncoderFilter(position_sigma=sigma, velocity_sigma=.003,
                                         correlation_time=-.005/np.log(.95))
        row = trial(
            "tube", **options, steps=steps, reference="mpc", periodic_feedback=feedback,
            replan_period=config.period, periodic_velocity_feedback=0., jerk_preview=True,
            com_tracking_rate=config.tracking_rate,
            com_kalman_alpha=.41, com_bias_limit=.2, posture_radius=.35, posture_rate=8.,
            joint_rates=KNEES, com_radius=config.radius, com_rate=8., budget=[1., 5., 3.],
            torque_step_limit=.5, torque_step_weight=3., projection_start="crossed",
            projection_solver=projection_solver, contact_reserve=config.reserve,
            joint_velocity_error=None if clean else config.velocity_error,
            encoder_filter=encoder, com_reference_alpha=config.reference_alpha,
            contact_velocity_damping=config.damping,
            contact_position_damping=config.position_damping,
            posture_decay_rate=config.posture_decay, com_decay_rate=config.com_decay, frames=frames,
        )
        row.update(case=index, study="tube", profile=name, cycles=cycles, position_sigma_rad=sigma,
                   validation=validation,
                   peak_velocity_noise_rad_s=0. if clean else float(np.max(abs(velocity))))
        if tracking or sensors is not None:
            row["study"] = "tube_tracking"
        if fusion is not None:
            row.update(study="encoder_fusion", encoder_fusion=config.fusion)
        if transfer:
            row.update(study="reference_transfer", encoder_fusion=True)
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
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--validation", action="store_true",
                         help="compare a 20 µm inner margin on independent force and noise samples")
    dataset.add_argument("--margins", action="store_true",
                         help="compare 2 and 2.5 percent reserves at 100 µrad, using case IDs 192..287")
    dataset.add_argument("--transfer", action="store_true",
                         help="compare soft reference blending with 10 ms replanning, case IDs 384..479")
    dataset.add_argument("--fusion", type=int, choices=(10, 100, 200),
                         help="compare encoder fusion at this position sigma in µrad, case IDs 288..383")
    dataset.add_argument("--sensors", type=int, choices=(10, 25, 50, 100),
                         help="compare anchor-based encoder correction at this position sigma in µrad")
    dataset.add_argument("--tracking", action="store_true",
                         help="compare a tighter velocity error allowance, tracking gains and MPC periods")
    dataset.add_argument("--clean", action="store_true", help="omit sensor noise and velocity fitting")
    parser.add_argument("--cycles", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--projection-solver", choices=("python", "native"), default="python")
    parser.add_argument("--html", type=Path, help="write a single scenario's offline replay")
    args = parser.parse_args()
    if args.all and args.html is not None:
        parser.error("select a single --case for --html")
    for case in range(CASES) if args.all else (args.case,):
        for result in compare(case, clean=args.clean, validation=args.validation, tracking=args.tracking,
                              sensors=args.sensors, cycles=args.cycles, margins=args.margins, fusion=args.fusion,
                              transfer=args.transfer, projection_solver=args.projection_solver, html=args.html):
            print(json.dumps(result, allow_nan=False), flush=True)
