"""Compare H1 tube tracking, encoder fusion and MPC refresh schedules on paired trials."""

import argparse
from collections import deque
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from wholebodyx import JointEncoderFilter

from contact_packets import (LOSS_BLOCKS, MAX_DELAY, AgeReserve, AgeTrackingRate, PacketStream,
                             fixed_loss_schedule, packet_schedule)
from compare_contact_noise import scenario
from compare_contact_rates import KNEES
from compare_contact_wbc import trial, write_replay


@dataclass(frozen=True)
class Profile:
    com_decay: float | None
    posture_decay: float | None
    damping: float | None = None
    reserve: float = .02
    radius: float | tuple[float, float, float] = .004
    velocity_error: float = .015
    tracking_rate: float | tuple[float, float, float] = 32.
    period: float = .1
    position_damping: float | None = None
    fusion: bool = False
    reference_alpha: float = 1.
    reference_kernel: tuple | None = None
    early_error: float | None = None
    early_mode: str = "absolute"
    sigma_scale: float = 1.
    innovation_limit: float | None = None
    torque_step_weight: float = 3.
    joint_step_weights: tuple = ()
    joint_step_pairs: tuple = ()
    torque_curvature_weight: float = 0.
    joint_rates: tuple = KNEES
    position_stride: int = 1
    reserve_ceiling: float | None = None
    reserve_start_age: int = MAX_DELAY
    reserve_ramp_steps: int = 20
    age_tracking: bool = False
    posture_radius: float = .35
    joint_radii: tuple = ()
    joint_limit_margins: tuple = ()
    propagate_after: int | None = None
    stabilization_rate: float | None = None
    bias_limit: float | None = None
    feedback_ramp: float | None = None
    feedback_curve: str = "linear"
    innovation_cap: float | None = None
    resume_delay: int = 0
    joint_speed_damping: tuple[float, float] | None = None
    kalman_alpha: float | tuple[float, float, float] = .41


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
DELAY = {
    "held": replace(TRANSFER["fast10"], fusion=False),
    "integrated": replace(TRANSFER["fast10"], fusion=False),
    "predicted": TRANSFER["fast10"],
    "synchronized": TRANSFER["fast10"],
}
ADAPTIVE = {
    "fast10": TRANSFER["fast10"],
    "early250": replace(FUSION["fused48"], early_error=.00025),
    "early500": replace(FUSION["fused48"], early_error=.0005),
    "early1000": replace(FUSION["fused48"], early_error=.001),
}
DELAY_VALIDATION = {
    "predicted": TRANSFER["fast10"],
    "reserve35": replace(TRANSFER["fast10"], reserve=.035),
    "smooth35": replace(TRANSFER["fast10"], reserve=.035, sigma_scale=2.),
    "adaptive35": replace(ADAPTIVE["early500"], reserve=.035, sigma_scale=2.),
}
LAG_WEIGHTS = {
    "adaptive35": DELAY_VALIDATION["adaptive35"],
    "step1": replace(DELAY_VALIDATION["adaptive35"], torque_step_weight=1.),
    "step45": replace(DELAY_VALIDATION["adaptive35"], torque_step_weight=1., reserve=.045),
    "knee2": replace(DELAY_VALIDATION["adaptive35"], joint_rates=tuple((name, 2.) for name, _ in KNEES)),
}
# Each pair of seeds covers all force-box corners on cases 2, 14, ..., 86.
# Use separate streams to avoid reusing later cycles of velocity noise.
LAG_DATASETS = {
    "repeat": (7, 243107, 314251),
    "fresh": (10, 536480, 711271),
    "confirm": (11, 811874, 623590),
}
DRIFT = {
    "early500": ADAPTIVE["early500"],
    "drift50": replace(FUSION["fused48"], early_error=.00005, early_mode="drift"),
    "drift100": replace(FUSION["fused48"], early_error=.0001, early_mode="drift"),
    "drift250": replace(FUSION["fused48"], early_error=.00025, early_mode="drift"),
}
CURVATURE = {
    "step45": LAG_WEIGHTS["step45"],
    "curve25": replace(LAG_WEIGHTS["step45"], torque_curvature_weight=.25),
    "curve50": replace(LAG_WEIGHTS["step45"], torque_curvature_weight=.5),
    "curve100": replace(LAG_WEIGHTS["step45"], torque_curvature_weight=1.),
}
PACKET_BASE = replace(LAG_WEIGHTS["step45"], sigma_scale=1.)
JITTER = {
    "discard": PACKET_BASE,
    "replay": PACKET_BASE,
    "discard4": replace(PACKET_BASE, innovation_limit=4.),
    "replay4": replace(PACKET_BASE, innovation_limit=4.),
}
SENSING = {"sync": PACKET_BASE, "lag": LAG_WEIGHTS["step45"], "jitter": JITTER["replay4"]}


def coordinated_profiles(mode):
    """Factorial comparison of tracking trigger and soft WBC reference."""
    if mode not in SENSING:
        raise ValueError("coordinated must be sync, lag or jitter")
    base = SENSING[mode]
    drift = replace(base, early_error=.0001, early_mode="drift")
    return {
        "absolute": base,
        "incremental": drift,
        "softAbsolute": replace(base, reference_alpha=.4),
        "softDrift": replace(drift, reference_alpha=.4),
    }


_PACKET_DRIFT = coordinated_profiles("jitter")
WINDOW = {
    "absolute": _PACKET_DRIFT["absolute"],
    "softDrift": _PACKET_DRIFT["softDrift"],
    "window4": replace(_PACKET_DRIFT["incremental"], reference_kernel=(.25,)*4),
    "window6": replace(_PACKET_DRIFT["incremental"], reference_kernel=(1./6.,)*6),
}
OUTAGE = {
    "window6": WINDOW["window6"],
    "fixed60": replace(WINDOW["window6"], reserve=.06),
    "ramp20": replace(WINDOW["window6"], reserve_ceiling=.06),
    "inner": replace(WINDOW["window6"], reserve_ceiling=.06, posture_radius=.346),
}
UPPER_RADII = tuple(
    (f"{side}_{joint}_joint", .3495)
    for side in ("left", "right")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
) + (("torso_joint", .3495),)
_SLOW = replace(WINDOW["window6"], tracking_rate=44.)
_CARRY = replace(_SLOW, position_damping=.003, joint_radii=UPPER_RADII, propagate_after=MAX_DELAY)
_SCHEDULED = replace(_CARRY, stabilization_rate=10., tracking_rate=48., age_tracking=True)
RECOVERY = {
    "window6": WINDOW["window6"],
    "slow44": _SLOW,
    "carry44": _CARRY,
    "correct44": replace(_CARRY, stabilization_rate=10.),
    "correct48": replace(_CARRY, stabilization_rate=10., tracking_rate=48.),
    "scheduled44": _SCHEDULED,
    # Allow 1 mrad for drift on joints unconstrained by the two feet.
    # Keep the independent 0.35 rad check unchanged.
    "guard44": replace(_SCHEDULED, joint_radii=tuple((name, .349) for name, _ in UPPER_RADII)),
}
# Cross the two torque costs on the same guarded estimator and hard limits.
_GUARD = RECOVERY["guard44"]
RECOVERY_EFFORT = {
    "guard44": _GUARD,
    "step150": replace(_GUARD, torque_step_weight=1.5),
    "curve50": replace(_GUARD, torque_curvature_weight=.5),
    "joint50": replace(_GUARD, torque_step_weight=1.5, torque_curvature_weight=.5),
    "bounded150": replace(_GUARD, torque_step_weight=1.5, bias_limit=.009),
}
FEEDBACK = {
    "bounded150": RECOVERY_EFFORT["bounded150"],
    "ramp4": replace(RECOVERY_EFFORT["bounded150"], feedback_ramp=.004),
    "ramp5": replace(RECOVERY_EFFORT["bounded150"], feedback_ramp=.005),
}
SHAPING = {
    **FEEDBACK,
    "smooth4": replace(FEEDBACK["ramp4"], reference_kernel=(.1,)*10),
    "smooth5": replace(FEEDBACK["ramp5"], reference_kernel=(.1,)*10),
}
REACQUIRE = {
    "bounded150": FEEDBACK["bounded150"],
    "smooth4": SHAPING["smooth4"],
    "capped4": replace(SHAPING["smooth4"], innovation_cap=.0006),
    "capped5": replace(SHAPING["smooth5"], innovation_cap=.0006),
}
_SETTLED = replace(REACQUIRE["capped4"], resume_delay=MAX_DELAY)
SETTLE = {
    "bounded150": FEEDBACK["bounded150"],
    "capped4": REACQUIRE["capped4"],
    "settled4": _SETTLED,
    "margin4": replace(_SETTLED, joint_radii=tuple((name, .348) for name, _ in UPPER_RADII)),
}
# Tighten only the planning contact cones. Forward simulation continues to
# check the original physical support polygon.
CONE_CHECK = {
    **SETTLE,
    "cone75": replace(SETTLE["margin4"], reserve=.075),
    "timed75": replace(SETTLE["margin4"], reserve_ceiling=.075),
}
_LATE = replace(CONE_CHECK["timed75"], reserve_start_age=100, reserve_ramp_steps=25)
_RAMP3 = replace(_LATE, reserve_ceiling=.07, feedback_ramp=.003)
RESERVE_TIMING = {
    "margin4": SETTLE["margin4"],
    "timed75": CONE_CHECK["timed75"],
    "late75": _LATE,
    "late70": replace(_LATE, reserve_ceiling=.07),
    "ramp3_70": _RAMP3,
    "guard3_70": replace(_RAMP3, joint_radii=tuple((name, .347) for name, _ in UPPER_RADII)),
}
_Z395 = replace(RESERVE_TIMING["guard3_70"], radius=(.00398, .00398, .00395))
_Z395_W2 = replace(_Z395, torque_step_weight=2.)
_QUAD275 = replace(_Z395_W2, feedback_curve="quadratic", feedback_ramp=.00275)
_ANKLES = (("left_ankle_joint", 1.5), ("right_ankle_joint", 1.5))
AXIS_PROFILES = {
    "guard3_70": RESERVE_TIMING["guard3_70"],
    "z395": _Z395,
    "z395_w2": _Z395_W2,
    "quad275": _QUAD275,
    "light275": replace(_QUAD275, torque_step_weight=1.5),
    "ankle275": replace(_QUAD275, joint_step_weights=_ANKLES),
    "split275": replace(_QUAD275, joint_step_weights=_ANKLES + tuple(
        (name, 4.) for name, _ in UPPER_RADII)),
}
# Begin fixed-contact propagation after 20 or 30 ms instead of 50 ms.
# The 10-tick wait before trusting received angles again is unchanged.
AXIS_PROFILES["early275"] = replace(AXIS_PROFILES["split275"], propagate_after=4)
AXIS_PROFILES["prop30"] = replace(AXIS_PROFILES["split275"], propagate_after=6)


def _hip_roll_pair(coefficient):
    return replace(AXIS_PROFILES["prop30"], joint_step_pairs=(
        ("left_hip_roll_joint", "right_hip_roll_joint", coefficient),
    ))


_ROLL50 = _hip_roll_pair(-.5)
PAIR_PROFILES = {
    "prop30": AXIS_PROFILES["prop30"],
    "roll30": _hip_roll_pair(-.3),
    "roll50": _ROLL50,
    "roll70": _hip_roll_pair(-.7),
    "plain260": replace(AXIS_PROFILES["prop30"], feedback_ramp=.0026),
    "roll260": replace(_ROLL50, feedback_ramp=.0026),
    "roll240": replace(_ROLL50, feedback_ramp=.0024),
    "drift80": replace(_ROLL50, early_error=.00008),
}
# H1 starts with neutral shoulders. Keep 3 mrad inside the tighter
# 0.34 rad shoulder roll limits while angle packets are unavailable.
PAIR_PROFILES["shoulder337"] = replace(
    PAIR_PROFILES["roll260"], resume_delay=20,
    joint_radii=tuple((name, .337 if name.endswith("shoulder_roll_joint") else radius)
                      for name, radius in _ROLL50.joint_radii),
)
# Keep the full nominal shoulder band on the side far from the
# mechanical stop. Only the model limits are inset by 3 mrad.
_EDGE = replace(PAIR_PROFILES["roll260"], resume_delay=20, joint_limit_margins=(
    ("left_shoulder_roll_joint", .003), ("right_shoulder_roll_joint", .003),
))
_BIAS60 = replace(_EDGE, bias_limit=.006)
LIMIT_PROFILES = {
    "shoulder337": PAIR_PROFILES["shoulder337"],
    "edge3": _EDGE,
    "bias60": _BIAS60,
    "s340": replace(_BIAS60, feedback_curve="smoothstep", feedback_ramp=.0034),
    "s380": replace(_BIAS60, feedback_curve="smoothstep", feedback_ramp=.0038),
    "s420": replace(_BIAS60, feedback_curve="smoothstep", feedback_ramp=.0042),
}
# Separate the observer change, the MPC gain distance and the X response.
_XYZ = replace(_BIAS60, kalman_alpha=(.18, .25, .41))
_XYZ280 = replace(_XYZ, feedback_ramp=.0028)
RESPONSE_PROFILES = {
    "bias60": _BIAS60,
    "kf18": replace(_BIAS60, kalman_alpha=.18),
    "xyz": _XYZ,
    "xyz280": _XYZ280,
    "x32": replace(_XYZ280, tracking_rate=(32., 48., 48.)),
    "x50": replace(_XYZ280, tracking_rate=(50., 48., 48.)),
}
SPEED_PROFILES = {
    "kf18": RESPONSE_PROFILES["kf18"],
    "xyz280": _XYZ280,
    "kf80": replace(RESPONSE_PROFILES["kf18"], joint_speed_damping=(.8, 10.)),
    "xyz80": replace(_XYZ280, joint_speed_damping=(.8, 10.)),
    "kf45": replace(RESPONSE_PROFILES["kf18"], joint_speed_damping=(.45, 8.)),
    "xyz45": replace(_XYZ280, joint_speed_damping=(.45, 8.)),
}
# Separate the effects of damping and the MPC feedback distance.
SPEED_HOLDOUT = {
    "kf18": SPEED_PROFILES["kf18"],
    "kf45": SPEED_PROFILES["kf45"],
    "r30": replace(SPEED_PROFILES["kf18"], feedback_ramp=.003),
    "d30": replace(SPEED_PROFILES["kf45"], feedback_ramp=.003),
}
SPEED_CHECK = {
    "kf18": SPEED_PROFILES["kf18"],
    "kf45": SPEED_PROFILES["kf45"],
    "d285": replace(SPEED_PROFILES["kf45"], feedback_ramp=.00285),
    "d30": SPEED_HOLDOUT["d30"],
}
RECOVERY_PROFILES = {
    "speed_check": SPEED_CHECK,
    "speed_holdout": SPEED_HOLDOUT,
    "speed_random": SPEED_PROFILES,
    "speed_validation": SPEED_PROFILES,
    "response_random": RESPONSE_PROFILES,
    "response_check": RESPONSE_PROFILES,
    "response_validation": RESPONSE_PROFILES,
    "limit_random": LIMIT_PROFILES,
    "limit_check": LIMIT_PROFILES,
    "limit_validation": LIMIT_PROFILES,
    "pair_validation": PAIR_PROFILES,
    "pair_holdout": PAIR_PROFILES,
    "pair_random": PAIR_PROFILES,
    "pair_check": PAIR_PROFILES,
    "axis_holdout": AXIS_PROFILES,
    "axis_validation": AXIS_PROFILES,
    "axis_random": AXIS_PROFILES,
    "axis_check": AXIS_PROFILES,
    "reserve_guard": RESERVE_TIMING,
    "reserve_validation": RESERVE_TIMING,
    "reserve_timing": RESERVE_TIMING,
    "reserve_random": RESERVE_TIMING,
    "feedback": FEEDBACK,
    "feedback_stress": {**FEEDBACK, **REACQUIRE},
    "shaping": SHAPING,
    "reacquire": {**REACQUIRE, **SETTLE},
    "settle": SETTLE,
    "reserve_check": {**CONE_CHECK, **RESERVE_TIMING},
    "cone_check": {**CONE_CHECK, **RESERVE_TIMING},
    "effort": RECOVERY_EFFORT,
    "restart": {k: RECOVERY_EFFORT[k] for k in ("step150", "bounded150")},
    "sensitivity": {f"model{k}": replace(_CARRY, stabilization_rate=float(k)) for k in (8, 10, 12)},
}
RECOVERY_SEEDS = {
    "response_random": (45, 231481, 844817),
    "response_check": (46, 682219, 908821),
    "response_validation": (47, 452731, 117701),
    "speed_random": (48, 513719, 717229),
    "speed_validation": (49, 634781, 631249),
    "speed_holdout": (50, 931747, 314573),
    "speed_check": (51, 879499, 196613),
    "limit_validation": (44, 326203, 877397),
    "limit_check": (43, 227377, 653281),
    "limit_random": (42, 765229, 302723),
    "pair_validation": (41, 657163, 536311),
    "pair_holdout": (40, 240349, 474089),
    "pair_check": (39, 347929, 951413),
    "pair_random": (38, 620651, 301663),
    "axis_holdout": (37, 562831, 356861),
    "axis_validation": (36, 931951, 497137),
    "axis_random": (34, 476801, 915391),
    "axis_check": (35, 842159, 757811),
    "reserve_guard": (33, 785981, 687101),
    "reserve_validation": (32, 917047, 538777),
    "reserve_random": (31, 241429, 174007),
    "reserve_timing": (30, 157349, 892951),
    "cone_check": (29, 745301, 394783),
    "reserve_check": (28, 480881, 955349),
    "settle": (27, 609877, 743113),
    "reacquire": (26, 394793, 149173),
    "shaping": (25, 539897, 278801),
    "feedback": (23, 523147, 635021),
    "feedback_stress": (24, 382823, 137927),
    "screen": (16, 232393, 823184),
    "repeat": (17, 903191, 298673),
    "fresh": (18, 369253, 625091),
    "confirm": (19, 541843, 746239),
    "holdout": (20, 628213, 357031),
    "effort": (21, 753023, 821227),
    "restart": (22, 718681, 133979),
    "jitter": (18, 369253, 625091),
    "aligned": (18, 369253, 625091),
    "sensitivity": (18, 369253, 625091),
}
SPIKES = {
    "early500": ADAPTIVE["early500"],
    "clip4": replace(ADAPTIVE["early500"], innovation_limit=4.),
    "lag20": ADAPTIVE["early500"],
    "lag20clip": replace(ADAPTIVE["early500"], innovation_limit=4.),
}
SPARSE20 = replace(ADAPTIVE["early500"], position_stride=10)
MULTIRATE = {
    "held20": replace(SPARSE20, fusion=False),
    "integrate20": replace(SPARSE20, fusion=False),
    "fuse20": SPARSE20,
    "reserve20": replace(SPARSE20, reserve=.035),
    "fuse50": replace(ADAPTIVE["early500"], position_stride=4),
    "full200": ADAPTIVE["early500"],
}
CASES = 96


class _SparsePosition:
    """Only sample position at ticks divisible by stride, starting at zero."""

    def __init__(self, mode, stride, encoder):
        self.stride = stride
        self.integrate = mode == "integrate20"
        self.encoder = encoder
        self.previous = None
        self.step = 0

    def update(self, state):
        available = self.step % self.stride == 0
        if self.encoder is not None:
            state = self.encoder.update(state, position_available=available)
        elif not available:
            q = state.q.copy()
            q[7:] = self.previous.q[7:]
            if self.integrate:
                dt = state.stamp-self.previous.stamp
                q[7:] += .5*dt*(self.previous.v[6:]+state.v[6:])
            state = replace(state, q=q)
        self.previous = state
        self.step += 1
        return state


class _PositionDelay:
    """Hold back joint angles, keeping rates, base and timestamps current."""

    def __init__(self, lag, mode, encoder):
        self.lag = lag
        self.mode = mode
        self.encoder = encoder
        self.pending = deque()
        self.available = None

    def update(self, state):
        self.pending.append(state)
        # Start with one synchronized packet. No other position may
        # influence the output until it has aged by lag samples.
        if self.available is None or len(self.pending) > self.lag:
            self.available = self.pending.popleft()
            if self.encoder is not None:
                self.encoder.update(self.available)
        if not self.pending:
            return state
        pose, velocity = state.q.copy(), state.v.copy()
        if self.mode == "held":
            pose[7:] = self.available.q[7:]
        elif self.mode == "integrated":
            pose[7:] = self.available.q[7:]
            previous = self.available
            for knot in self.pending:
                dt = knot.stamp-previous.stamp
                pose[7:] += .5*dt*(previous.v[6:]+knot.v[6:])
                previous = knot
        else:
            pose[7:], velocity[6:] = self.encoder.predict_joints(
                [x.stamp for x in self.pending], [x.v[6:] for x in self.pending]
            )
        return replace(state, q=pose, v=velocity)


def observed_bounds(row):
    """Check actual trajectories against the study's outer bounds, after simulation.

    None means the run stopped before a full assessment. The 4 mm outer
    band is common to every profile, including those planning at 3.98 mm.
    """
    if row.get("status") != "completed" or row["completed_steps"] != row["requested_steps"]:
        return None
    posture_limit = row.get("outer_posture_radius_rad", row["posture_radius_rad"])
    return (
        ("com", max(row["reference_axis_peak_mm"]), 4.),
        ("filtered_com", max(row["filtered_reference_axis_peak_mm"]), 4.),
        ("posture", row["peak_joint_change_rad"], posture_limit),
        ("filtered_posture", row["peak_filtered_joint_change_rad"], posture_limit),
        ("torque_step", row.get("max_torque_change_Nm", 0.), row["torque_step_limit_Nm"]),
    )


def observed_excesses(row):
    """Names of exceeded outer bounds, or None for an incomplete trajectory."""
    checks = observed_bounds(row)
    if checks is None:
        return None
    return [name for name, peak, limit in checks if not peak <= limit+1.e-9]


def compare(index, *, clean=False, validation=False, tracking=False, sensors=None, cycles=1,
            projection_solver="python", html=None, margins=False, fusion=None, transfer=False,
            delay=None, adaptive=False, delay_validation=False, spikes=False, multirate=False,
            lag_weights=None, curvature=False, jitter=False, drift=False, coordinated=None, window=False,
            loss_block=None, outage=None, recovery=None, selected=None, forward_amplitude=0.):
    if type(cycles) is not int or not 1 <= cycles <= 12:
        raise ValueError("cycles must be an integer in [1, 12]")
    studies = (validation, clean, tracking, sensors is not None, margins, fusion is not None,
               transfer, delay is not None, adaptive, delay_validation, spikes, multirate,
               lag_weights is not None, curvature, jitter, drift, coordinated is not None, window,
               loss_block is not None, outage is not None, recovery is not None)
    if sum(studies) > 1:
        raise ValueError("choose only one study")
    if sensors is not None and sensors not in (10, 25, 50, 100):
        raise ValueError("sensors must be 10, 25, 50 or 100 µrad")
    if fusion is not None and fusion not in (10, 100, 200):
        raise ValueError("fusion must be 10, 100 or 200 µrad")
    if delay is not None and (type(delay) is not int or delay not in (1, 4, 10)):
        raise ValueError("delay must be 1, 4 or 10 samples")

    # Each additional study uses a separate block of force and sensor seeds.
    # Keep the original tracking and sensor comparisons on their paired cases.
    block, study = 0, "tube_tracking"
    force_seed, position_seed = 243107, 314251
    if recovery is not None:
        if recovery not in RECOVERY_SEEDS:
            raise ValueError("unknown recovery dataset")
        block, force_seed, position_seed = RECOVERY_SEEDS[recovery]
        profiles = RECOVERY_PROFILES.get(recovery, RECOVERY)
        # Allow explicit comparisons on historical inputs without adding
        # extra trials to the default reserve studies.
        if selected is not None and (profiles is RESERVE_TIMING or profiles is AXIS_PROFILES):
            profiles = {**profiles, **AXIS_PROFILES, **PAIR_PROFILES}
        if selected is not None and (profiles is PAIR_PROFILES or profiles is LIMIT_PROFILES or recovery == "axis_check"):
            profiles = {**profiles, **LIMIT_PROFILES, **RESPONSE_PROFILES}
        if selected is not None and recovery == "speed_holdout":
            profiles = {**profiles, "d285": SPEED_CHECK["d285"]}
        if selected is not None and recovery in ("axis_check", "response_validation"):
            profiles = {**profiles, **SPEED_PROFILES, **SPEED_HOLDOUT, **SPEED_CHECK,
                        "x50d": replace(RESPONSE_PROFILES["x50"], joint_speed_damping=(.8, 10.)),
                        "bias60d": replace(_BIAS60, joint_speed_damping=(.8, 10.))}
        sensors, study = 100, "recovery_"+recovery
        jitter, loss_block = True, None if recovery == "jitter" else 160
    elif outage is not None:
        if outage not in ("screen", "validation"):
            raise ValueError("outage must be screen or validation")
        profiles, sensors, study = OUTAGE, 100, "outage_"+outage
        jitter, loss_block = True, 160
        if outage == "screen":
            block, force_seed, position_seed = 16, 232393, 823184
        else:
            block, force_seed, position_seed = 17, 903191, 298673
    elif window or loss_block is not None:
        block, profiles, sensors = 16, WINDOW, 100
        study = "finite_reference" if window else "burst"
        force_seed, position_seed, jitter = 232393, 823184, True
    elif coordinated is not None:
        profiles = coordinated_profiles(coordinated)
        block, sensors, study = 15, 100, "coordinated_"+coordinated
        # Cases 2, 14, ..., 86 cover the eight force-box corners.
        force_seed, position_seed = 924537, 514298
        jitter = coordinated == "jitter"
        delay = 10 if coordinated == "lag" else None
    elif drift:
        block, profiles, sensors, study = 14, DRIFT, 100, "replan_drift"
        force_seed, position_seed = 649078, 251737
    elif jitter:
        block, profiles, sensors, study = 13, JITTER, 100, "encoder_jitter"
        force_seed, position_seed = 418326, 301243
    elif curvature:
        block, profiles, sensors, study = 12, CURVATURE, 100, "torque_curvature"
        force_seed, position_seed, delay = 119270, 451318, 10
    elif lag_weights is not None:
        if lag_weights not in LAG_DATASETS:
            raise ValueError("lag_weights must be repeat, fresh or confirm")
        delay, profiles, sensors, study = 10, LAG_WEIGHTS, 100, "lag_weights_"+lag_weights
        block, force_seed, position_seed = LAG_DATASETS[lag_weights]
    elif multirate:
        block, profiles, sensors, study = 9, MULTIRATE, 100, "multirate"
    elif spikes:
        block, profiles, sensors, study = 8, SPIKES, 100, "encoder_spikes"
    elif delay_validation:
        block, profiles, sensors, study = 7, DELAY_VALIDATION, 100, "delay_validation"
        delay = 10
    elif adaptive:
        block, profiles, sensors, study = 6, ADAPTIVE, 100, "adaptive_replan"
    elif delay is not None:
        block, profiles, sensors, study = 5, DELAY, 100, "encoder_delay"
    elif transfer:
        block, profiles, sensors, study = 4, TRANSFER, 100, "reference_transfer"
    elif fusion is not None:
        block, profiles, sensors, study = 3, FUSION, fusion, "encoder_fusion"
    elif margins:
        block, profiles, sensors = 2, MARGINS, 100
    elif tracking or sensors is not None:
        profiles = TRACKING if tracking else SENSORS
    elif validation:
        study, profiles, force_seed, position_seed = "tube", VALIDATION, 952301, 862057
    else:
        study, profiles, force_seed, position_seed = "tube", PROFILES, 739621, 401382
    index += block*CASES
    if clean:
        profiles = {k: v for k, v in profiles.items() if v.damping is None}
    if selected is not None:
        if not selected or any(k not in profiles for k in selected):
            raise ValueError(f"select profiles from {', '.join(profiles)}")
        profiles = {k: v for k, v in profiles.items() if k in selected}
    options = scenario(index, seed=force_seed)
    options["forward_amplitude"] = forward_amplitude
    velocity = options.pop("joint_velocity_noise")
    steps = len(velocity)*cycles
    schedule = None
    # Alternate in pairs so each phase covers both fixed and variable
    # amplitudes. Choose before running the controller, never from its state.
    start_step = (240, 960)[index//2 % 2] if recovery == "aligned" else None
    phased = recovery in (
        "feedback_stress", "reacquire", "settle", "reserve_check", "cone_check",
        "reserve_timing", "reserve_validation", "reserve_guard", "axis_check", "axis_validation",
        "axis_holdout", "pair_check", "limit_check", "response_check", "speed_check",
    )
    if phased:
        # Counterbalance amplitude, force-direction family and push
        # duration at both phases over the complete 96-case block.
        start_step = (240, 960)[index//4 % 2]
    restart_spike = recovery in ("restart", "reserve_random", "axis_random", "pair_random", "pair_holdout",
                                 "pair_validation", "limit_random", "limit_validation",
                                 "response_random", "response_validation",
                                 "speed_random", "speed_validation", "speed_holdout") or phased
    if loss_block is not None:
        schedule = fixed_loss_schedule(steps, 257461+index, loss_block, start_step=start_step)
    elif jitter:
        schedule = packet_schedule(steps, 257461+index)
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
        if spikes or jitter:
            # One randomly signed angle glitch per second, away from initialization.
            rng = np.random.default_rng(43204+index)
            segments = steps//200
            ticks = np.arange(segments)*200+rng.integers(1, 199, segments)
            if restart_spike:
                # Move that second's glitch to the first *sample* after
                # each outage. Transport delays may reorder arrivals.
                resumed = np.flatnonzero((schedule[:-1] < 0) & (schedule[1:] >= 0))+1
                ticks[resumed//200] = resumed
            joints = rng.integers(0, position.shape[1], segments)
            position[ticks, joints] += .003*rng.choice([-1., 1.], segments)
        options.update(joint_velocity_noise=velocity, joint_position_noise=position)
    runs = []
    trace_pair = None
    if html is not None and any(c.joint_step_pairs for c in profiles.values()):
        trace_pair = next(c.joint_step_pairs[0][:2] for c in profiles.values() if c.joint_step_pairs)
    for name, config in profiles.items():
        frames = [] if html is not None else None
        # Match the fraction of a fixed position error left after 100 ms.
        feedback = .1 if config.period == .1 else 1.-.9**(config.period/.1)
        # All curves share the same saturated gain.
        if config.feedback_ramp is not None:
            feedback *= 2.
        encoder = None
        if config.fusion:
            noise = dict(position_sigma=sigma*config.sigma_scale, velocity_sigma=.003,
                         correlation_time=-.005/np.log(.95), innovation_limit=config.innovation_limit,
                         bias_limit=config.bias_limit, innovation_cap=config.innovation_cap)
            if jitter:
                encoder = PacketStream(schedule, discard_old=name.startswith("discard"), **noise)
            else:
                encoder = JointEncoderFilter(**noise)
        lag = 0 if name == "synchronized" else delay
        if spikes:
            lag = 4 if name in ("lag20", "lag20clip") else 0
        sensor = _PositionDelay(lag, name, encoder) if lag else encoder
        if multirate:
            sensor = _SparsePosition(name, config.position_stride, encoder)
        reserve_schedule = None
        if config.reserve_ceiling is not None:
            reserve_schedule = AgeReserve(encoder, ceiling=config.reserve_ceiling,
                                          start_age=config.reserve_start_age,
                                          ramp_steps=config.reserve_ramp_steps)
        tracking_schedule = AgeTrackingRate(encoder, config.tracking_rate) if config.age_tracking else None
        row = trial(
            "tube", **options, steps=steps, reference="mpc", periodic_feedback=feedback,
            replan_period=config.period, periodic_velocity_feedback=0., jerk_preview=True,
            position_feedback_ramp=config.feedback_ramp, position_feedback_curve=config.feedback_curve,
            early_replan_error=config.early_error, early_replan_mode=config.early_mode,
            min_replan_period=.01 if config.early_error is not None else None,
            com_tracking_rate=config.tracking_rate,
            com_kalman_alpha=config.kalman_alpha, com_bias_limit=.2, posture_radius=config.posture_radius,
            posture_rate=8., reserve_schedule=reserve_schedule, joint_radii=config.joint_radii,
            joint_limit_margins=config.joint_limit_margins, joint_speed_damping=config.joint_speed_damping,
            propagate_after=config.propagate_after, stabilization_rate=config.stabilization_rate,
            tracking_schedule=tracking_schedule, resume_delay=config.resume_delay,
            joint_rates=config.joint_rates, com_radius=config.radius, com_rate=8., budget=[1., 5., 3.],
            torque_curvature_weight=config.torque_curvature_weight,
            torque_step_limit=.5, torque_step_weight=config.torque_step_weight,
            joint_step_weights=config.joint_step_weights, joint_step_pairs=config.joint_step_pairs,
            trace_pair=trace_pair,
            projection_start="crossed",
            projection_solver=projection_solver, contact_reserve=config.reserve,
            joint_velocity_error=None if clean else config.velocity_error,
            encoder_filter=sensor, com_reference_alpha=config.reference_alpha,
            com_reference_kernel=config.reference_kernel,
            contact_velocity_damping=config.damping,
            contact_position_damping=config.position_damping,
            posture_decay_rate=config.posture_decay, com_decay_rate=config.com_decay, frames=frames,
        )
        row.update(case=index, study=study, profile=name, cycles=cycles, position_sigma_rad=sigma,
                   validation=validation,
                   peak_velocity_noise_rad_s=0. if clean else float(np.max(abs(velocity))))
        if block >= 3:
            row["encoder_fusion"] = config.fusion
        if multirate:
            row["position_stride"] = config.position_stride
        if delay_validation or lag_weights is not None or curvature or coordinated is not None:
            row["filter_position_sigma_rad"] = sigma*config.sigma_scale
        if lag is not None:
            row["position_lag_steps"] = lag
        if spikes:
            row.update(innovation_limit=config.innovation_limit, spike_size_rad=.003,
                       clipped_innovations=encoder.clipped_innovations)
        if jitter:
            row.update(innovation_limit=config.innovation_limit, spike_size_rad=.003,
                       max_position_lag_steps=MAX_DELAY, dropped_packets=int(np.sum(schedule < 0)),
                       received_packets=encoder.received, discarded_packets=encoder.discarded,
                       clipped_innovations=encoder.filter.clipped_innovations)
        if config.innovation_cap is not None:
            row["innovation_cap_rad"] = config.innovation_cap
        if config.bias_limit is not None:
            row.update(bias_limit_rad_s=config.bias_limit, clipped_biases=encoder.filter.clipped_biases)
        if loss_block is not None:
            row["loss_block_steps"] = loss_block
        if restart_spike:
            row["restart_spike_steps"] = resumed.tolist()
        if start_step is not None:
            row["loss_start_step"] = start_step
        if outage is not None:
            row["outer_posture_radius_rad"] = .35
        if tracking_schedule is not None:
            row.update(scheduled_ticks=tracking_schedule.active_ticks,
                       minimum_tracking_rate_per_s=tracking_schedule.minimum)
        if reserve_schedule is not None:
            row.update(reserve_start_age_steps=reserve_schedule.start_age,
                       reserve_ramp_steps=reserve_schedule.ramp_steps,
                       age_reserve_ticks=reserve_schedule.active_ticks,
                       peak_contact_reserve=reserve_schedule.peak_reserve)
        row["observed_excesses"] = observed_excesses(row)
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
    dataset.add_argument("--recovery", choices=tuple(RECOVERY_SEEDS),
                         help="compare fixed-contact rate propagation and integration correction")
    dataset.add_argument("--outage", choices=("screen", "validation"),
                         help="800 ms angle outage, compare fixed and age-dependent cone reserves")
    dataset.add_argument("--loss-block", choices=LOSS_BLOCKS, type=int,
                         help="window inputs with exactly 10%% lost angles, 0 scattered or block size in ticks")
    dataset.add_argument("--window", action="store_true",
                         help="compare finite soft corrections under jitter, cases 1536..1631")
    dataset.add_argument("--coordinated", choices=tuple(SENSING),
                         help="pair MPC error triggers with WBC reference blending, cases 1440..1535")
    dataset.add_argument("--drift", action="store_true",
                         help="compare absolute and incremental MPC tracking error, cases 1344..1439")
    dataset.add_argument("--jitter", action="store_true",
                         help="compare late packet replay under loss, jitter and spikes, cases 1248..1343")
    dataset.add_argument("--curvature", action="store_true",
                         help="compare second differences of torque at 50 ms position lag, cases 1152..1247")
    dataset.add_argument("--lag-weights", choices=tuple(LAG_DATASETS),
                         help="compare WBC settings at 50 ms angle lag on the original or independent inputs")
    dataset.add_argument("--multirate", action="store_true",
                         help="sample angles at 20, 50 or 200 Hz with 200 Hz rates, case IDs 864..959")
    dataset.add_argument("--spikes", action="store_true",
                         help="compare clipped innovations during 3 mrad encoder spikes, case IDs 768..863")
    dataset.add_argument("--delay-validation", action="store_true",
                         help="check 50 ms position lag on independent case IDs 672..767")
    dataset.add_argument("--adaptive", action="store_true",
                         help="compare error-triggered refreshes with 10 ms replanning, case IDs 576..671")
    dataset.add_argument("--delay", type=int, choices=(1, 4, 10),
                         help="delay joint angles by this many 5 ms samples, case IDs 480..575")
    dataset.add_argument("--transfer", action="store_true",
                         help="compare soft reference blending with 10 ms replanning, case IDs 384..479")
    dataset.add_argument("--fusion", type=int, choices=(10, 100, 200),
                         help="compare encoder fusion at this position sigma in µrad, case IDs 288..383")
    dataset.add_argument("--sensors", type=int, choices=(10, 25, 50, 100),
                         help="compare anchor-based encoder correction at this position sigma in µrad")
    dataset.add_argument("--tracking", action="store_true",
                         help="compare a tighter velocity error allowance, tracking gains and MPC periods")
    dataset.add_argument("--clean", action="store_true", help="omit sensor noise and velocity fitting")
    parser.add_argument("--profile", action="append", help="run only this profile (repeatable)")
    parser.add_argument("--forward-amplitude", type=float, default=0.,
                        help="add an X target in metres at twice the lateral frequency")
    parser.add_argument("--cycles", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--projection-solver", choices=("python", "native"), default="python")
    parser.add_argument("--html", type=Path, help="write a single scenario's offline replay")
    args = parser.parse_args()
    if args.all and args.html is not None:
        parser.error("select a single --case for --html")
    for case in range(CASES) if args.all else (args.case,):
        for result in compare(case, clean=args.clean, validation=args.validation, tracking=args.tracking,
                              sensors=args.sensors, cycles=args.cycles, margins=args.margins, fusion=args.fusion,
                              transfer=args.transfer, delay=args.delay, adaptive=args.adaptive,
                              delay_validation=args.delay_validation, spikes=args.spikes,
                              jitter=args.jitter, curvature=args.curvature, drift=args.drift,
                              multirate=args.multirate, lag_weights=args.lag_weights,
                              coordinated=args.coordinated, window=args.window,
                              loss_block=args.loss_block, outage=args.outage, recovery=args.recovery,
                              selected=args.profile, forward_amplitude=args.forward_amplitude,
                              projection_solver=args.projection_solver, html=args.html):
            print(json.dumps(result, allow_nan=False), flush=True)
