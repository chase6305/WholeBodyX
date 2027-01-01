"""Synchronous, clock-based acceptance and scheduling of CoM preview plans."""

from dataclasses import dataclass
from math import expm1, log1p
from time import perf_counter

import numpy as np

from .centroidal import CoMPlan, _jerk_targets
from .dynamics_types import CoMReference, CoMState
from .types import array, positive
from .runtime import _deadline_reached


@dataclass(frozen=True)
class CoMReferenceUpdate:
    reference: CoMReference | None
    reason: str
    solve_ms: float | None = None
    tracking_error: float | None = None
    continuity_fallback: bool = False
    detail: str = ""

    @property
    def success(self):
        return self.reference is not None

    @property
    def replanned(self):
        return self.success and self.solve_ms is not None


def _feedback(value, name):
    gain = np.asarray(value)
    if gain.ndim or gain.dtype.kind not in "iuf" or not 0. <= gain <= 1.:
        raise ValueError(f"{name} must be a scalar in [0, 1]")
    return float(gain)


def _elapsed_gain(gain, fraction):
    # Preserve the residual fraction of a fixed error over a full period.
    if fraction == 1. or gain in (0., 1.):
        return gain
    return -expm1(fraction*log1p(-gain))


class CoMReferenceManager:
    """Accept fixed-height preview plans and retain acceleration continuity.

    planner implements plan(), reset(), validate_plan(), horizon and dt. The
    validator returns the maximum physical constraint violation (<=1e-6).
    preview(stamps) returns horizon-by-2 positions and velocities at the knots.
    A third array of interval jerks is optional for planners accepting target_jerks.
    Preview is called only when planning. Vertical reference components pass through.
    periodic_feedback controls the fraction of measured horizontal position
    and velocity error applied at a scheduled replan. periodic_velocity_feedback
    optionally overrides only the velocity fraction. Other refreshes always
    use measured position and velocity. The default is full feedback.

    Optional position_feedback_ramp (metres) scales the scheduled
    position gain from zero to periodic_feedback as the largest absolute
    horizontal error increases from zero to that distance. The default
    position_feedback_curve="linear" uses the capped error fraction.
    "quadratic" squares this fraction, attenuating small corrections.
    "smoothstep" uses the cubic u²(3−2u) with zero slope at both ends.
    The velocity gain is independent. Early updates apply elapsed-time
    scaling after the ramp. Recovery still uses the measured state.

    Set early_replan_error (metres, max horizontal component) together
    with min_replan_period (seconds) to request an earlier scheduled
    refresh. With early_replan_mode="drift", trigger on the change in
    signed tracking error since the plan was accepted. This avoids repeated
    refreshes for a steady residual left by partial position feedback.
    Tracking tolerance and reported errors always use absolute error.
    Feedback gains account for the elapsed interval. Forced
    refreshes, expired plans and tracking failures bypass this schedule.
    """

    def __init__(self, planner, *, replan_period=0.1, tracking_tolerance=0.03,
                 periodic_feedback=1., periodic_velocity_feedback=None, position_feedback_ramp=None,
                 position_feedback_curve="linear", early_replan_error=None,
                 min_replan_period=None, early_replan_mode="absolute"):
        if not all(
            callable(getattr(planner, name, None)) for name in ("plan", "reset", "validate_plan")
        ):
            raise TypeError("CoM planner must implement plan, reset, and validate_plan")
        self.planner = planner
        if (
            isinstance(planner.horizon, bool)
            or not isinstance(planner.horizon, (int, np.integer))
            or planner.horizon < 1
        ):
            raise ValueError("CoM planner horizon must be a positive integer")
        self._horizon, self._dt = int(planner.horizon), positive(planner.dt, "planner dt")
        self.replan_period = positive(replan_period, "replan period")
        self.tracking_tolerance = positive(tracking_tolerance, "tracking tolerance")
        if not isinstance(early_replan_mode, str) or early_replan_mode not in ("absolute", "drift"):
            raise ValueError("early_replan_mode must be absolute or drift")
        if early_replan_mode == "drift" and early_replan_error is None:
            raise ValueError("drift mode requires early_replan_error")
        self._early_replan_mode = early_replan_mode
        if (early_replan_error is None) != (min_replan_period is None):
            raise ValueError("set both early_replan_error and min_replan_period")
        if early_replan_error is not None:
            for name, value, bound in (("early_replan_error", early_replan_error, self.tracking_tolerance),
                                       ("min_replan_period", min_replan_period, self.replan_period)):
                scalar = np.asarray(value)
                if scalar.ndim or scalar.dtype.kind not in "iuf" or not 0. < float(value) < bound:
                    raise ValueError(f"{name} must be positive and less than {bound}")
        self.early_replan_error = None if early_replan_error is None else float(early_replan_error)
        self.min_replan_period = None if min_replan_period is None else float(min_replan_period)
        if position_feedback_ramp is not None:
            ramp = np.asarray(position_feedback_ramp)
            if ramp.ndim or ramp.dtype.kind not in "iuf" or not 0. < float(ramp) <= self.tracking_tolerance:
                raise ValueError("position_feedback_ramp must be positive and within tracking_tolerance")
            position_feedback_ramp = float(ramp)
        if not isinstance(position_feedback_curve, str) or position_feedback_curve not in (
                "linear", "quadratic", "smoothstep"):
            raise ValueError("position_feedback_curve must be linear, quadratic or smoothstep")
        if position_feedback_curve != "linear" and position_feedback_ramp is None:
            raise ValueError("nonlinear position_feedback_curve requires position_feedback_ramp")
        self._position_feedback_curve = position_feedback_curve
        self._position_feedback_ramp = position_feedback_ramp
        self._periodic_feedback = _feedback(periodic_feedback, "periodic_feedback")
        self._periodic_velocity_feedback = (
            self._periodic_feedback if periodic_velocity_feedback is None
            else _feedback(periodic_velocity_feedback, "periodic_velocity_feedback")
        )
        self._clear()

    @property
    def early_replan_mode(self):
        return self._early_replan_mode

    @property
    def periodic_feedback(self):
        return self._periodic_feedback

    @property
    def position_feedback_ramp(self):
        return self._position_feedback_ramp

    @property
    def position_feedback_curve(self):
        return self._position_feedback_curve

    @property
    def periodic_velocity_feedback(self):
        return self._periodic_velocity_feedback

    def _early_due(self, stamp, control_dt, error, residual):
        if self.early_replan_error is None:
            return False
        start = self.plan.stamp
        if not _deadline_reached(stamp, start+self.min_replan_period, start, control_dt):
            return False
        if self.early_replan_mode == "drift":
            error = np.max(np.abs(residual-self._initial_residual))
        return error >= self.early_replan_error

    def _periodic_origin(self, measured, sample, fraction=1.):
        ramp = self.position_feedback_ramp
        if ramp is None and self.periodic_feedback == self.periodic_velocity_feedback == 1.:
            return measured
        position, velocity, _ = sample
        dp = measured.position[:2] - position
        dv = measured.velocity[:2] - velocity
        # Avoid masking a fast divergence even if the current position is close.
        if np.max(np.abs(dp + self.replan_period * dv)) > self.tracking_tolerance:
            return measured
        gain = self.periodic_feedback
        if ramp is not None:
            scale = min(float(np.max(np.abs(dp))), ramp) / ramp
            if self.position_feedback_curve == "quadratic":
                scale *= scale
            elif self.position_feedback_curve == "smoothstep":
                scale = scale*scale*(3.-2.*scale)
            gain *= scale
        return CoMState(
            np.r_[position + _elapsed_gain(gain, fraction) * dp, measured.position[2]],
            np.r_[velocity + _elapsed_gain(self.periodic_velocity_feedback, fraction) * dv, measured.velocity[2]],
            measured.acceleration, measured.stamp,
        )

    def _clear(self):
        self.plan = None
        self._last_stamp = self._next_replan = None
        self._clock_invalid = False
        self._pending_reason = "initial"
        self._initial_residual = None
        self.continuity_fallbacks = 0
        self.early_replans = 0

    def invalidate(self, reason="forced"):
        self.plan = None
        self._next_replan = None
        self._initial_residual = None
        self._pending_reason = reason

    def reset(self):
        self.invalidate()
        self.planner.reset()
        self._clear()

    def _accept(self, plan, measured, seed, control_dt):
        if not isinstance(plan, CoMPlan):
            raise ValueError("CoM planner must return a CoMPlan")
        plan = CoMPlan(plan.states, plan.jerks, plan.stamp, plan.dt, plan.height, plan.gravity)
        if (
            plan.stamp != measured.stamp
            or plan.valid_until < measured.stamp + control_dt
            or plan.dt != self._dt
            or len(plan.jerks) != self._horizon
        ):
            raise ValueError("CoM plan must cover the current interval and match planner timing")
        expected = np.stack((measured.position[:2], measured.velocity[:2], seed))
        if not np.allclose(plan.states[0], expected, rtol=0, atol=1e-6):
            raise ValueError("CoM plan does not start at the supplied state")
        violation = self.planner.validate_plan(plan)
        if not np.isfinite(violation) or not 0 <= violation <= 1e-6:
            raise ValueError("CoM plan violates physical preview bounds")
        return plan

    def update(self, measured, desired, control_dt, *, preview=None, force=False):
        if not isinstance(measured, CoMState) or not isinstance(desired, CoMReference):
            raise ValueError("CoM runtime requires CoMState and CoMReference values")
        control_dt = positive(control_dt, "control dt")
        stamp, end = measured.stamp, measured.stamp + control_dt
        if not desired.covers(stamp, control_dt):
            raise ValueError("desired CoM reference must cover the current control interval")
        if self._clock_invalid or (self._last_stamp is not None and stamp < self._last_stamp):
            self._clock_invalid = True
            self.invalidate("clock_rollback")
            return CoMReferenceUpdate(
                None, "clock_rollback", detail="clock moved backward; reset the runtime"
            )
        self._last_stamp = stamp
        previous = self.plan
        previous_sample = None
        error = None
        if previous is not None and previous.stamp <= stamp < previous.valid_until:
            previous_sample = previous.sample(stamp)
            residual = measured.position[:2] - previous_sample[0]
            error = float(np.max(np.abs(residual)))
        if force:
            reason = "forced"
        elif previous is None:
            reason = self._pending_reason
        elif not previous.stamp <= stamp < previous.valid_until:
            reason = "expired"
        elif end > previous.valid_until:
            reason = "coverage"
        elif error > self.tracking_tolerance:
            reason = "tracking_error"
        elif _deadline_reached(stamp, self._next_replan, previous.stamp, control_dt):
            reason = "periodic"
        elif self._early_due(stamp, control_dt, error, residual):
            reason = "early"
        else:
            reason = "reused"
        solve_ms, fallback = None, False
        if reason != "reused":
            self.invalidate(reason)
            started = perf_counter()
            try:
                if self.planner.horizon != self._horizon or self.planner.dt != self._dt:
                    raise ValueError(
                        "CoM planner timing changed; construct a new reference manager"
                    )
                options = {}
                if preview is None:
                    targets = np.tile(desired.position[:2], (self._horizon, 1))
                    velocities = np.tile(desired.velocity[:2], (self._horizon, 1))
                else:
                    stamps = stamp + (np.arange(self._horizon) + 1) * self._dt
                    targets, velocities, *extra = preview(stamps)
                    if extra:
                        if len(extra) != 1:
                            raise ValueError("CoM preview expects positions, velocities and optional jerks")
                        options["target_jerks"] = _jerk_targets(extra[0], self._horizon)
                    targets, velocities = (
                        array(targets, 2, "CoM preview targets"),
                        array(velocities, 2, "CoM preview velocities"),
                    )
                expected_shape = (self._horizon, 2)
                if targets.shape != expected_shape or velocities.shape != expected_shape:
                    raise ValueError("CoM preview must match the planner horizon")
                origin = measured
                if reason in ("periodic", "early"):
                    fraction = (stamp-previous.stamp)/self.replan_period if reason == "early" else 1.
                    origin = self._periodic_origin(measured, previous_sample, fraction)
                seed = measured.acceleration[:2]
                can_continue = previous_sample is not None
                if can_continue:
                    seed = previous_sample[2]
                try:
                    plan = self.planner.plan(
                        origin.position[:2],
                        origin.velocity[:2],
                        seed,
                        targets,
                        stamp,
                        target_velocities=velocities,
                        **options,
                    )
                except RuntimeError:
                    if not can_continue:
                        raise
                    fallback = True
                    self.continuity_fallbacks += 1
                    origin = measured
                    seed = measured.acceleration[:2]
                    plan = self.planner.plan(
                        measured.position[:2],
                        measured.velocity[:2],
                        seed,
                        targets,
                        stamp,
                        target_velocities=velocities,
                        **options,
                    )
                plan = self._accept(plan, origin, seed, control_dt)
                next_replan = stamp + self.replan_period
                if self.min_replan_period is not None and stamp+self.min_replan_period <= stamp:
                    raise ValueError("early replan deadline cannot be represented")
                if not np.isfinite(next_replan) or next_replan <= stamp:
                    raise ValueError("CoM replan deadline cannot be represented")
            except (ValueError, RuntimeError) as exc:
                return CoMReferenceUpdate(
                    None, reason, (perf_counter() - started) * 1000, error, fallback, str(exc)
                )
            self.plan, self._next_replan = plan, next_replan
            if self.early_replan_mode == "drift":
                self._initial_residual = measured.position[:2]-plan.states[0, 0]
            if reason == "early":
                self.early_replans += 1
            solve_ms = (perf_counter() - started) * 1000
        # Reuse the sample that established tracking error when no plan changed.
        position, velocity, acceleration = (
            previous_sample if reason == "reused" else self.plan.sample(stamp)
        )
        reference = CoMReference(
            np.concatenate((position, desired.position[2:])),
            stamp,
            end,
            velocity=np.concatenate((velocity, desired.velocity[2:])),
            acceleration=np.concatenate((acceleration, desired.acceleration[2:])),
        )
        return CoMReferenceUpdate(reference, reason, solve_ms, error, fallback)
