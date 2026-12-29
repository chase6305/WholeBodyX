"""Disturbance tubes for a velocity integrator with bounded control changes."""

from math import ulp
from numbers import Real

import numpy as np

from .mpc import PlanResult, _velocity_changes
from .preview_mpc import FeedforwardJointMPC
from .qp import QPResult, _immutable
from .types import VelocityCommand


def _allowance(value, limits, name):
    value = np.asarray(value)
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real")
    if value.ndim == 0:
        value = np.full(limits.lower.shape, value.item())
    result = _immutable(value)
    if result.shape != limits.lower.shape or not np.isfinite(result).all() or (result < 0.).any():
        raise ValueError(f"{name} must be nonnegative and finite for each joint")
    return result


class TubeJointMPC(FeedforwardJointMPC):
    """Nominal preview with bounded additive position errors at every tick.

    disturbance is an absolute displacement bound per interval. feedback is
    the fraction of the current position error to remove during one dt.
    velocity_reserve lets a task controller deviate from this feedback in
    either direction. Both bounds can be scalars or per-joint vectors.

    solve and solve_trajectory return a nominal JointPlan. Use command or
    velocity_constraint at every plan knot, with the same control dt. A
    different tracking law need not respect this tube. Replanning or reset
    invalidates the previous policy, including when the new solve fails.
    """

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None, *, disturbance, feedback=.5,
                 velocity_reserve=0., feedforward_gain=0., slew_weight=0.):
        if (isinstance(feedback, bool) or not isinstance(feedback, Real)
                or not 0. < float(feedback) <= 1.):
            raise ValueError("feedback must lie in (0, 1]")
        self._feedback = float(feedback)
        self._policy = None
        super().__init__(limits, horizon, dt, tracking_weight, control_weight,
                         terminal_weight, solver, feedforward_gain=feedforward_gain,
                         slew_weight=slew_weight)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self._disturbance = _allowance(disturbance, self.limits, "disturbance")
                self._reserve = _allowance(velocity_reserve, self.limits, "velocity_reserve")
                self._tighten()
        except FloatingPointError as exc:
            raise ValueError("unrepresentable tube margins") from exc

    feedback = property(lambda self: self._feedback)
    disturbance = property(lambda self: self._disturbance)
    velocity_reserve = property(lambda self: self._reserve)
    radii = property(lambda self: self._radii)
    hold_radius = property(lambda self: self._hold_radius)

    def _tighten(self):
        limit, dt, alpha = self.limits, self.dt, self.feedback
        h = self.velocity_reserve
        d = self.disturbance + dt*h
        gain = alpha / dt
        hold = d / alpha
        half_width = .5*limit.upper - .5*limit.lower
        if (not np.isfinite(gain) or (hold > half_width).any()
                or (d/dt + h > limit.velocity).any()):
            raise ValueError("tube cannot hold within position or velocity limits")
        radii = np.zeros((self.horizon + 1, len(d)))
        for k in range(self.horizon):
            radii[k+1] = (1. - alpha) * radii[k] + d
        self._radii, self._hold_radius = _immutable(radii), _immutable(hold)
        # After the nominal horizon, holding the last position with zero
        # nominal speed must still allow the same bounded feedback action.
        position = radii[1:].copy()
        position[-1] = hold
        # The integrator checks injected offsets without any position
        # tolerance. Leave a small roundoff margin where there is room.
        position += np.minimum(1e-8, .5*np.maximum(half_width - position, 0.))
        speed = limit.velocity - (gain*radii[:-1] + h)
        lower, upper = self._lower.reshape(-1, len(d)), self._upper.reshape(-1, len(d))
        n = self.horizon
        lower[n:2*n] += position
        upper[n:2*n] -= position
        if limit.acceleration is not None:
            slew = dt*limit.acceleration
            if (2.*(gain*d + h) > slew).any():
                raise ValueError("tube cannot hold within acceleration limits")
            # e[k+1] - e[k] = -alpha*e[k] + dt*eta[k] + w[k].
            # eta is the allowed task correction, |eta| <= h.
            remaining = slew - (gain*(alpha*radii[:-1] + d) + 2.*h)
            lower[2*n], upper[2*n] = h - slew, slew - h
            lower[2*n+1:], upper[2*n+1:] = -remaining[:-1], remaining[:-1]
            speed[-1] = np.minimum(speed[-1], remaining[-1])
        lower[:n], upper[:n] = -speed, speed
        if not np.isfinite(lower).all() or not np.isfinite(upper).all() or (lower > upper).any():
            raise ValueError("invalid tightened tube bounds")

    def reset(self):
        self._policy = None
        super().reset()

    def solve(self, state, goal):
        self._policy = None
        return super().solve(state, goal)

    def solve_trajectory(self, state, targets):
        self._policy = None
        return super().solve_trajectory(state, targets)

    def _solve(self, state, problem):
        result = super()._solve(state, problem)
        plan = result.plan
        if plan is None:
            return result
        rows = [plan.velocities, plan.positions[1:]]
        if self.limits.acceleration is not None:
            rows.append(_velocity_changes(plan.velocities, state.v))
        values = np.concatenate(rows).ravel()
        violation = max(0., np.max(self._lower - values), np.max(values - self._upper))
        if violation > 1e-8 or not np.isfinite(values).all():
            self._last_plan = None
            return PlanResult(QPResult("error", iterations=result.solver.iterations,
                                       violation=violation, detail="plan violates tightened bounds"))
        self._policy = plan.stamp, _immutable(plan.positions), _immutable(plan.velocities)
        return result

    def _center(self, state):
        self.limits.check_state(state)
        if self._policy is None:
            raise ValueError("tube requires a successful plan")
        start, positions, velocities = self._policy
        dt, now = self.dt, state.stamp
        if not start <= now < start + len(velocities)*dt:
            raise ValueError("tube plan is future-dated or expired")
        k = round((now - start)/dt)
        tol = min(dt/16., (k + 2)*max(ulp(now), ulp(start), ulp(dt)))
        if k >= len(velocities) or abs(now - (start + k*dt)) > tol:
            raise ValueError("tube feedback requires one sample per plan interval")
        error = state.q - positions[k]
        if (np.abs(error) > self.radii[k] + 1e-8).any():
            raise ValueError("measured position is outside the tube")
        center = velocities[k] - (self.feedback/dt)*error
        lo, hi = self.limits.velocity_bounds(state, dt)
        if ((lo > hi) | (center < lo - 1e-6) | (center > hi + 1e-6)).any():
            raise ValueError("tube feedback violates measured joint limits")
        return center

    def command(self, state):
        """Apply feedback on the most recent nominal plan for one interval."""
        return VelocityCommand(self._center(state), state.stamp, state.stamp + self.dt)

    def velocity_constraint(self, state):
        """Bound the velocity changes a ConstrainedWBC may make at this knot."""
        from .constrained_wbc import VelocityConstraint

        center = self._center(state)
        h = self.velocity_reserve
        return VelocityConstraint(np.eye(len(h)), center - h, center + h)
