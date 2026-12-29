"""Fixed-goal joint MPC by discrete terminal reachability."""

import numpy as np

from .mpc import (
    JointPlan, PlanResult, _JointGrid, _joint_plan_violation, _time_window,
)
from .qp import QPResult, _immutable, _real_qp_array


def _least_effort(lower, upper, amount):
    """Minimize sum(v**2) per column subject to boxes and a prescribed sum.

    The equality multiplier gives v[i] = clip(level, lower[i], upper[i]).
    Sweep the breakpoints of this piecewise linear sum, starting at zero
    in the direction of the required change to avoid subtracting large
    nearly equal velocity ranges for small targets.
    """
    steps, joints = lower.shape
    base = np.clip(0., lower, upper)
    delta = amount - base.sum(axis=0)
    positive = delta >= 0.
    starts = np.maximum(0., np.where(positive, lower, -upper))
    ends = np.maximum(0., np.where(positive, upper, -lower))
    knots = np.concatenate((starts, ends))
    order = np.argsort(knots, axis=0)
    knots = np.take_along_axis(knots, order, axis=0)
    # Each lower bound adds a unit of slope and each upper removes one.
    slope = np.cumsum(np.where(order < steps, 1, -1), axis=0)[:-1]
    rise = np.zeros_like(knots)
    np.cumsum(slope * np.diff(knots, axis=0), axis=0, out=rise[1:])
    target = np.minimum(abs(delta), rise[-1])
    row = (rise[1:] < target).sum(axis=0)
    col = np.arange(joints)
    level = knots[row, col] + (target - rise[row, col]) / np.maximum(1, slope[row, col])
    return np.clip(np.where(positive, level, -level), lower, upper)


class ReachabilityJointMPC:
    """Project a fixed goal onto reachable rest positions, then minimize time.

    Within the first common stopping interval, minimize squared velocities.
    All remaining commands are zero. Only joint box and slew constraints are
    supported, so the reachable interval calculation separates by joint.
    """

    def __init__(self, limits, horizon=15, dt=.1):
        self._settings = _JointGrid(limits, horizon, dt)
        if self.limits.acceleration is None:
            spread = np.full((self.horizon, 1), np.inf)
            spread[0] = 0.
        else:
            with np.errstate(over="raise", invalid="raise"):
                try:
                    spread = np.arange(self.horizon)[:, None] * (self.dt * self.limits.acceleration)
                except FloatingPointError as exc:
                    raise ValueError("nonfinite acceleration envelope") from exc
        self._spread = _immutable(spread)

    limits = property(lambda self: self._settings.limits)
    horizon = property(lambda self: self._settings.horizon)
    dt = property(lambda self: self._settings.dt)

    def reset(self):
        """No warm start or solver state is retained."""

    def _commands(self, state, goal):
        # The first interval includes the mandatory braking excursion. If
        # the measured position starts outside the box it must re-enter at
        # the first knot. Propagate that tighter interval to later knots.
        first_lo, first_hi = self.limits.velocity_bounds(state, self.dt)
        if (first_lo > first_hi).any():
            return None
        speed = self.limits.velocity
        forward_lo = np.maximum(first_lo - self._spread, -speed)
        forward_hi = np.minimum(first_hi + self._spread, speed)
        minimum = np.maximum(first_lo, -first_hi)
        eps = 32 * np.finfo(float).eps
        endpoint = np.clip(goal, self.limits.lower, self.limits.upper)
        # A plan may have reached a small coordinate after traversing the
        # joint range. Account for integration error before this replan.
        extent = np.maximum(abs(self.limits.lower), abs(self.limits.upper))
        travel = np.minimum(extent, self.horizon * self.dt * speed)
        resolution = eps * np.maximum(abs(state.q), travel) / self.dt
        boundary = np.minimum(1e-10, resolution + eps * abs(state.v))

        def envelope(k):
            cap = self._spread[k-1::-1]
            if (minimum > cap[0] + boundary).any():
                return None
            # Clip tiny roundoff inversions at an exact braking boundary.
            lo = np.clip(forward_lo[:k], -cap, cap)
            hi = np.clip(forward_hi[:k], -cap, cap)
            return lo, hi, lo.sum(axis=0), hi.sum(axis=0)

        best = envelope(self.horizon)
        if best is None:
            return None
        amount = np.clip((endpoint - state.q) / self.dt, *best[2:])
        # Padding with zero preserves feasibility, so the stopping intervals
        # are nested. Compare displacements in units of summed velocity.
        left, right = 0, self.horizon
        while right - left > 1:
            k = (left + right) // 2
            band = envelope(k)
            if band is not None:
                # Do not round a small but representable goal to zero.
                tol = 0. if k == 1 else np.minimum(
                    1e-10 / self.dt, resolution + eps * k * np.minimum(speed, self._spread[k-1])
                )
                if (band[2] - tol <= amount).all() and (amount <= band[3] + tol).all():
                    right, best = k, band
                    continue
            left = k

        # Adjacent envelope endpoints differ by at most one slew limit,
        # so clipping a constant preserves slew. The only sign reversal
        # possible is after braking an opposite initial motion to zero.
        velocity = np.zeros_like(forward_lo)
        velocity[:right] = _least_effort(*best[:2], amount)
        return right, velocity, amount

    def solve(self, state, goal):
        self.limits.check_state(state)
        _time_window(state.stamp, self.dt, self.horizon)
        goal = _real_qp_array(goal, 1, "goal")
        if goal.shape != state.q.shape:
            raise ValueError("goal and state dimensions differ")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                solution = self._commands(state, goal)
        except FloatingPointError:
            return PlanResult(QPResult("error", detail="nonfinite reachability calculation"))
        if solution is None:
            return PlanResult(QPResult("infeasible", detail="cannot stop within horizon and bounds"))

        interval, velocities, amount = solution
        positions = np.empty((self.horizon + 1, goal.size))
        positions[0] = state.q
        # Long, saturated rollouts are sensitive to drift at a braking
        # boundary. Accumulate with extra precision where available.
        with np.errstate(over="ignore", invalid="ignore"):
            travel = np.cumsum(velocities, axis=0, dtype=np.longdouble)
            positions[1:] = state.q + self.dt * travel
        violation = _joint_plan_violation(self.limits, positions, velocities, state.v, self.dt)
        with np.errstate(over="ignore", invalid="ignore"):
            miss = abs(self.dt * (velocities.sum(axis=0) - amount))
        if violation > 1e-6 or not (miss <= 1e-8).all():
            return PlanResult(QPResult("error", violation=violation, detail="invalid rest plan"))
        plan = JointPlan(positions, velocities, state.stamp, self.dt)
        result = QPResult("solved", _immutable(velocities.ravel()), violation=violation,
                          detail=f"reachable rest from interval {interval}")
        return PlanResult(result, plan)
