"""Minimum worst-case position error with causal joint feedback."""

import numpy as np

from ._feedback import _feedback_index
from .corridor import JointCorridor, _Viability, _signed
from .mpc import (JointPlan, PlanResult, _JointGrid, _joint_plan_violation,
                  _preview_positions, _time_window)
from .qp import QPResult, _immutable, _real_qp_array
from .types import JointLimits, VelocityCommand, _braking_speed


def _schedule(value, shape, name):
    values = np.asarray(value)
    if values.ndim == 1:
        values = values[:, None]
    if values.shape not in ((shape[0], 1), shape) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have one entry per future time or joint")
    return _immutable(np.broadcast_to(values, shape))


def _profile(value, shape):
    if value is None:
        return _immutable(np.ones(shape))
    result = _schedule(value, shape, "error_profile")
    if not (np.isfinite(result) & (result > 0.)).all():
        raise ValueError("error_profile must be positive and finite")
    return result


def _error_limit(value, shape):
    if value is None:
        return None
    result = _schedule(value, shape, "error_limit")
    if not (result >= 0.).all():
        raise ValueError("error_limit must be nonnegative or positive infinity")
    return result


class MinimaxJointMPC:
    """Minimize each joint's maximum normalized tracking error over the horizon.

    The error at future step k must stay within error_bounds * error_profile[k]
    under every sequence of bounded position disturbances. Optional absolute
    error_limit[k] caps are hard constraints (+inf omits a cap). The last
    velocity is zero. A one-dimensional search per joint tests whether a policy
    exists, including the ability to react to each previous displacement.

    The JointPlan is the undisturbed rollout. Use command(state) on the same
    dt grid or give the returned corridor to CorridorWBC for task feedback.
    """

    def __init__(self, limits, horizon=15, dt=.1, *, disturbance=0., error_profile=None,
                 error_limit=None):
        settings = _JointGrid(limits, horizon, dt)
        self._grid = _Viability(settings, disturbance)
        shape = (self.horizon, len(self.limits.lower))
        self._profile = _profile(error_profile, shape)
        self._limit = _error_limit(error_limit, shape)
        self.reset()

    limits = property(lambda self: self._grid.settings.limits)
    horizon = property(lambda self: self._grid.settings.horizon)
    dt = property(lambda self: self._grid.settings.dt)
    disturbance = property(lambda self: self._grid.disturbance)
    error_profile = property(lambda self: self._profile)
    error_limit = property(lambda self: self._limit)
    error_bounds = property(lambda self: self._radii)
    corridor = property(lambda self: self._corridor)

    def reset(self):
        self._radii = self._corridor = self._targets = None

    def solve(self, state, goal):
        self.reset()
        self.limits.check_state(state)
        _time_window(state.stamp, self.dt, self.horizon)
        goal = _real_qp_array(goal, 1, "goal")
        if goal.shape != state.q.shape:
            raise ValueError("goal and state dimensions differ")
        return self._solve(state, np.broadcast_to(goal, (self.horizon, goal.size)))

    def solve_trajectory(self, state, targets):
        self.reset()
        self.limits.check_state(state)
        preview = _preview_positions(state, targets, self.dt, self.horizon, include_current=False)
        return self._solve(state, preview[-self.horizon:])

    def _lower_bound(self, state, targets, physical):
        # Even maximum acceleration in the desired direction cannot exceed
        # the speed cap or use up the steps still needed to reach rest.
        k = np.arange(1., self.horizon+1.)[:, None, None]
        slew = self._grid.slew
        if slew is None:
            travel = np.minimum(k, self.horizon-1)*self._grid.cap
        else:
            initial = _signed(state.v, state.v)*self.dt
            step = np.minimum(initial + k*slew, (self.horizon-k)*slew)
            travel = np.cumsum(np.minimum(step, self._grid.cap), axis=0)
        d = self.disturbance
        # All disturbances opposing progress give one necessary condition.
        # Also leave d on both sides of the nominal position in the box.
        error = targets - _signed(state.q, state.q) - travel + k*d
        error = np.maximum(error, np.maximum(targets+physical[::-1]+2.*d, d))
        return (error/self.error_profile[:, None]).max(axis=(0, 1))

    def _refine(self, state, ref, profile, hard, radii, ids):
        # Skip joints which already achieve the analytic lower bound.
        lim = self.limits
        subset = JointLimits(lim.lower[ids], lim.upper[ids], lim.velocity[ids],
                             None if lim.acceleration is None else lim.acceleration[ids])
        grid = _Viability(_JointGrid(subset, self.horizon, self.dt), self.disturbance[ids])
        q, v = state.q[ids], state.v[ids]
        low = radii[ids]
        high = np.maximum(low, ((ref-hard)/profile).max(axis=(0, 1))[ids])
        ref = ref[:, :, None, ids].copy()
        profile = profile[:, :, None, ids].copy()
        hard = hard[..., None, ids].copy()
        # Search integral multiples of a fixed resolution per joint.
        # Otherwise the stopping iteration of a different joint could
        # select a different point on a narrow feasible face.
        unit = np.maximum(1e-9, 64*np.finfo(float).eps*high)
        low, high = np.floor(low/unit), np.ceil(high/unit)
        fractions = np.arange(1., 8.)[:, None]/8.
        for count in range(40):
            if np.all(high-low <= 1.):
                radii[ids] = high*unit
                return count
            points = low + np.floor(fractions*(high-low))
            boxes = np.maximum(hard, ref-profile*(points*unit))
            table = grid.backward(boxes)
            _, bad = grid.bounds(table, 0, q, v)
            low = np.where(bad, points, low).max(axis=0)
            high = np.where(bad, high, points).min(axis=0)
        raise ArithmeticError("minimax search did not converge")

    def _search(self, state, targets):
        grid = self._grid
        physical = _signed(self.limits.lower, self.limits.upper)
        if ((state.q < self.limits.lower-grid.tol) | (state.q > self.limits.upper+grid.tol)).any():
            return None
        ref = _signed(targets, targets)
        profile = self.error_profile[:, None]
        low = self._lower_bound(state, ref, physical)
        hard = np.broadcast_to(physical, ref.shape)
        if self.error_limit is not None:
            hard = np.maximum(hard, ref-self.error_limit[:, None])

        def check(windows):
            table = grid.backward(windows)
            _, bad = grid.bounds(table, 0, state.q, state.v)
            return table, ~bad

        windows = np.maximum(hard, ref-profile*low)
        table, ready = check(windows)
        iterations = 1
        if not ready.all():
            # No increase in the objective radius can relax a hard window.
            if not check(hard)[1].all():
                return None
            iterations += self._refine(state, ref, profile, hard, low, np.flatnonzero(~ready))
            windows = np.maximum(hard, ref-profile*low)
            table, ready = check(windows)
            iterations += 2
            if not ready.all():
                raise ArithmeticError("minimax corridor lost feasibility")
        corridor = JointCorridor._from_table(grid, state.stamp, windows, table)
        return corridor, low, iterations

    def _control(self, corridor, targets, fixed, t, q, prior):
        lo, hi = corridor._bounds(t, q, prior)
        if (lo > hi).any():
            raise ArithmeticError("no feasible action in the tracking corridor")
        error = targets[t]-q
        desired = error/self.dt
        if fixed is not None:
            braking = _braking_speed(abs(error), self.limits.acceleration, self.dt)
            desired = np.where(fixed, np.copysign(braking, error), desired)
        return np.clip(desired, lo, hi)

    def _solve(self, state, targets):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                solution = self._search(state, targets)
                if solution is None:
                    return PlanResult(QPResult("infeasible", detail="cannot meet windows and stop"))
                corridor, radii, count = solution
                fixed = np.all(targets == targets[0], axis=0)
                if self.limits.acceleration is None or not fixed.any():
                    fixed = None
                q = np.empty((self.horizon+1, len(state.q)))
                v = np.empty_like(targets)
                q[0] = state.q
                for t in range(self.horizon):
                    previous = v[t-1] if t else state.v
                    v[t] = self._control(corridor, targets, fixed, t, q[t], previous)
                    q[t+1] = q[t] + self.dt*v[t]
                violation = _joint_plan_violation(self.limits, q, v, state.v, self.dt)
                violation = max(violation, np.max(corridor.lower-q[1:]), np.max(q[1:]-corridor.upper))
        except ArithmeticError as exc:
            return PlanResult(QPResult("error", detail=str(exc)))
        if violation > 1e-7:
            return PlanResult(QPResult("error", violation=violation, detail="invalid minimax rollout"))
        plan = JointPlan(q, v, state.stamp, self.dt)
        self._radii = _immutable(radii)
        self._corridor = corridor
        self._targets = _immutable(targets), fixed
        result = QPResult("solved", _immutable(v.ravel()), count, float(violation),
                          "minimax position feedback")
        return PlanResult(result, plan)

    def command(self, state):
        """Select an admissible velocity at a knot of the latest successful plan."""
        if self.corridor is None:
            raise ValueError("minimax feedback requires a successful plan")
        self.limits.check_state(state)
        t = _feedback_index(state.stamp, self.corridor.stamp, self.dt, self.horizon, "minimax")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                u = self._control(self.corridor, *self._targets, t, state.q, state.v)
        except ArithmeticError as exc:
            raise ValueError("state outside the minimax corridor") from exc
        return VelocityCommand(u, state.stamp, state.stamp + self.dt)
