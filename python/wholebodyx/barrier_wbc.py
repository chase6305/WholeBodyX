"""Velocity control with a common straight-line braking maneuver."""

from math import ceil, ulp

import numpy as np

from .constrained_wbc import ConstrainedWBC, VelocityConstraint, _Infeasible
from .obstacles import _obstacles
from .qp import QPResult
from .task_wbc import _rows
from .types import positive
from .wbc import ControlResult


def _better(candidate, best):
    if best is None:
        return True
    for a, b in zip(candidate, best):
        if abs(a - b) > 64*ulp(max(1., a, b)):
            return a < b
    return False


class BrakingBarrierWBC(ConstrainedWBC):
    """Track tasks while retaining a proportional ramp to rest.

    Obstacles must be static balls in joint space or fixed linear images
    of it. The same tangent half-space must admit the entire braking
    segment. Extra per-call velocity constraints apply at the current
    interval only, not along the hypothetical ramp.
    """

    def __init__(self, limits, *, obstacles=()):
        super().__init__(limits)
        self._obstacles = _obstacles(obstacles)
        if any(o.joints != len(limits.lower) for o in self.obstacles):
            raise ValueError("obstacle dimensions do not match joint limits")
        self.reset()

    obstacles = property(lambda self: self._obstacles)

    def reset(self):
        self._steps = None

    @property
    def last_stop_steps(self):
        """Intervals from the accepted command to zero, or None after failure."""
        return self._steps

    def step_levels(self, state, levels, dt, *, constraints=()):
        self.reset()
        dt = positive(dt, "dt")
        problem = state, dt, tuple(tuple(group) for group in levels), tuple(constraints)
        try:
            result = self._step(state, problem, dt)
        except _Infeasible as exc:
            return ControlResult(QPResult("infeasible", detail=str(exc)))
        if result.command is None:
            self.reset()
        return result

    def _velocity(self, problem, lo, hi):
        state, dt, levels, extra = problem
        limits = self.limits
        q = state.q
        if np.any(q < limits.lower - 1e-9) or np.any(q > limits.upper + 1e-9):
            raise _Infeasible("state outside joint limits")
        if self.obstacles:
            normals, clearance = zip(*(o._tangent(q) for o in self.obstacles))
            normals, clearance = np.stack(normals), np.asarray(clearance)
            if np.min(clearance) < -1e-9:
                raise _Infeasible("state inside an obstacle")
            clearance = np.maximum(0., clearance)
        rows = [r for group in levels if (r := _rows(group, len(q), intervals=True)) is not None]
        slew = None if limits.acceleration is None else limits.acceleration*dt
        counts = (1,)
        if slew is not None:
            # A slew-limited command can change max_j |v_j|/slew_j
            # by at most one. Longer feasible ramps are dominated by
            # the shortest one for the same command. Near integer counts
            # absorb roundoff from the preceding ramp.
            peak = float(np.max(np.abs(state.v)/slew))
            nearest = round(peak)
            r = nearest if abs(peak - nearest) <= 8*ulp(peak) else ceil(peak)
            counts = range(max(1, r - 1), r + 2)
        best = choice = None
        total = 0
        for m in counts:
            # v, (1 - 1/m)*v, ..., v/m, 0. Only the endpoint of
            # this straight segment needs a box and half-space test.
            length = dt*(m + 1)/2.
            low = np.maximum(lo, (limits.lower - q)/length)
            high = np.minimum(hi, (limits.upper - q)/length)
            if slew is not None:
                low = np.maximum(low, -m*slew)
                high = np.minimum(high, m*slew)
            if (low > high + 1.e-10).any():
                continue
            high = np.maximum(high, low)
            constraints = extra
            if self.obstacles:
                lower = -clearance/length
                required = np.minimum(normals*low, normals*high).sum(axis=1) < lower
                if required.any():
                    constraints += (VelocityConstraint(normals[required], lower[required], np.inf),)
            try:
                v, count, violation = super()._velocity((levels, constraints), low, high)
            except _Infeasible:
                continue
            total += count
            costs = []
            for matrix, lower, upper, weights in rows:
                rate = matrix @ v
                error = rate - np.clip(rate, lower, upper)
                costs.append(np.linalg.norm(error*(weights/weights.max())))
            costs.append(np.linalg.norm(v))
            if not np.isfinite(costs).all():
                raise ArithmeticError("invalid braking objective")
            if _better(costs, best):
                best, choice = costs, (m, v, violation)
        if choice is None:
            raise _Infeasible("no straight-line braking ramp")
        m, v, violation = choice
        stop = q + dt*(m+1)/2.*v
        violation = max(violation, np.max(limits.lower - stop), np.max(stop - limits.upper))
        if self.obstacles:
            violation = max(violation, np.max(-clearance - dt*(m+1)/2.*(normals @ v)))
        if violation > 1e-8:
            raise ArithmeticError("braking ramp exceeds residual tolerance")
        self._steps = m
        return v, total, violation
