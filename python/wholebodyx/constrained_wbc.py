"""Priority velocity control with coupled equalities and inequalities."""

from dataclasses import dataclass

import numpy as np

from .qp import QPResult, _immutable, _real_qp_array
from .task_wbc import HierarchicalWBC, _fit, _priority_velocity
from .types import positive
from .wbc import ControlResult


def _bound(value, rows):
    if np.iscomplexobj(value):
        raise ValueError("velocity bounds must be real")
    value = np.asarray(value, dtype=float)
    if value.ndim == 0:
        value = np.full(rows, value.item())
    if value.shape != (rows,) or np.isnan(value).any():
        raise ValueError("expected one velocity bound per row without NaNs")
    return _immutable(value)


@dataclass(frozen=True)
class VelocityConstraint:
    """Hard rows lower <= jacobian @ v <= upper on joint velocity v.

    Scalar bounds apply to all rows. Use equal bounds for a prescribed rate,
    -inf for an open lower side and +inf for an open upper side.
    """

    jacobian: np.ndarray
    lower: np.ndarray | float
    upper: np.ndarray | float

    def __post_init__(self):
        matrix = _real_qp_array(self.jacobian, 2, "constraint Jacobian")
        if not matrix.size:
            raise ValueError("velocity constraints need nonempty rows and columns")
        lower, upper = _bound(self.lower, len(matrix)), _bound(self.upper, len(matrix))
        if np.any(lower > upper) or np.isposinf(lower).any() or np.isneginf(upper).any():
            raise ValueError("each velocity interval must contain a finite value")
        object.__setattr__(self, "jacobian", _immutable(matrix))
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


class _Infeasible(Exception):
    pass


def _stack(constraints, lo, hi):
    for item in constraints:
        if not isinstance(item, VelocityConstraint):
            raise TypeError("expected VelocityConstraint instances")
        if item.jacobian.shape[1] != len(lo):
            raise ValueError("constraint and state dimensions differ")
    c = np.vstack([np.eye(len(lo))] + [item.jacobian for item in constraints])
    low = np.concatenate([lo] + [item.lower for item in constraints])
    high = np.concatenate([hi] + [item.upper for item in constraints])
    # Check zero rows before scaling. An impossible constant constraint can
    # be many orders of magnitude smaller than the final velocity tolerance.
    size = np.max(abs(c), axis=1)
    if np.any((size == 0.) & ((low > 0.) | (high < 0.))):
        raise _Infeasible("inconsistent constant constraint")
    size[size == 0.] = 1.
    # Power-of-two scaling preserves the significands of nearby rows and
    # bounds. Normalizing each maximum to exactly one can erase their gap.
    divisor = np.ldexp(np.ones_like(size), np.frexp(size)[1] - 1)
    return c / divisor[:, None], low / divisor, high / divisor


def _find_feasible(velocity, matrix, bounds):
    """Minimize the largest violation before considering any soft task."""
    room = bounds - matrix @ velocity
    radius = np.max(-room, initial=0.)
    # A tiny residual can represent a significant distance along a narrow
    # feasible region. Skip this pass only for an already feasible start.
    if radius == 0.:
        return 0
    # Add one common nonnegative relaxation t. Start at the required radius.
    # (t + 1)^2 increases strictly on t >= 0, including near feasibility.
    objective = np.zeros((1, len(velocity) + 1))
    objective[0, -1] = 1.
    faces = np.vstack((np.column_stack((matrix, -np.ones(len(matrix)))), -objective))
    shift, count, _ = _fit(
        objective, np.array([-radius - 1.]), faces, np.r_[room + radius, radius]
    )
    velocity += shift[:-1]
    if np.max(matrix @ velocity - bounds, initial=0.) > 1e-9:
        raise _Infeasible("incompatible velocity constraints")
    return count


class ConstrainedWBC(HierarchicalWBC):
    """Optimize soft tasks under joint limits and hard linear velocity rows.

    Supply a fixed sequence of VelocityConstraint objects or a callback
    constraints(state, dt) returning a sequence. Per-call constraints are
    added to the configured ones. step treats all soft tasks as peers.
    step_levels preserves higher-priority outputs. Both use minimum joint
    speed norm as the final tie break.
    """

    def __init__(self, limits, *, constraints=()):
        super().__init__(limits)
        self._constraints = constraints if callable(constraints) else tuple(constraints)

    def step(self, state, tasks, dt, *, constraints=()):
        return self.step_levels(state, (tasks,), dt, constraints=constraints)

    def step_levels(self, state, levels, dt, *, constraints=()):
        dt = positive(dt, "dt")
        self.limits.check_state(state)
        fixed = self._constraints
        if callable(fixed):
            fixed = tuple(fixed(state, dt))
        rows = fixed + tuple(constraints)
        try:
            return self._step(state, (levels, rows), dt)
        except _Infeasible as exc:
            return ControlResult(QPResult("infeasible", detail=str(exc)))

    def _velocity(self, problem, lo, hi):
        levels, constraints = problem
        if not constraints:
            return super()._velocity(levels, lo, hi)
        c, low, high = _stack(constraints, lo, hi)
        velocity = np.clip(np.zeros_like(lo), lo, hi)
        # Retain equalities as opposing sides. Earlier elimination can lose
        # significant digits at intersections with nearly parallel bounds.
        above, below = np.isfinite(high), np.isfinite(low)
        faces = np.vstack((c[above], -c[below]))
        bounds = np.concatenate((high[above], -low[below]))
        iterations = _find_feasible(velocity, faces, bounds)
        command, count, violation = _priority_velocity(
            levels, lo, hi, velocity, np.eye(len(lo)), faces=faces, bounds=bounds
        )
        iterations += count

        # Restoring exact joint bounds can break a coupled row. Recertify
        # the actual command in normalized and original units.
        rates = c @ command
        violation = max(violation, np.max(low - rates), np.max(rates - high))
        if violation > 1e-8:
            raise ArithmeticError("normalized velocity residual exceeded tolerance")
        for item in constraints:
            actual = item.jacobian @ command
            violation = max(violation, np.max(item.lower - actual), np.max(actual - item.upper))
        return command, iterations, violation
