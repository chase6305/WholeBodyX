"""Soft intervals on velocity task outputs and their least-squares lifting."""

from dataclasses import dataclass

import numpy as np

from .qp import _immutable, _real_qp_array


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
class _VelocityInterval:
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


@dataclass(frozen=True)
class IntervalTask(_VelocityInterval):
    """Soft task penalizing squared distance from a velocity interval.

    A row in range incurs no cost and remains free within the interval for
    lower priority levels. Use -inf or +inf for a one-sided task.
    """

    weight: np.ndarray | float = 1.

    def __post_init__(self):
        super().__post_init__()
        weight = _bound(self.weight, len(self.lower))
        if not np.isfinite(weight).all() or (weight < 0.).any():
            raise ValueError("interval task weights must be finite and nonnegative")
        object.__setattr__(self, "weight", weight)


def _lift_intervals(levels, velocity):
    """Give each nontrivial interval an independent bounded target y.

    Minimizing ||Jv-y|| over y in the interval gives exactly the squared
    distance loss. Locking the residual Jv-y at subsequent priorities lets
    both v and y change while the row stays in range. Equality rows need no
    auxiliary variables. Scale y to keep its column comparable to J.
    """
    n = len(velocity)
    count = sum(np.count_nonzero(low < high) for _, low, high, _ in levels)
    if not count:
        return [(j, low, weight) for j, low, _, weight in levels], None
    lower, upper, initial = np.empty((3, count))
    lifted = []
    offset = 0
    for j, low, high, weight in levels:
        matrix = np.zeros((len(j), n+count))
        matrix[:, :n] = j
        target = low.copy()
        indices = np.flatnonzero(low < high)
        if indices.size:
            end = offset+len(indices)
            block = slice(offset, end)
            size = np.max(np.abs(j[indices]), axis=1)
            matrix[indices, n+np.arange(offset, end)] = -size
            target[indices] = 0.
            lower[block], upper[block] = low[indices]/size, high[indices]/size
            initial[block] = np.clip(j[indices] @ velocity / size, lower[block], upper[block])
            offset = end
        lifted.append((matrix, target, weight))
    return lifted, (lower, upper, initial)
