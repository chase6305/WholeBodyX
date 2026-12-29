"""Short-horizon joint position forecasts from time-stamped references."""

from collections import deque
from math import isfinite
from numbers import Real

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .mpc import JointTrajectory
from .qp import _real_qp_array
from .types import positive


class _Window:
    """One trajectory segment. A reset leaves existing handles on this segment."""

    def __init__(self, capacity, length_scale, regularization):
        self.samples = deque(maxlen=capacity)
        self.length_scale = length_scale
        self.regularization = regularization
        self.fit = None

    def append(self, stamp, q):
        if self.samples:
            when, previous = self.samples[-1]
            if stamp <= when:
                raise ValueError("reference stamps must increase within a segment")
            if q.shape != previous.shape:
                raise ValueError("reference dimensions changed within a segment")
        self.samples.append((stamp, q))
        self.fit = None

    def _kernel(self, offsets):
        # Distant samples have vanishing weight, including when the
        # squared normalized interval overflows in floating point.
        with np.errstate(over="ignore", under="ignore"):
            scaled = offsets / self.length_scale
            return np.exp(-.5 * scaled * scaled)

    def __call__(self, stamp):
        last, current = self.samples[-1]
        if stamp < last:
            raise ValueError("forecast time precedes the latest reference")
        if len(self.samples) == 1:
            return current
        # Fit lazily on the first knot of a replan, sharing one factor
        # across all joints and reusing the coefficients at later knots.
        if self.fit is None:
            t, positions = zip(*self.samples)
            t = np.asarray(t)
            k = self._kernel(t[:, None] - t[None, :])
            k.flat[::len(t) + 1] += self.regularization
            try:
                with np.errstate(over="raise", invalid="raise"):
                    rhs = np.asarray(positions) - current
                    coefficients = cho_solve(cho_factor(k), rhs)
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValueError("invalid joint forecast fit") from exc
            if not np.isfinite(coefficients).all():
                raise ValueError("nonfinite joint forecast fit")
            self.fit = t, coefficients
        t, coefficients = self.fit
        with np.errstate(over="ignore", invalid="ignore"):
            return current + self._kernel(stamp - t) @ coefficients


class KernelJointPredictor:
    """Causal Gaussian kernel regression on recent joint position references.

    Observe one time-stamped position per control tick. Reuse the returned
    JointTrajectory with a preview planner or reference manager. Each call
    updates that same live trajectory until reset() starts a new segment.
    Predictions at or after the latest observation use a constant prior
    equal to that observation. Times are absolute seconds. The regularizer
    is dimensionless. This stateful object is for a single control owner.
    """

    def __init__(self, *, history_size=16, length_scale=.2, regularization=5.e-4):
        if (isinstance(history_size, bool) or not isinstance(history_size, (int, np.integer))
                or history_size < 1):
            raise ValueError("history_size must be a positive integer")
        for value, name in ((length_scale, "length_scale"), (regularization, "regularization")):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be real")
        self._capacity = int(history_size)
        self._length_scale = positive(length_scale, "length_scale")
        self._regularization = positive(regularization, "regularization")
        if 1. + self._regularization == 1.:
            raise ValueError("regularization is too small to change the kernel diagonal")
        self.reset()

    def reset(self):
        """Start a fresh segment on the next observation, forcing a new path identity."""
        self._window = _Window(self._capacity, self._length_scale, self._regularization)
        self._trajectory = JointTrajectory(self._window)

    def observe(self, stamp, position):
        """Record one observation and return the segment's live trajectory."""
        if (isinstance(stamp, bool) or not isinstance(stamp, Real)
                or not isfinite(stamp) or stamp < 0):
            raise ValueError("invalid reference stamp")
        q = _real_qp_array(position, 1, "reference position")
        if not q.size:
            raise ValueError("reference position must not be empty")
        self._window.append(float(stamp), q)
        return self._trajectory
