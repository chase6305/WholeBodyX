"""Robust viability for velocity-controlled joints with timed position windows."""

import numpy as np

from ._feedback import _allowance, _feedback_index
from .constrained_wbc import ConstrainedWBC
from .mpc import _JointGrid, _time_window
from .qp import _immutable, _real_qp_array


def _signed(lower, upper):
    """Store lower bounds on q and -q. Reversing this axis swaps directions."""
    return np.stack((lower, -upper), axis=-2)


class _Viability:
    """Backward projection of each joint's feasible (position, displacement).

    At step t let x = dt*v. For sign s in (+1,-1), feasible actions satisfy
      s*x >= speed[t,s],     s*q >= max_k (C[t,k,s] - k*s*x).
    A unit slope comes from the next position window and the projected
    extrema of all later windows. Each future slope k increments by one
    on stepping back, adding disturbance and subtracting k*slew. Hence
      C[t,k,s] = C[t+k-1,1,s] + (k-1)*(disturbance - k*slew/2).
    Store only the unit slopes and the speed bounds, even for long plans.
    """

    def __init__(self, settings, disturbance):
        self.settings = settings
        limits, n, dt = settings.limits, settings.horizon, settings.dt
        self.disturbance = _allowance(disturbance, limits, "disturbance")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                self.cap = dt*limits.velocity
                if (self.cap == 0.).any():
                    raise ValueError("unrepresentable corridor speed")
                self.slew = None
                width = 1
                if limits.acceleration is not None:
                    self.slew = dt*(dt*limits.acceleration)
                    if (self.slew == 0.).any():
                        raise ValueError("unrepresentable corridor acceleration")
                    # At the speed cap a shorter slope already contains
                    # the projected constraint from any more distant knot.
                    width = min(n, 1 + int(np.max(2.*self.cap/self.slew)))
                self.k = np.arange(1., width+1.)[:, None, None]
                self.offset = np.zeros((1, 1, len(self.cap)))
                if self.slew is not None:
                    self.offset = (self.k-1.)*(.5*self.k*self.slew-self.disturbance)
        except FloatingPointError as exc:
            raise ValueError("nonfinite corridor dynamics") from exc
        scale = np.maximum(np.abs(limits.lower), np.abs(limits.upper))
        self.tol = 128*np.finfo(float).eps*np.maximum(1., scale)
        self.depth = 1
        if self.slew is not None:
            with np.errstate(over="ignore"):
                ratio = np.minimum(4., self.disturbance/self.slew)
            self.depth = max(1, int(np.ceil(ratio.max())))

    def _project(self, v, c, k, empty):
        # At displacement x the lower and upper position curves must
        # overlap. A violated pair cuts off one end of the x interval.
        # The active slope difference strictly decreases on each cut.
        for _ in range(len(k)+1):
            travel = k*v
            left = c - travel
            right = c[:, ::-1] + travel
            gap = left.max(axis=0) + right.max(axis=0)
            active = (gap > 0.) & ~empty
            if not active.any():
                return
            idx = np.nonzero(active)
            first = left[(slice(None), *idx)].argmax(axis=0)
            second = right[(slice(None), *idx)].argmax(axis=0)
            slope = first-second
            impossible = (slope <= 0) & (gap[idx] > self.tol[idx[-1]])
            np.logical_or.at(empty, idx[1:], impossible)
            # Compute the crossing directly. Adding a small correction
            # to v loses digits on long disturbance-limited windows.
            a = c[(first, *idx)]
            b = c[(second, 1-idx[0], *idx[1:])]
            cut = (a+b)/np.maximum(1, slope)
            change = (slope > 0) & (cut > v[idx])
            if not change.any():
                return
            v[idx] = np.where(change, cut, v[idx])
        raise ArithmeticError("corridor projection did not converge")

    def backward(self, windows):
        # windows has axes (time, sign, [candidate], joint). Multiple
        # candidate widths can be checked together in a minimax search.
        n = len(windows)
        k = self.k if windows.ndim == 3 else self.k[:, None]
        offset = self.offset if windows.ndim == 3 else self.offset[:, None]
        intercept = np.empty_like(windows)
        speed = np.empty_like(windows)
        empty = np.empty((n, *windows.shape[2:]), dtype=bool)
        position = intercept[-1] = windows[-1] + self.disturbance
        speed[-1] = 0.  # last command is zero, still subject to disturbance
        empty[-1] = position.sum(axis=0) > self.tol
        for t in range(n-2, -1, -1):
            intercept[t] = np.maximum(windows[t], position) + self.disturbance
            empty[t] = empty[t+1] | (intercept[t].sum(axis=0) > self.tol)
            if self.slew is None:
                speed[t] = -self.cap
                position = intercept[t] - self.cap
                continue
            h = min(n-t, len(k))
            c = intercept[t:t+h] - offset[:h]
            v = np.maximum(speed[t+1] - self.slew, -self.cap)
            if self.depth <= 3:
                # Old slopes i,j keep overlapping if min(i,j)*slew
                # covers the new disturbance. For small disturbances
                # only a few rows of pairwise cuts need to be checked.
                for i in range(min(h-1, self.depth)):
                    cuts = (c[i+1:] + c[i, ::-1])/k[:h-i-1]
                    v = np.maximum(v, cuts.max(axis=0))
                if self.depth > 1:
                    empty[t] |= (c[:self.depth].sum(axis=1).max(axis=0) > self.tol)
            else:
                self._project(v, c, k[:h], empty[t])
            empty[t] |= v.sum(axis=0) > self.tol
            # Do not propagate arbitrarily large incompatible bounds.
            speed[t] = np.where(empty[t], 0., v)
            position = (c + k[:h]*speed[t, ::-1]).max(axis=0)
        return intercept, speed, empty

    def bounds(self, table, t, q, previous):
        intercept, speed, empty = table
        h = min(len(intercept)-t, len(self.k))
        k, offset = self.k[:h], self.offset[:h]
        start = _signed(q, q)
        prior = _signed(previous, previous)*self.settings.dt
        if speed.ndim == 4:
            k, offset = k[:, None], offset[:, None]
            start, prior = start[:, None], prior[:, None]
        c = intercept[t:t+h] - offset
        v = np.maximum(((c-start)/k).max(axis=0), speed[t])
        if self.slew is not None:
            v = np.maximum(v, prior-self.slew)
        return v, empty[t] | (v.sum(axis=0) > self.tol)


class JointCorridor:
    """Future joint position boxes under bounded additive displacements.

    Row i constrains the position at stamp + (i+1)*dt, after an unknown
    per-joint position offset in [-disturbance, disturbance]. Offsets may
    change at every tick. The last command must be zero. Endpoints describe
    sampled positions; no constraint is imposed after the final tick.
    """

    def __init__(self, limits, lower, upper, dt, *, stamp=0., disturbance=0.):
        lower = _real_qp_array(lower, 2, "corridor lower")
        upper = _real_qp_array(upper, 2, "corridor upper")
        if lower.shape != upper.shape or lower.shape[1:] != limits.lower.shape:
            raise ValueError("corridor arrays must match (horizon, joints)")
        if (lower > upper).any():
            raise ValueError("inverted corridor window")
        settings = _JointGrid(limits, len(lower), dt)
        grid = _Viability(settings, disturbance)
        _time_window(stamp, settings.dt, len(lower))
        windows = np.maximum(_signed(lower, upper), _signed(limits.lower, limits.upper))
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                table = grid.backward(windows)
        except ArithmeticError as exc:
            raise ValueError("invalid corridor projection") from exc
        self._setup(grid, stamp, windows, table)

    @classmethod
    def _from_table(cls, grid, stamp, windows, table):
        corridor = cls.__new__(cls)
        corridor._setup(grid, stamp, windows, table)
        return corridor

    def _setup(self, grid, stamp, windows, table):
        self._grid = grid
        self._stamp = float(stamp)
        self._lower = _immutable(windows[:, 0])
        self._upper = _immutable(-windows[:, 1])
        self._table = table

    limits = property(lambda self: self._grid.settings.limits)
    horizon = property(lambda self: self._grid.settings.horizon)
    dt = property(lambda self: self._grid.settings.dt)
    stamp = property(lambda self: self._stamp)
    disturbance = property(lambda self: self._grid.disturbance)
    lower = property(lambda self: self._lower)
    upper = property(lambda self: self._upper)

    def _bounds(self, t, q, previous):
        v, empty = self._grid.bounds(self._table, t, q, previous)
        low = self.lower[t-1] if t else self.limits.lower
        high = self.upper[t-1] if t else self.limits.upper
        tol = self._grid.tol
        empty |= (q < low-tol) | (q > high+tol)
        lo, hi = v[0]/self.dt, -v[1]/self.dt
        # Close only roundoff inversions, preserving the exact terminal zero.
        empty |= lo > hi + 1e-8
        if t+1 == self.horizon:
            lo.fill(0.)
            hi.fill(0.)
        else:
            midpoint = .5*lo + .5*hi
            lo, hi = np.minimum(lo, midpoint), np.maximum(hi, midpoint)
        lo[empty], hi[empty] = np.inf, -np.inf
        return lo, hi

    def velocity_bounds(self, state):
        """Current robust velocity interval. A lower > upper means infeasible."""
        self.limits.check_state(state)
        t = _feedback_index(state.stamp, self.stamp, self.dt, self.horizon, "corridor")
        return self._bounds(t, state.q, state.v)


class CorridorWBC(ConstrainedWBC):
    """Track tasks inside a JointCorridor, with optional per-step hard rows.

    The backward projection reserves all future position windows. Extra
    velocity constraints are enforced at this tick only.
    """

    def __init__(self, corridor):
        if not isinstance(corridor, JointCorridor):
            raise TypeError("expected a JointCorridor")
        super().__init__(corridor.limits)
        self._corridor = corridor

    corridor = property(lambda self: self._corridor)

    def _velocity_bounds(self, state, dt):
        if dt != self.corridor.dt:
            raise ValueError("control period must equal corridor dt")
        return self.corridor.velocity_bounds(state)
