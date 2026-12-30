"""Causal fusion of joint encoders and correlated rate measurements."""

from copy import copy
from dataclasses import replace
from math import exp, expm1, isfinite, sqrt

import numpy as np

from .dynamics_types import DynamicsState
from .types import positive


def _scale(value, name):
    raw = np.asarray(value)
    if raw.ndim or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar")
    return positive(value, name)


class JointEncoderFilter:
    """Estimate scalar joint positions and additive joint velocity errors.

    Supply independent position noise (rad RMS), stationary rate noise
    (rad/s RMS) and its exponential correlation time (s). All joints use
    the same two-state covariance. The base pose and twist pass through.
    Joint angles must be unwrapped and velocities sampled at the position
    timestamps. Reset after gaps or model changes. The estimate does not
    provide a deterministic error bound or detect slipping contacts.

    Optional innovation_limit clips each position residual in units of
    its predicted standard deviation. Both updates use that same limited
    residual. Covariance follows the nominal model even when clipping.
    This can reduce the influence of isolated spikes, but can also slow
    recovery from model errors. The first sample is passed through.
    """

    def __init__(self, *, position_sigma, velocity_sigma, correlation_time, innovation_limit=None):
        position = _scale(position_sigma, "position_sigma")
        velocity = _scale(velocity_sigma, "velocity_sigma")
        self._tau = _scale(correlation_time, "correlation_time")
        self._limit = None if innovation_limit is None else _scale(innovation_limit, "innovation_limit")
        self._r = position*position
        self._s = velocity*velocity
        if not (0. < self._r and 0. < self._s and isfinite(self._r) and isfinite(self._s)):
            raise ValueError("unrepresentable encoder noise variance")
        self.reset()

    @property
    def clipped_innovations(self):
        """Number of scalar joint residuals limited since reset."""
        return self._clipped

    def reset(self):
        """Forget both the prior sample and the inferred velocity error."""
        self._clipped = 0
        self._last = None
        self._bias = None
        self._cov = self._r, 0., self._s

    def update(self, measured: DynamicsState, *, position_available: bool = True) -> DynamicsState:
        """Commit a sample at a strictly increasing time.

        For slower encoders or lost positions, set position_available=False
        to ignore the finite joint angle placeholders and propagate using
        rates alone. The first sample must include positions. For late
        packets that will still arrive, use predict_joints instead.
        """
        if not isinstance(position_available, (bool, np.bool_)):
            raise ValueError("position_available must be a boolean")
        if not isinstance(measured, DynamicsState) or measured.v.size <= 6:
            raise ValueError("expected a DynamicsState with actuated joints")
        last = self._last
        if last is None:
            if not position_available:
                raise ValueError("the first sample must include joint positions")
            self._bias = np.zeros_like(measured.v[6:])
            self._last = measured
            return measured
        dt = measured.stamp-last.stamp
        if dt <= 0. or measured.v.shape != last.v.shape:
            raise ValueError("expected increasing timestamps and unchanged joint count")

        # Trapezoidal integration of measured rate minus bias. An innovation
        # w in the new bias also contributes -dt*w/2 to the new position.
        # F = [[1, -h*(1+rho)], [0, rho]], G = [-h, 1]^T.
        h = .5*dt
        rho = exp(-dt/self._tau)
        cov, total, gains = self._covariance(dt, rho, position_available)
        q, v = measured.q.copy(), measured.v.copy()
        prior = rho*self._bias
        predicted = last.q[7:]+h*(last.v[6:]+v[6:]-prior)
        if position_available:
            kq, kb = gains
            innovation = q[7:]-predicted
            clipped = 0
            if self._limit is not None:
                if not np.isfinite(innovation).all():
                    raise ArithmeticError("nonfinite encoder innovation")
                bound = self._limit*sqrt(total)
                clipped = int(np.count_nonzero(np.abs(innovation) > bound))
                np.clip(innovation, -bound, bound, out=innovation)
            bias = prior+kb*innovation
            q[7:] = predicted+kq*innovation
        else:
            q[7:] = predicted
            bias = prior
            clipped = 0
        v[6:] -= bias
        result = replace(measured, q=q, v=v)
        self._last, self._bias, self._cov = result, bias, cov
        self._clipped += clipped
        return result

    def _covariance(self, dt, rho, position_available):
        h = .5*dt
        noise = -expm1(-2.*dt/self._tau)*self._s
        a = h*(1.+rho)
        p, c, b = self._cov
        pp = p+a*(a*b-2.*c)+h*h*noise
        pc = rho*(c-a*b)-h*noise
        total = pp+self._r
        if not (isfinite(total) and total > 0. and isfinite(pc)):
            raise ArithmeticError("unrepresentable encoder covariance")
        if not position_available:
            variance = rho*rho*b+noise
            if not (pp >= 0. and isfinite(variance)):
                raise ArithmeticError("unreliable encoder covariance")
            return (pp, pc, variance), total, None

        kq, kb = pp/total, pc/total
        # Joseph form for the rate variance avoids subtracting pc²/total
        # from a nearly equal predicted variance when position noise is very small.
        factor = rho+kb*a
        variance = (kb*kb*(p+self._r) + factor*(factor*b-2.*kb*c)
                    + (1.+h*kb)**2*noise)
        if not (isfinite(variance) and variance >= 0. and 0. <= kq <= 1.):
            raise ArithmeticError("unreliable encoder covariance")
        cov = self._r*kq, self._r*kb, variance
        return cov, total, (kq, kb)

    def predict_joints(self, stamps, velocities):
        """Propagate the last estimate using newer joint rate measurements.

        Use when joint position samples arrive late. Supply all unfiltered
        rate samples after the last committed update, in time order, up
        to and including the query time. Return joint angles and corrected
        rates at that time. This does not commit a sample, so the next
        update can still process a delayed synchronized measurement.
        """
        last = self._last
        if last is None:
            raise RuntimeError("an initial synchronized encoder update is required before prediction")
        times, rates = np.asarray(stamps), np.asarray(velocities)
        if (times.ndim != 1 or not times.size or times.dtype.kind not in "iuf"
                or rates.dtype.kind not in "iuf" or rates.shape != (times.size, last.v.size-6)):
            raise ValueError("expected nonempty stamps and a (samples, joints) rate array")
        times, rates = times.astype(float, copy=False), rates.astype(float, copy=False)
        if not np.isfinite(times).all() or not np.isfinite(rates).all():
            raise ValueError("prediction requires finite measurements")
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            dt = np.diff(times, prepend=last.stamp)
            if not (dt > 0.).all():
                raise ValueError("prediction timestamps must follow the last update and increase")
            # No new position observations. The conditional mean of the
            # correlated rate error decays from the last posterior.
            decay = np.exp(-(times-last.stamp)/self._tau)
            corrected = rates-decay[:, None]*self._bias
            mid = corrected.copy()
            mid[0] += last.v[6:]
            mid[1:] += corrected[:-1]
            position = last.q[7:]+(.5*dt) @ mid
        if not np.isfinite(position).all():
            raise ArithmeticError("unrepresentable joint prediction")
        return position, corrected[-1].copy()


class BufferedJointEncoderFilter:
    """Fuse out-of-order joint angles with strictly ordered rate samples.

    Supply one current DynamicsState per tick. The first tick must have a
    position. Pass position_available=False when only base and velocities
    are current. delayed_positions contains (original_stamp, joint_angles)
    pairs for previously missing measurements, in arbitrary arrival order.
    Timestamps must exactly match one of the last max_delay_steps ticks.
    A duplicate, unknown or expired packet rejects the entire update.

    Only the current estimate is returned. Earlier commands and base
    estimates are never revised. Storage and worst-case work per tick
    scale with max_delay_steps times the joint count. Reset after a gap
    in the rate stream. This class does not provide a hard error bound.
    """

    def __init__(self, *, max_delay_steps, position_sigma, velocity_sigma, correlation_time,
                 innovation_limit=None):
        if type(max_delay_steps) is not int or max_delay_steps < 1:
            raise ValueError("max_delay_steps must be a positive integer")
        self._capacity = max_delay_steps
        self._current = JointEncoderFilter(position_sigma=position_sigma, velocity_sigma=velocity_sigma,
                                           correlation_time=correlation_time, innovation_limit=innovation_limit)
        self.reset()

    @property
    def clipped_innovations(self):
        """Clips in the current chronological reconstruction, excluding superseded passes."""
        return self._current.clipped_innovations

    def reset(self):
        self._history = []
        self._current.reset()

    def update(self, measured, *, position_available=True, delayed_positions=()):
        """Commit all measurements atomically, replaying from the earliest correction."""
        history = self._history.copy()
        first = len(history)
        for stamp, angles in delayed_positions:
            raw = np.asarray(stamp)
            if raw.ndim or raw.dtype.kind not in "iuf" or not isfinite(float(stamp)):
                raise ValueError("expected a finite delayed position timestamp")
            index = next((i for i, (state, _, _) in enumerate(history) if state.stamp == stamp), None)
            if index is None:
                raise ValueError("unknown or expired delayed position timestamp")
            state, present, prior = history[index]
            if present:
                raise ValueError("duplicate joint position measurement")
            values = np.asarray(angles)
            if (values.shape != state.q[7:].shape or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all()):
                raise ValueError("expected one finite angle per joint")
            q = state.q.copy()
            q[7:] = values
            history[index] = replace(state, q=q), True, prior
            first = min(first, index)

        history.append((measured, position_available, self._current))
        model = history[first][2]
        for i in range(first, len(history)):
            state, available, _ = history[i]
            history[i] = state, available, model
            # Updates replace the immutable state, bias and covariance
            # instead of mutating their contents. A shallow copy therefore
            # preserves the prior even if a later sample is rejected.
            model = copy(model)
            result = model.update(state, position_available=available)
        self._history = history[-self._capacity:]
        self._current = model
        return result
