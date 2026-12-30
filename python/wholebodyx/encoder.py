"""Causal fusion of joint encoders and correlated rate measurements."""

from dataclasses import replace
from math import exp, expm1, isfinite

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
    """

    def __init__(self, *, position_sigma, velocity_sigma, correlation_time):
        position = _scale(position_sigma, "position_sigma")
        velocity = _scale(velocity_sigma, "velocity_sigma")
        self._tau = _scale(correlation_time, "correlation_time")
        self._r = position*position
        self._s = velocity*velocity
        if not (0. < self._r and 0. < self._s and isfinite(self._r) and isfinite(self._s)):
            raise ValueError("unrepresentable encoder noise variance")
        self.reset()

    def reset(self):
        """Forget both the prior sample and the inferred velocity error."""
        self._last = None
        self._bias = None
        self._cov = self._r, 0., self._s

    def update(self, measured: DynamicsState) -> DynamicsState:
        """Accept one strictly increasing sample, returning a new state estimate."""
        if not isinstance(measured, DynamicsState) or measured.v.size <= 6:
            raise ValueError("expected a DynamicsState with actuated joints")
        last = self._last
        if last is None:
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
        noise = -expm1(-2.*dt/self._tau)*self._s
        a = h*(1.+rho)
        p, c, b = self._cov
        pp = p+a*(a*b-2.*c)+h*h*noise
        pc = rho*(c-a*b)-h*noise
        total = pp+self._r
        if not (isfinite(total) and total > 0. and isfinite(pc)):
            raise ArithmeticError("unrepresentable encoder covariance")
        kq, kb = pp/total, pc/total
        # Joseph form for the rate variance avoids subtracting pc²/total
        # from a nearly equal predicted variance when position noise is very small.
        factor = rho+kb*a
        variance = (kb*kb*(p+self._r) + factor*(factor*b-2.*kb*c)
                    + (1.+h*kb)**2*noise)
        if not (isfinite(variance) and variance >= 0. and 0. <= kq <= 1.):
            raise ArithmeticError("unreliable encoder covariance")
        cov = self._r*kq, self._r*kb, variance
        q, v = measured.q.copy(), measured.v.copy()
        prior = rho*self._bias
        predicted = last.q[7:]+h*(last.v[6:]+v[6:]-prior)
        innovation = q[7:]-predicted
        bias = prior+kb*innovation
        q[7:] = predicted+kq*innovation
        v[6:] -= bias
        result = replace(measured, q=q, v=v)
        self._last, self._bias, self._cov = result, bias, cov
        return result
