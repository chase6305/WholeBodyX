"""Shared displacement and time contracts for robust joint feedback."""

from math import ulp

import numpy as np

from .qp import _immutable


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


def _feedback_index(now, start, dt, count, name):
    if not start <= now < start + count*dt:
        raise ValueError(f"{name} plan is future-dated or expired")
    k = round((now - start)/dt)
    tol = min(dt/16., (k + 2)*max(ulp(now), ulp(start), ulp(dt)))
    if k >= count or abs(now - (start + k*dt)) > tol:
        raise ValueError(f"{name} feedback requires one sample per plan interval")
    return k
