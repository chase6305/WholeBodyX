"""Bounded predictor-corrector trial for the condensed CoM preview QP."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lstsq, solve_triangular
from scipy.linalg.blas import dsymv


def _step(value, delta):
    """Largest step in [0, 1] preserving nonnegativity."""
    return 1.0 / max(1.0, (-delta / value).max())


class _PreviewCoordinates:
    """Change jerk variables to give the quadratic cost an identity Hessian.

    The two axes share a temporal Cholesky factor R. With jerk = R^-1 x
    on each axis, all rows use the same scalar rollout. Only ZMP and
    capture constraints mix axes, through the support normals.
    """

    def __init__(self, planner):
        n = planner.horizon
        factor = planner._unconstrained_factor[::2, ::2]
        self.transform = solve_triangular(factor, np.eye(n))
        capture = np.array([1., np.sqrt(planner.height / planner.gravity), 0.])
        # One axis of each jerk, velocity and acceleration row, followed
        # by one planar point for each ZMP control and terminal capture.
        self.pairs = 5 * n
        self.mapping = np.vstack((
            np.eye(n), planner.v_control, planner.state_control[:, 2],
            planner.z_control, capture @ planner.state_control[-1],
        )) @ self.transform
        self.normals = planner.normals
        nx, ny = self.normals.T
        self.products = np.column_stack((nx * nx, ny * ny, nx * ny))

    def apply(self, x):
        points = self.mapping @ x.reshape(-1, 2)
        projected = points[self.pairs:] @ self.normals.T
        return np.concatenate((points[:self.pairs].ravel(), projected.ravel()))

    def transpose(self, y):
        split = 2 * self.pairs
        projected = y[split:].reshape(-1, len(self.normals)) @ self.normals
        points = np.vstack((y[:split].reshape(-1, 2), projected))
        return (self.mapping.T @ points).ravel()

    def normal_matrix(self, weights):
        """Form I + B.T diag(weights) B without expanding the planar map B."""
        count = self.pairs
        faces = weights[2 * count:].reshape(-1, len(self.normals))
        # Sum the weighted outer products of all normals at each point.
        blocks = faces @ self.products
        diagonal = np.vstack((weights[:2 * count].reshape(-1, 2), blocks[:, :2]))
        mapping = self.mapping
        normal = np.eye(2 * mapping.shape[1], order="F")
        for axis in range(2):
            normal[axis::2, axis::2] += mapping.T @ (mapping * diagonal[:, axis, None])
        support = mapping[count:]
        normal[::2, 1::2] = support.T @ (support * blocks[:, 2, None])
        normal[1::2, ::2] = normal[::2, 1::2].T
        return normal


def _certified(problem, decision, dual):
    """Evaluate the original QP, independent of the transformed rollout."""
    if not np.isfinite(dual).all() or (dual < 0).any():
        return False
    values = problem.constraint @ decision
    if (not np.isfinite(values).all() or (values < problem.lower).any()
            or (values > problem.upper).any()):
        return False
    upper, lower = dual[:len(values)], dual[len(values):]
    gap = (problem.upper - values) @ upper
    gap += (values[:len(lower)] - problem.lower[:len(lower)]) @ lower
    if not 0 <= gap <= 1e-9:
        return False
    return np.abs(_stationarity(problem, decision, dual)).max() <= 1e-8


def _stationarity(problem, decision, dual):
    rows = len(problem.upper)
    signed = dual[:rows].copy()
    signed[:len(dual) - rows] -= dual[rows:]
    # OSQP reads the upper triangle of the original Hessian.
    cost = dsymv(1., problem.hessian.T, decision, lower=True)
    return cost + problem.gradient + problem.constraint.T @ signed


def _refine(problem, transform, x, dual, stationarity):
    """Reduce the stationarity error without moving along active normals."""
    active = np.flatnonzero(dual > 1e-6)
    if not len(active) or not np.isfinite(stationarity).all():
        return None
    rows = len(problem.upper)
    normals = problem.constraint[active % rows]
    normals[active >= rows] *= -1
    for axis in range(2):
        normals[:, axis::2] = normals[:, axis::2] @ transform

    # In identity-cost coordinates the residual of this least-squares
    # projection is tangent to the selected faces. Use it to correct x.
    change, *_ = lstsq(normals.T, -stationarity, lapack_driver="gelsy")
    adjusted = dual.copy()
    adjusted[active] += change
    corrected = x - (stationarity + normals.T @ change)
    decision = (transform @ corrected.reshape(-1, 2)).ravel()
    if _certified(problem, decision, adjusted):
        return decision

    # On long horizons tiny residuals in transformed coordinates can be
    # amplified in jerk units. Keep the original primal point and fit its
    # multipliers directly against the untransformed stationarity residual.
    decision = (transform @ x.reshape(-1, 2)).ravel()
    residual = _stationarity(problem, decision, dual)
    if not np.isfinite(residual).all():
        return None
    normals = problem.constraint[active % rows]
    normals[active >= rows] *= -1
    change, *_ = lstsq(normals.T, -residual, lapack_driver="gelsy")
    adjusted[active] = dual[active] + change
    return decision if _certified(problem, decision, adjusted) else None


def _initial_jerks(initial, dt, horizon):
    """Minimum-norm jerk sequence that brings velocity and acceleration to zero."""
    # Sum(j) and the first moment of j determine terminal acceleration and
    # velocity. The minimum-norm solution is affine in the step index.
    count = max(2, round(min(horizon, .8 / dt)))
    duration = count * dt
    index = np.arange(count) - .5 * (count - 1)
    slope = 12 * (initial[1] + .5 * duration * initial[2]) / (dt * duration * (count**2 - 1))
    jerks = np.zeros((horizon, 2))
    jerks[:count] = index[:, None] * slope - initial[2] / duration
    return jerks


def _starts(planner, initial, stamp):
    """Prefer an on-time shift. Always have a history-independent seed."""
    previous = planner.last_plan
    if (previous is not None
            and len(previous.jerks) == planner.horizon
            and abs(float(stamp) - previous.stamp - planner.dt) <= 1e-6 * planner.dt
            and np.abs(previous.states[1] - initial).max() <= 1e-6):
        shifted = np.zeros_like(previous.jerks)
        shifted[:-1] = previous.jerks[1:]
        yield planner._unconstrained_factor @ shifted.ravel(), .001

    # Without a matching plan, a zero-jerk rollout can drift far outside
    # support. Start from a stopping sequence and retry with smaller initial
    # multipliers if the Newton system becomes ill-conditioned.
    jerks = _initial_jerks(initial, planner.dt, planner.horizon)
    start = planner._unconstrained_factor @ jerks.ravel()
    yield start.copy(), .001
    yield start, .0001


def _interior_decision(planner, problem, initial, stamp):
    """Try only the certified preview model. None requests normal QP fallback."""
    # Jerk, three velocity controls and acceleration have two-sided bounds.
    paired = 10 * planner.horizon
    # Measured velocity, its first midpoint control and the initial ZMP
    # do not depend on any jerk. Let OSQP report infeasibility directly.
    fixed = slice(2 * planner.horizon, 2 * planner.horizon + 4)
    if ((problem.lower[fixed] > 0).any() or (problem.upper[fixed] < 0).any()
            or (problem.upper[paired:paired + len(planner.normals)] < 0).any()):
        return None
    if not np.isneginf(problem.lower[paired:]).all():
        return None
    bounds = np.concatenate((problem.upper, -problem.lower[:paired]))
    if not np.isfinite(bounds).all():
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            if planner._coordinates is None:
                planner._coordinates = _PreviewCoordinates(planner)
            for start, barrier in _starts(planner, initial, stamp):
                try:
                    decision = _predict_correct(planner._coordinates, problem, bounds,
                                                start, barrier)
                except (FloatingPointError, np.linalg.LinAlgError):
                    continue
                if decision is not None:
                    return decision
            return None
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


def _predict_correct(model, problem, bounds, start, barrier):
    rows = len(problem.upper)
    paired = 2 * model.pairs

    # G stacks the transformed constraint matrix and the negated box rows.
    def apply(x):
        values = model.apply(x)
        return np.concatenate((values, -values[:paired]))

    def transpose(y):
        weights = y[:rows].copy()
        weights[:paired] -= y[rows:]
        return model.transpose(weights)

    gradient = (model.transform.T @ problem.gradient.reshape(-1, 2)).ravel()
    x = start
    # Leave roundoff room at active faces. Acceptance uses unshifted bounds.
    target = bounds - 1e-12
    # A tiny time offset at the next sample changes v + dt*a/2 even
    # with perfect tracking. Keep extra room on both velocity faces.
    velocity = slice(len(x), 4 * len(x))
    target[velocity] -= 1e-10
    target[rows + velocity.start:rows + velocity.stop] -= 1e-10
    # These already checked constant rows have zero response. A measured
    # state on its bound need not be strictly interior for the Newton solve.
    n = model.pairs // 5
    target[2*n:2*n+4] = 1.
    target[rows+2*n:rows+2*n+4] = 1.
    target[paired:paired + len(model.normals)] = 1.
    slack = np.maximum(.01, target - apply(x))
    dual = barrier / slack
    for _ in range(40):
        primal = apply(x) - target + slack
        stationarity = x + gradient + transpose(dual)
        gap = slack @ dual
        if not np.isfinite(gap) or gap <= 0:
            return None
        if gap <= 1e-9:
            decision = (model.transform @ x.reshape(-1, 2)).ravel()
            if _certified(problem, decision, dual):
                return decision
            refined = _refine(problem, model.transform, x, dual, stationarity)
            if refined is not None:
                return refined

        # Eliminate the slack and multiplier steps. Both Newton directions
        # share the same factor of I + G.T diag(dual/slack) G.
        ratio = dual / slack
        weights = ratio[:rows].copy()
        weights[:paired] += ratio[rows:]
        normal = model.normal_matrix(weights)
        if not np.isfinite(normal).all():
            return None
        factor = cho_factor(normal, overwrite_a=True, check_finite=False)
        if not np.isfinite(factor[0]).all():
            return None

        def direction(product):
            rhs = transpose((product - dual * primal) / slack) - stationarity
            if not np.isfinite(rhs).all():
                raise FloatingPointError
            dx = cho_solve(factor, rhs, check_finite=False)
            ds = -primal - apply(dx)
            dy = -(product + dual * ds) / slack
            return dx, ds, dy

        # Mehrotra predictor-corrector with separate primal and dual steps.
        product = slack * dual
        _, ds, dy = direction(product)
        affine_gap = (slack + _step(slack, ds) * ds) @ (dual + _step(dual, dy) * dy)
        centering = (affine_gap / gap) ** 3
        dx, ds, dy = direction(product + ds * dy - centering * gap / len(slack))
        alpha = .995 * _step(slack, ds)
        x += alpha * dx
        slack += alpha * ds
        dual += .995 * _step(dual, dy) * dy
        if not (slack > 0).all() or not (dual > 0).all():
            return None
    return None
