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


def _certified(problem, decision, dual, *, refine=False):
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
    signed = upper.copy()
    signed[:len(lower)] -= lower
    # OSQP reads the upper triangle of the original Hessian.
    cost = dsymv(1., problem.hessian.T, decision, lower=True)
    stationarity = cost + problem.gradient + problem.constraint.T @ signed
    if np.abs(stationarity).max() <= 1e-8:
        return True
    if not refine or not np.isfinite(stationarity).all():
        return False

    # Very small slacks can make the Newton system ill-conditioned.
    # Correct only the multipliers of likely active rows. The trajectory
    # stays fixed and the adjusted multipliers must pass every check again.
    active = np.flatnonzero(dual > 1e-5)
    if not len(active):
        return False
    normals = problem.constraint[active % len(values)]
    normals[active >= len(values)] *= -1
    correction, *_ = lstsq(normals.T, -stationarity, lapack_driver="gelsy")
    adjusted = dual.copy()
    adjusted[active] += correction
    return _certified(problem, decision, adjusted)


def _interior_decision(planner, problem):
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
            return _predict_correct(planner._coordinates, problem, bounds)
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


def _predict_correct(model, problem, bounds):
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
    x = np.zeros_like(gradient)
    # Leave roundoff room at active faces. Acceptance uses unshifted bounds.
    target = bounds - 1e-12
    slack = np.maximum(.01, target)
    dual = .001 / slack
    for _ in range(30):
        primal = apply(x) - target + slack
        stationarity = x + gradient + transpose(dual)
        gap = slack @ dual
        if not np.isfinite(gap) or gap <= 0:
            return None
        if gap <= 1e-9:
            decision = (model.transform @ x.reshape(-1, 2)).ravel()
            if _certified(problem, decision, dual, refine=gap <= 1e-12):
                return decision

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
