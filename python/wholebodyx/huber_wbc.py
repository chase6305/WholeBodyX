"""Robust velocity tracking with a quadratic core and linear loss tails."""

import numpy as np

from .task_wbc import _TaskController, _rows
from .types import positive


def _seed(a, b, cap, lo, hi, reg):
    """A few reweighted fits can avoid many region changes on larger arms."""
    velocity = np.clip(np.zeros_like(lo), lo, hi)
    if len(lo) >= 5:
        for _ in range(3):
            weight = cap / np.maximum(cap, np.abs(a @ velocity - b))
            weighted = a.T * weight
            hessian = weighted @ a
            hessian.flat[::len(lo)+1] += reg
            try:
                candidate = np.linalg.solve(hessian, weighted @ b)
            except np.linalg.LinAlgError:
                break
            velocity = np.clip(candidate, lo, hi)
    return velocity


def _direction(a, error, side, cap, free, velocity, reg):
    """Newton direction on the current box face and Huber regions.

    The Hessian is reg*I plus a Gram matrix of just the quadratic rows.
    Solve in singular directions to retain the regularized null space even
    when the rows have very different scales or are linearly dependent.
    """
    linear = side != 0.
    gradient = reg * velocity[free] + a[linear][:, free].T @ (side[linear] * cap[linear])
    if linear.all():
        return -gradient / reg, None
    matrix = a[~linear][:, free]
    u, s, vt = np.linalg.svd(matrix, full_matrices=len(matrix) < matrix.shape[1])
    u = u[:, :len(s)]
    projected = vt @ gradient
    projected[:len(s)] += s * (u.T @ error[~linear])
    curvature = np.full(len(vt), reg)
    curvature[:len(s)] += s*s
    return -vt.T @ (projected / curvature), (u, s / curvature[:len(s)], vt[:len(s)])


def _dual_gap(gradient, x, lo, hi, reg, error, clipped, dual):
    """Primal cost minus a lower bound for any dual in [-cap, cap].

    Huber(e) = max_y y*e - y²/2 on that interval. At fixed y the remaining
    minimization over velocities is a box projection. Compute both gaps as
    differences from their optimizers to avoid subtracting two large costs.
    """
    move = np.clip(gradient / reg, x - hi, x - lo)
    difference = clipped - dual
    return ((gradient - .5*reg*move) @ move
            + difference @ (.5*difference + (error - clipped)))


def _certificate(a, error, cap, x, lo, hi, reg, active, side, factors):
    """Check optimality and return the gradient for releasing box bounds."""
    clipped = np.clip(error, -cap, cap)
    dual = clipped.copy()
    gradient = a.T @ dual + reg*x
    if factors is not None:
        # Reuse the face SVD to recover small residuals lost to cancellation.
        u, gains, vt = factors
        dual[side == 0.] -= u @ (gains * (vt @ gradient[~active]))
        np.clip(dual, -cap, cap, out=dual)
        gradient = a.T @ dual + reg*x
    gap = _dual_gap(gradient, x, lo, hi, reg, error, clipped, dual)
    if 0. <= gap <= 1e-12:
        return True, gradient

    # Several breakpoints may coincide. Fit the multipliers of strictly
    # quadratic rows on free and weakly active joints and check the same
    # gap again. A proposed correction never changes the velocity.
    signed = np.where(x == lo, gradient, -gradient)
    scale = np.maximum(1., np.abs(a).T @ np.abs(clipped))
    joints = ~active | ((lo != hi) & (signed <= 1e-7 * scale))
    inside = np.abs(error) < cap * (1. - 1e-6)
    if joints.any() and inside.any():
        update = np.linalg.lstsq(a[inside][:, joints].T, -gradient[joints], rcond=None)[0]
        dual[inside] += update
        np.clip(dual, -cap, cap, out=dual)
        gap = _dual_gap(a.T @ dual + reg*x, x, lo, hi, reg, error, clipped, dual)
    return 0. <= gap <= 1e-12, gradient


def _solve(a, b, cap, lo, hi, reg):
    x = _seed(a, b, cap, lo, hi, reg)
    error = a @ x - b
    side = np.sign(error) * (np.abs(error) > cap)
    gradient = a.T @ np.clip(error, -cap, cap) + reg*x
    fixed = lo == hi
    active = fixed | ((x <= lo) & (gradient >= 0.)) | ((x >= hi) & (gradient <= 0.))
    eps = 8. * np.finfo(float).eps * len(x)
    for iteration in range(1, 10 * (len(x) + len(b)) + 1):
        factors = None
        crossed = False
        free = ~active
        if free.any():
            error = a @ x - b
            direction = np.zeros_like(x)
            direction[free], factors = _direction(a, error, side, cap, free, x, reg)
            # Stop at the first joint bound or loss breakpoint. Crossing
            # several regions in one Newton step can oscillate indefinitely.
            bound = np.where(direction < 0., lo, hi)
            box = np.full_like(x, np.inf)
            np.divide(bound - x, direction, out=box, where=direction != 0.)
            rate = a @ direction
            quadratic = side == 0.
            boundary = np.where(quadratic, np.sign(rate), side) * cap
            end = error + rate
            excess = np.where(quadratic, np.abs(end) - cap, cap - side*end)
            switch = excess > eps * (1. + np.abs(b) + np.abs(error))
            loss = np.full_like(error, np.inf)
            np.divide(boundary - error, rate, out=loss, where=switch & (rate != 0.))
            joint, row = np.argmin(box), np.argmin(loss)
            step = max(0., min(1., box[joint], loss[row]))
            x = np.clip(x + step*direction, lo, hi)
            if step < 1.:
                if box[joint] <= loss[row]:
                    x[joint] = bound[joint]
                    active[joint] = True
                else:
                    side[row] = np.sign(rate[row]) if quadratic[row] else 0.
                if step * np.max(np.abs(direction)) > 1e-9:
                    continue
                # A zero-length pivot may already be optimal at a tie.
                crossed = True
                factors = None
        error = a @ x - b
        optimal, gradient = _certificate(a, error, cap, x, lo, hi, reg, active, side, factors)
        if optimal:
            return x, iteration
        if not crossed:
            signed = np.where(x == lo, gradient, -gradient)
            multiplier = np.where(active & ~fixed, signed, np.inf)
            worst = np.argmin(multiplier)
            if multiplier[worst] < 0.:
                active[worst] = False
    raise ArithmeticError("Huber working-set iteration limit")


class HuberWBC(_TaskController):
    """Minimize sum(weight * Huber_delta(Jv - target)) + reg * ||v||²/2.

    Delta sets the transition from quadratic to linear loss in the original
    row units. Task weights multiply the loss without moving this threshold.
    Joint velocity, position and braking limits remain hard constraints.
    """

    def __init__(self, limits, delta=.25, regularization=1e-6):
        super().__init__(limits)
        self.delta = positive(delta, "Huber delta")
        self.regularization = positive(regularization, "regularization")

    def step(self, state, tasks, dt):
        return self._step(state, tasks, dt)

    def _velocity(self, tasks, lo, hi):
        rows = _rows(tasks, len(lo))
        if rows is None or (lo == hi).all():
            return np.clip(np.zeros_like(lo), lo, hi), 0, 0.
        jacobian, target, scale = rows
        # w * Huber_delta(r) = Huber_(sqrt(w)*delta)(sqrt(w)*r).
        a, b, cap = jacobian * scale[:, None], target * scale, self.delta * scale
        velocity, count = _solve(a, b, cap, lo, hi, self.regularization)
        return velocity, count, 0.
