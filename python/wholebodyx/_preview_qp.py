"""Bounded predictor-corrector trial for the condensed CoM preview QP."""

import numpy as np
from scipy.linalg import (
    cho_factor, cho_solve, cho_solve_banded, cholesky_banded, lstsq, solve_triangular,
)
from scipy.linalg.blas import dsymv


class _BandedNewton:
    """Solve the same Newton equation in third-difference coordinates.

    Write jerk = D u where D is the third backward difference with zero
    prehistory. Each integrated jerk response is quadratic in lag or lower,
    so multiplying by D cancels all but the four latest time slots. With
    x = R D u the normal matrix therefore has lower bandwidth seven for
    interleaved planar coordinates. Only the Newton solve changes basis.
    """

    def __init__(self, planner):
        n = planner.horizon
        difference = np.diff(np.eye(n), n=3, axis=0, prepend=np.zeros((3, n)))
        self.change = planner._unconstrained_factor[::2, ::2] @ difference
        cost = self.change.T @ self.change
        self.cost = np.zeros((n, 2, 8))
        for lag in range(4):
            self.cost[:n-lag, :, 2*lag] = cost.diagonal(lag)[:, None]

        # Time invariance lets us use the final interval as a template.
        # Earlier intervals simply drop columns preceding the first input.
        edges = len(planner.normals)
        self.capture_count = planner._capture_count
        a = planner.problem._constraint
        rows = np.vstack((a[2*n-2:2*n, -8:], a[8*n-6:8*n, -8:],
                          a[10*n-2:10*n, -8:], planner._zmp_rows[-4*edges:, -8:],
                          a[-edges:, -8:]))
        local = rows @ np.kron(difference[-4:, -4:], np.eye(2))
        # Store each row's outer product in LAPACK lower-band order,
        # grouped by the four possible offsets from the current time.
        i, j = np.tril_indices(8)
        packed = np.zeros((len(rows), 8, 8))
        packed[:, j, i-j] = local[:, i] * local[:, j]
        self.stage = packed[:-edges].reshape(-1, 64)
        self.capture = packed[-edges:].reshape(-1, 64)

    def normal_matrix(self, weights):
        n = len(self.cost)
        edges = len(self.capture)
        split = len(weights) - self.capture_count * edges
        by_time = np.hstack((weights[:2*n].reshape(n, 2), weights[2*n:8*n].reshape(n, 6),
                             weights[8*n:10*n].reshape(n, 2), weights[10*n:split].reshape(n, -1)))
        blocks = by_time @ self.stage
        if self.capture_count == 1:
            blocks[-1] += weights[split:] @ self.capture
        else:
            blocks += weights[split:].reshape(n, edges) @ self.capture
        blocks = blocks.reshape(n, 4, 2, 8)
        band = self.cost.copy()
        for lag in range(4):
            band[:n-lag] += blocks[lag:, 3-lag]
        return band.reshape(-1, 8).T

    def factor(self, weights):
        normal = self.normal_matrix(weights)
        if not np.isfinite(normal).all():
            raise FloatingPointError
        factor = cholesky_banded(normal, lower=True, overwrite_ab=True, check_finite=False)
        if not np.isfinite(factor).all():
            raise FloatingPointError

        def solve(rhs):
            b = self.change.T @ rhs.reshape(-1, 2)
            if not np.isfinite(b).all():
                raise FloatingPointError
            u = cho_solve_banded((factor, True), b.ravel(), check_finite=False)
            return (self.change @ u.reshape(-1, 2)).ravel()

        return solve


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
        self.dual = None
        try:
            self.band = _BandedNewton(planner)
        except FloatingPointError:
            self.band = None  # The original dense coordinates may still be usable.
        factor = planner._unconstrained_factor[::2, ::2]
        self.transform = solve_triangular(factor, np.eye(n))
        capture = np.array([1., np.sqrt(planner.height / planner.gravity), 0.])
        capture_states = planner.state_control if planner.capture_reserve else planner.state_control[-1]
        # One axis of each jerk, velocity and acceleration row, followed
        # by one planar point for each ZMP control and capture point.
        self.pairs = 5 * n
        self.mapping = np.vstack((
            np.eye(n), planner.v_control, planner.state_control[:, 2],
            planner.z_control, capture @ capture_states,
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

    def factor(self, weights):
        normal = self.normal_matrix(weights)
        if not np.isfinite(normal).all():
            raise FloatingPointError
        factor = cho_factor(normal, overwrite_a=True, check_finite=False)
        if not np.isfinite(factor[0]).all():
            raise FloatingPointError

        def solve(rhs):
            return cho_solve(factor, rhs, check_finite=False)

        return solve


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


def _can_shift(planner, initial, stamp):
    previous = planner.last_plan
    return (previous is not None
            and len(previous.jerks) == planner.horizon
            and abs(float(stamp) - previous.stamp - planner.dt) <= 1e-6 * planner.dt
            and np.abs(previous.states[1] - initial).max() <= 1e-6)


def _shift_jerks(planner):
    shifted = np.zeros_like(planner.last_plan.jerks)
    shifted[:-1] = planner.last_plan.jerks[1:]
    return planner._unconstrained_factor @ shifted.ravel()


def _starts(planner, initial, stamp):
    """Prefer an on-time shift. Always have a history-independent seed."""
    if _can_shift(planner, initial, stamp):
        yield _shift_jerks(planner), .001

    # Without a matching plan, a zero-jerk rollout can drift far outside
    # support. Start from a stopping sequence and retry with smaller initial
    # multipliers if the Newton system becomes ill-conditioned.
    jerks = _initial_jerks(initial, planner.dt, planner.horizon)
    start = planner._unconstrained_factor @ jerks.ravel()
    yield start.copy(), .001
    yield start, .0001


def _shift_dual(planner, dual):
    """Advance each row family one interval and zero the new last stage."""
    n, edges = planner.horizon, len(planner.normals)
    shifted = np.zeros_like(dual)
    # Upper jerk, velocity and acceleration, followed by ZMP and capture.
    # A terminal-only multiplier has no matching row at the next replan.
    paired = (2, 6, 2)
    upper = paired + (4*edges,)
    if planner.capture_reserve:
        upper += (edges,)
    for start, widths in ((0, upper), (len(dual) - 10*n, paired)):
        for width in widths:
            end = start + n*width
            shifted[start:end-width] = dual[start+width:end]
            start = end
    return shifted


def _trials(planner, initial, stamp, model):
    """Generate fresh primal buffers since each attempt modifies its seed."""
    dual, model.dual = model.dual, None
    previous = planner.last_plan
    if dual is not None and previous is not None and len(previous.jerks) == planner.horizon:
        if _can_shift(planner, initial, stamp):
            yield _shift_jerks(planner), .001, dict(band=model.band, guess=_shift_dual(planner, dual))
        elif np.array_equal(previous.states[0], initial):
            # The measurement is unchanged but the requested preview may differ.
            start = planner._unconstrained_factor @ previous.jerks.ravel()
            yield start, .001, dict(band=model.band, guess=dual)
    dense = _starts(planner, initial, stamp)
    if model.band is None:
        start, barrier = next(dense)
        yield start, barrier, {}

    # For large capture multipliers try a smaller padding first without
    # damping. This retains narrow feasible trajectories during replans.
    recovery = (0., 1e-12, 1e-13) if planner.capture_reserve else ()
    if previous is None and recovery and model.band is not None:
        # A cold start within one reserve width of the tightened boundary
        # can spend most of the first solve fighting ill-conditioning.
        point = initial[0] + np.sqrt(planner.height / planner.gravity) * initial[1]
        clearance = np.min(planner.offsets - planner.normals @ point)
        if clearance <= 2 * planner.capture_reserve:
            start, _ = next(_starts(planner, initial, stamp))
            yield start, .01, dict(band=model.band, recovery=True, damping=1e-12)
            recovery = (0., 1e-13)
    if model.band is not None:
        start, barrier = next(_starts(planner, initial, stamp))
        yield start, barrier, dict(band=model.band)
    for damping in recovery:
        start, _ = next(_starts(planner, initial, stamp))
        yield start, .01, dict(band=model.band, recovery=True, damping=damping)
    for start, barrier in dense:
        yield start, barrier, {}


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
            model = planner._coordinates
            for start, barrier, options in _trials(planner, initial, stamp, model):
                try:
                    decision = _predict_correct(model, problem, bounds, start, barrier, **options)
                except (FloatingPointError, np.linalg.LinAlgError):
                    continue
                if decision is not None:
                    return decision
            return None
    except (FloatingPointError, np.linalg.LinAlgError):
        return None


def _predict_correct(model, problem, bounds, start, barrier, *,
                     band=None, guess=None, recovery=False, damping=0.):
    newton = model if band is None else band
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
    target = bounds - (5e-14 if recovery else 1e-12)
    # A tiny time offset at the next sample changes v + dt*a/2 even
    # with perfect tracking. Keep extra room on both velocity faces.
    velocity = slice(len(x), 4 * len(x))
    padding = 1e-12 if recovery else 1e-10
    target[velocity] -= padding
    target[rows + velocity.start:rows + velocity.stop] -= padding
    # These already checked constant rows have zero response. A measured
    # state on its bound need not be strictly interior for the Newton solve.
    n = model.pairs // 5
    target[2*n:2*n+4] = 1.
    target[rows+2*n:rows+2*n+4] = 1.
    target[paired:paired + len(model.normals)] = 1.
    if guess is None:
        slack = np.maximum(.01, target - apply(x))
        dual = barrier / slack
    else:
        # Stationarity in identity-cost coordinates measures how well the
        # previous multipliers fit the new objective. Discard large jumps.
        # The thresholds select starting points only, never acceptance.
        residual = np.max(np.abs(x + gradient + transpose(guess)))
        if residual > .25:
            return None
        if residual < .002:
            barrier, floor = 1e-12, 1e-8
        elif residual < .04:
            barrier, floor = 1e-7, 1e-5
        else:
            barrier, floor = 1e-5, 1e-3
        slack = np.maximum(floor, target - apply(x))
        dual = np.maximum(guess, barrier / slack)
    for _ in range(40 if guess is None else 16):
        primal = apply(x) - target + slack
        stationarity = x + gradient + transpose(dual)
        gap = slack @ dual
        if not np.isfinite(gap) or gap <= 0:
            return None
        if gap <= 1e-9:
            decision = (model.transform @ x.reshape(-1, 2)).ravel()
            if _certified(problem, decision, dual):
                model.dual = dual
                return decision
            # Another banded step is often cheaper than two dense least
            # squares fits. Dense retries keep the original refinement rule.
            if band is None or recovery or gap <= 1e-12:
                refined = _refine(problem, model.transform, x, dual, stationarity)
                if refined is not None:
                    # Keep the positive interior iterate as a hint. The
                    # refitted multipliers can contain exact zeros.
                    model.dual = dual
                    return refined

        # Eliminate the slack and multiplier steps. Both Newton directions
        # share the same factor of I + G.T diag(dual/slack) G.
        # As a face becomes active, dual/slack may overwhelm the positive
        # definite cost. When requested add damping to the dual diagonal
        # slack/dual in both Newton directions. The actual slack still
        # determines complementarity, step lengths and acceptance.
        denominator = slack + damping * dual if damping else slack
        ratio = dual / denominator
        weights = ratio[:rows].copy()
        weights[:paired] += ratio[rows:]
        solve = newton.factor(weights)

        def direction(product):
            rhs = transpose((product - dual * primal) / denominator) - stationarity
            if not np.isfinite(rhs).all():
                raise FloatingPointError
            dx = solve(rhs)
            ds = -primal - apply(dx)
            dy = -(product + dual * ds) / denominator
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
