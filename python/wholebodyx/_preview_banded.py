"""A displacement formulation for the separable joint preview QPs.

Each column is one joint. The Hessian and constraint rows couple at most
three adjacent block endpoints, even with the slew cost and acceleration
bounds. Keep this implementation private to the known preview structure.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded

from .qp import QPResult


def _step(value, delta):
    """Largest step in [0, 1] keeping each column nonnegative."""
    return 1. / np.maximum(1., np.max(-delta / value, axis=0))


def _gram_map(c):
    """Map row weights to the three lower bands of C.T @ diag(w) @ C."""
    rows, n = c.shape
    bands = []
    for i in range(min(n, 3)):
        products = c[:, :n-i].multiply(c[:, i:]).T
        bands.extend((products, sparse.csr_matrix((i, rows))))
    if n < 3:
        bands.append(sparse.csr_matrix(((3-n)*n, rows)))
    return sparse.vstack(bands, format="csr")


class _BandedPreview:
    """Reusable factors and row maps for one immutable preview template."""

    def __init__(self, problem, blocks, stop, joints):
        self.joints = joints
        self.blocks = np.asarray(blocks)[:, None]
        # x_i is cumulative displacement divided by dt. A held command is
        # (x_i - x_{i-1}) / blocks[i]. Eliminate the fixed last command.
        n = len(blocks) - int(stop)
        inverse = 1. / self.blocks[:, 0]
        if stop:
            inverse[-1] = 0.
        self.d = sparse.diags((inverse, -inverse[1:]), (0, -1), format="csr")[:, :n]
        h = (self.d.T @ problem.hessian[::joints, ::joints] @ self.d).toarray()
        # Normalize the complete objective once. The complementarity
        # tolerance must not depend on the chosen units for cost.
        self.cost_scale = h.diagonal().max()
        h /= self.cost_scale
        self.bands = np.zeros((3, n))
        for i in range(min(n, 3)):
            self.bands[i, :n-i] = h.diagonal(-i)
        self.factor = cholesky_banded(self.bands, lower=True)
        self.h = sparse.csr_matrix(np.triu(np.tril(h, 2), -2))

        c = (problem.constraint[::joints, ::joints] @ self.d).toarray()
        scale = np.max(np.abs(c), axis=1)
        self.keep = scale > 0.
        self.scale = scale[self.keep, None]
        c = c[self.keep] / self.scale
        # Discard cancellation noise from differencing cumulative rows.
        c[np.abs(c) < 32. * np.finfo(float).eps] = 0.
        self.c = sparse.csr_matrix(c)
        self.gram = _gram_map(self.c)

    @property
    def fixed_matrix_bytes(self):
        return self.bands.nbytes + sum(
            part.nbytes for matrix in (self.d, self.h, self.c, self.gram)
            for part in (matrix.data, matrix.indices, matrix.indptr)
        )

    def solve(self, problem, warm):
        joints = self.joints
        g = (self.d.T @ problem.gradient.reshape(-1, joints)) / self.cost_scale
        lower = problem.lower.reshape(-1, joints)[self.keep] / self.scale
        upper = problem.upper.reshape(-1, joints)[self.keep] / self.scale
        x = cho_solve_banded((self.factor, True), -g)
        values = self.c @ x
        active = ((values < lower) | (values > upper)).any(axis=0)
        dual = np.zeros((2*len(lower), joints))
        iterations = 0
        if active.any():
            seed = np.zeros_like(x[:, active])
            if warm is not None:
                changes = self.blocks * warm.reshape(-1, joints)
                seed = np.cumsum(changes, axis=0)[:len(x), active]
            iterations = self._constrained(
                x, dual, np.flatnonzero(active), seed,
                g[:, active], lower[:, active], upper[:, active],
            )
            if iterations is None:
                return QPResult("iteration_limit", iterations=60, detail="banded preview stalled")
        return self._check(problem, (self.d @ x).ravel(), dual, iterations)

    def _constrained(self, solution, dual, active, x, g, lower, upper):
        """Infeasible-start primal-dual predictor-corrector on active joints."""
        m, n = len(lower), len(x)
        ct = self.c.T
        a = self.c @ x
        s = np.maximum(1e-4, np.vstack((upper - a, a - lower)))
        z = np.ones_like(s)
        # Dual regularization bounds the normal-equation curvature near
        # saturation. Include the same term when recovering the slack step.
        delta = 1e-10

        def direction(complement):
            k = primal * weights - complement / denominator
            rhs = -stationarity - ct @ (k[:m] - k[m:])
            dx = cho_solve_banded((factor, True), rhs.T.ravel()).reshape(-1, n).T
            change = self.c @ dx
            signed = np.vstack((change, -change))
            dz = k + signed * weights
            return dx, -primal - signed + delta * dz, dz

        for iteration in range(61):
            a = self.c @ x
            primal = np.vstack((a - upper, lower - a)) + s
            stationarity = self.h @ x + g + ct @ (z[:m] - z[m:])
            product = s * z
            done = ((np.sum(product, axis=0) < 1e-11)
                    & (np.max(np.abs(primal), axis=0) < 1e-9)
                    & (np.max(np.abs(stationarity), axis=0) < 1e-9))
            if done.any():
                solution[:, active[done]] = x[:, done]
                dual[:, active[done]] = z[:, done]
                if done.all():
                    return iteration
                active = active[~done]
                x, g, lower, upper, s, z, primal, stationarity, product = (
                    a[:, ~done] for a in (x, g, lower, upper, s, z, primal, stationarity, product)
                )
            if iteration == 60:
                return None
            denominator = s + delta * z
            weights = z / denominator
            curvature = self.gram @ (weights[:m] + weights[m:])
            # Pack independent systems end-to-end with zero cross-joint
            # subdiagonals. Reuse their Cholesky factor in both directions.
            bands = self.bands[:, :, None] + curvature.reshape(3, n, -1)
            factor = cholesky_banded(bands.transpose(0, 2, 1).reshape(3, -1), lower=True)
            _, ds, dz = direction(product)
            mu = np.mean(product, axis=0)
            affine = np.mean((s + _step(s, ds)*ds) * (z + _step(z, dz)*dz), axis=0)
            sigma = np.clip(affine / mu, 0., 1.)**3
            dx, ds, dz = direction(product + ds*dz - sigma*mu)
            step = .995 * np.minimum(_step(s, ds), _step(z, dz))
            x += step * dx
            s += step * ds
            z += step * dz

    def _check(self, problem, v, dual, iterations):
        """Verify bounds, stationarity and complementarity in velocity units."""
        m = len(self.scale)
        upper, lower = dual[:m] / self.scale, dual[m:] / self.scale
        y = np.zeros_like(problem.lower).reshape(-1, self.joints)
        y[self.keep] = upper - lower
        av = problem.constraint @ v
        high, low = problem.upper - av, av - problem.lower
        violation = max(0., -float(high.min()), -float(low.min()))
        gap = (np.abs(upper * high.reshape(y.shape)[self.keep])
               + np.abs(lower * low.reshape(y.shape)[self.keep])).sum(axis=0)
        hv = (problem.hessian @ v) / self.cost_scale
        aty = problem.constraint.T @ y.ravel()
        # A fixed terminal velocity has an unrestricted equality multiplier.
        n = self.d.shape[1] * self.joints
        residual = np.abs(hv[:n] + problem.gradient[:n] / self.cost_scale + aty[:n])
        scale = np.maximum(1., np.maximum(np.abs(hv[:n]), np.abs(aty[:n])))
        if (not np.isfinite(av).all() or violation > 1e-7
                or not (dual >= 0.).all() or not (gap <= 1e-8).all()
                or not np.isfinite(residual).all() or not (residual <= 1e-8 * scale).all()):
            return QPResult("error", iterations=iterations, detail="banded preview failed validation")
        v.setflags(write=False)
        return QPResult("solved", v, iterations, violation, "banded preview")
