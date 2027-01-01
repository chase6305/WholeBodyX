"""A displacement formulation for the separable joint preview QPs.

Each column is one joint. The Hessian and constraint rows couple at most
three adjacent block endpoints, even with the slew cost and acceleration
bounds. Keep this implementation private to the known preview structure.
"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded, cholesky_banded, lstsq

from ._banded import _gram_map, _predictor_corrector
from .qp import QPResult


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
        # Each joint has an independent certificate. Keep accepted columns
        # intact even if one of their neighbours needs a second pass.
        for retry in (False, True):
            pending = np.flatnonzero(active)
            if pending.size:
                if warm is None:
                    seed = np.zeros((len(x), len(pending)))
                else:
                    changes = self.blocks * warm.reshape(-1, joints)[:, active]
                    seed = np.cumsum(changes, axis=0)[:len(x)]
                steps, pending = self._constrained(
                    x, dual, pending, seed, g[:, active], lower[:, active], upper[:, active],
                    retry=retry,
                )
                iterations += steps
            v = (self.d @ x).ravel()
            violation = self._violations(problem, v, dual)
            if not pending.size and np.isinf(violation).any():
                self._refine(problem, v, dual, np.flatnonzero(np.isinf(violation)))
                violation = self._violations(problem, v, dual)
            active = violation > 1e-7
            active[pending] = True
            if not active.any():
                v.setflags(write=False)
                return QPResult("solved", v, iterations, float(violation.max()), "banded preview")
        if pending.size:
            return QPResult("iteration_limit", iterations=iterations, detail="banded preview stalled")
        return QPResult("error", iterations=iterations, detail="banded preview failed validation")

    def _constrained(self, solution, dual, active, x, g, lower, upper, *, retry):
        """Infeasible-start primal-dual predictor-corrector on active joints."""
        m, n = len(lower), len(x)
        ct = self.c.T
        a = self.c @ x
        # A larger initial slack on retry keeps nearly active rows away
        # from the barrier until the stationarity residual has decreased.
        s = np.maximum(1. if retry else 1e-4, np.vstack((upper - a, a - lower)))
        z = np.ones_like(s)
        if retry:
            # Large target offsets can make the first dual step enormous
            # relative to unit multipliers and stall the line search.
            z *= np.maximum(1., np.max(np.abs(g), axis=0))
        delta = 1e-10

        def factorize(weights):
            # Pack independent systems end-to-end with zero cross-joint
            # subdiagonals. Share the factor between the two directions.
            curvature = self.gram @ weights
            bands = self.bands[:, :, None] + curvature.reshape(3, n, -1)
            return cholesky_banded(bands.transpose(0, 2, 1).reshape(3, -1), lower=True)

        for iteration in range(61):
            a = self.c @ x
            primal = np.vstack((a - upper, lower - a)) + s
            stationarity = self.h @ x + g + ct @ (z[:m] - z[m:])
            product = s * z
            # Scale only the retry's internal stopping test. Both passes
            # must still pass the original KKT checks in velocity space.
            scale = np.maximum(1., np.max(np.abs(g), axis=0)) if retry else 1.
            done = ((np.sum(product, axis=0) < 1e-11)
                    & (np.max(np.abs(primal), axis=0) < 1e-9)
                    & (np.max(np.abs(stationarity), axis=0) < 1e-9*scale))
            if done.any():
                solution[:, active[done]] = x[:, done]
                dual[:, active[done]] = z[:, done]
                if done.all():
                    return iteration, active[:0]
                active = active[~done]
                x, g, lower, upper, s, z, primal, stationarity, product = (
                    a[:, ~done] for a in (x, g, lower, upper, s, z, primal, stationarity, product)
                )
            # When complementarity is already at roundoff but the
            # residuals have stalled, switch to recovery early.
            if iteration == 60 or (not retry and iteration >= 20 and np.max(product) < 1e-16):
                return iteration, active
            # At the braking boundary several active rows can be nearly
            # dependent. A fixed dual regularizer times a large multiplier
            # can then dominate the primal tolerance. Bound that product
            # per inequality on retry. Keeping the original regularizer
            # on weak rows also avoids excess curvature in free directions.
            if retry:
                delta = 1e-12 / np.maximum(.01, z)
            step, dx, ds, dz = _predictor_corrector(
                self.c, ct, factorize, s, z, primal, stationarity, product, delta
            )
            x += step * dx
            s += step * ds
            z += step * dz

    def _refine(self, problem, v, dual, columns):
        """Restore strongly binding rows after differencing displacements.

        A few ULPs of cancellation in slew can dominate the duality gap
        with large multipliers. Project onto the associated velocity faces
        and recheck the original problem. Never move a fixed last command.
        """
        joints, n = self.joints, self.d.shape[1]
        rows = problem.constraint[::joints, ::joints][self.keep, :n]
        hi = problem.upper.reshape(-1, joints)[self.keep]
        lo = problem.lower.reshape(-1, joints)[self.keep]
        above, below = np.split(dual, 2)
        y = (above - below) / self.scale
        for j in columns:
            selected = np.abs(y[:, j]) > 1.
            if selected.any():
                u = v[j::joints][:n]
                active = rows[selected].toarray()
                bound = np.where(y[selected, j] > 0., hi[selected, j], lo[selected, j])
                u += lstsq(active, bound - active @ u, lapack_driver="gelsy")[0]

    def _violations(self, problem, v, dual):
        """Maximum violation per joint, infinite without a valid KKT certificate."""
        m = len(self.scale)
        upper, lower = dual[:m] / self.scale, dual[m:] / self.scale
        y = np.zeros_like(problem.lower).reshape(-1, self.joints)
        y[self.keep] = upper - lower
        av = problem.constraint @ v
        high, low = problem.upper - av, av - problem.lower
        violation = np.maximum(0., -np.minimum(high, low).reshape(y.shape).min(axis=0))
        gap = (np.abs(upper * high.reshape(y.shape)[self.keep])
               + np.abs(lower * low.reshape(y.shape)[self.keep])).sum(axis=0)
        hv = (problem.hessian @ v) / self.cost_scale
        aty = problem.constraint.T @ y.ravel()
        # A fixed terminal velocity has an unrestricted equality multiplier.
        n = self.d.shape[1] * self.joints
        residual = np.abs(hv[:n] + problem.gradient[:n] / self.cost_scale + aty[:n])
        scale = np.maximum(1., np.maximum(np.abs(hv[:n]), np.abs(aty[:n])))
        stationary = np.isfinite(residual) & (residual <= 1e-8 * scale)
        valid = (np.isfinite(av).reshape(y.shape).all(axis=0) & (dual >= 0.).all(axis=0)
                 & (gap <= 1e-8) & stationary.reshape(-1, self.joints).all(axis=0))
        return np.where(valid, violation, np.inf)
