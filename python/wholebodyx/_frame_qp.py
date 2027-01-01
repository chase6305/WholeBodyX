"""Time-banded Gauss-Newton subproblems for frame position tracking."""

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded, cho_solve_banded

from ._banded import _gram_map, _predictor_corrector
from .qp import QPResult, _validated_qp_solution
from .sparse_qp import SparseQuadraticProgram


class _FrameQP:
    """One displacement per joint and future knot, divided by the step size.

    D x gives commands, D² x their differences. The first row of D² x
    is the first command, so its bounds include the initial velocity.
    """

    def __init__(self, horizon, joints, control_weight, slew_limits):
        self.n, self.joints = horizon, joints
        self.control_weight = control_weight
        eye = sparse.eye(horizon, format="csr")
        d = eye - sparse.eye(horizon, k=-1, format="csr")
        a = sparse.vstack([eye, d, d @ d] if slew_limits else [eye, d], format="csr")
        self.gram = _gram_map(a)
        identity = sparse.eye(joints, format="csr")
        self.constraint = sparse.kron(a, identity, format="csr")
        self.difference = sparse.kron(d, identity, format="csr")
        self.effort = control_weight * sparse.kron(d.T @ d, identity, format="csr")
        self.triangle = np.tril_indices(joints)

    def multiply(self, blocks, x):
        return self.effort @ x + np.einsum("ijk,ik->ij", blocks, x.reshape(self.n, -1)).ravel()

    def solve(self, blocks, gradient, lower, upper, x0, solver):
        if solver is None:
            return self._banded(blocks, gradient, lower, upper, x0)
        h = self.effort + sparse.block_diag(blocks, format="csc")
        qp = SparseQuadraticProgram(h, gradient, self.constraint, lower, upper)
        result = solver.solve(qp, warm_start=x0.copy())
        if result.status != "solved":
            return result
        x = np.asarray(result.x)
        if x.shape != x0.shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            return QPResult("error", iterations=result.iterations, detail="invalid frame QP result")
        return _validated_qp_solution(
            x, self.constraint, lower, upper, iterations=result.iterations, detail=result.detail
        )

    def _banded(self, blocks, gradient, lower, upper, x0):
        n, joints = self.n, self.joints
        # The frame Jacobians couple joints only at the same knot. Slew
        # bounds reach two knots back along the same joint. This gives a
        # lower bandwidth of 2*joints, independent of the horizon.
        bands = np.zeros((2*joints + 1, n, joints))
        row, column = self.triangle
        bands[row - column, :, column] = blocks[:, row, column].T
        bands[0] += 2.*self.control_weight
        bands[0, -1] -= self.control_weight
        bands[joints, :-1] = -self.control_weight
        scale = bands[0].max()
        bands /= scale

        # In free motion the block tridiagonal optimum is often already
        # feasible. Certify it before introducing any barrier curvature.
        try:
            factor = cholesky_banded(bands[:joints+1].reshape(joints+1, -1), lower=True)
            direct = cho_solve_banded((factor, True), -gradient/scale)
        except np.linalg.LinAlgError:
            direct = None
        if direct is not None:
            values = self.constraint @ direct
            violation = max(0., float(np.max(lower - values)), float(np.max(values - upper)))
            if (violation <= 1e-10
                    and np.max(abs(self.multiply(blocks, direct) + gradient)) <= 1e-9*scale):
                return QPResult("solved", direct, 0, violation, "unconstrained frame QP")

        def factorize(weights):
            curvature = self.gram @ weights.reshape(-1, joints)
            h = bands.copy()
            h[::joints] += curvature.reshape(3, n, joints)
            return cholesky_banded(h.reshape(2*joints + 1, -1), lower=True)

        x = x0.copy()
        c, ct = self.constraint, self.constraint.T
        m = len(lower)
        values = c @ x
        s = np.maximum(.01, np.concatenate((upper - values, values - lower)))
        z = np.ones_like(s)
        for k in range(71):
            values = c @ x
            residual = np.concatenate((values - upper, lower - values))
            primal = residual + s
            stationarity = (self.multiply(blocks, x) + gradient)/scale + ct @ (z[:m] - z[m:])
            product = s*z
            if (product.sum() < 1e-10 and np.max(np.abs(primal)) < 1e-9
                    and np.max(np.abs(stationarity)) < 1e-8 and np.all(z >= 0.)
                    and np.sum(np.abs(residual*z)) < 1e-8):
                return QPResult("solved", x, k, max(0., float(residual.max())), "banded frame QP")
            if k == 70:
                return QPResult("iteration_limit", iterations=k, detail="frame QP stalled")
            delta = 1e-10 / np.maximum(1., z)
            step, dx, ds, dz = _predictor_corrector(
                c, ct, factorize, s, z, primal, stationarity, product, delta
            )
            x += step*dx
            s += step*ds
            z += step*dz
