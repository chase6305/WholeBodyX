"""Banded Newton systems for displacement-based preview planners."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_solve_banded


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


def _predictor_corrector(c, ct, factorize, s, z, primal, stationarity, product, delta):
    """Primal-dual step for one system or a batch packed by columns.

    Dual regularization bounds curvature near saturation. Recover the slack
    direction with the same regularizer used in the normal equations.
    """
    m = c.shape[0]
    denominator = s + delta*z
    weights = z / denominator
    factor = factorize(weights[:m] + weights[m:])

    def direction(complement):
        k = primal*weights - complement/denominator
        rhs = -stationarity - ct @ (k[:m] - k[m:])
        dx = cho_solve_banded((factor, True), rhs.T.ravel()).reshape(rhs.T.shape).T
        change = c @ dx
        signed = np.concatenate((change, -change))
        dz = k + signed*weights
        return dx, -primal - signed + delta*dz, dz

    _, ds, dz = direction(product)
    mu = np.mean(product, axis=0)
    affine = np.mean((s + _step(s, ds)*ds) * (z + _step(z, dz)*dz), axis=0)
    sigma = np.clip(affine / mu, 0., 1.)**3
    dx, ds, dz = direction(product + ds*dz - sigma*mu)
    step = .995 * np.minimum(_step(s, ds), _step(z, dz))
    return step, dx, ds, dz
