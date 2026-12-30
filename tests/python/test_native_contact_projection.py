"""Independent checks of the optional fallback contact projection kernel."""

import importlib.util
import os
from types import SimpleNamespace

import numpy as np
import pytest

from wholebodyx.contact_wbc import _projection_fit
from wholebodyx.task_wbc import _fit


@pytest.fixture
def kernel():
    if importlib.util.find_spec("wholebodyx_native") is not None:
        import wholebodyx_native
        if hasattr(wholebodyx_native, "_contact_fit"):
            return wholebodyx_native._contact_fit
    if os.environ.get("WBX_REQUIRE_NATIVE") == "1":
        pytest.fail("rebuild wholebodyx-native with contact projection support")
    pytest.skip("optional native contact kernel not installed")


def test_projection_solver_selection_is_explicit_and_local(monkeypatch):
    import wholebodyx.native as native

    monkeypatch.setattr(native, "_extension", SimpleNamespace)
    assert _projection_fit("python") is _fit
    with pytest.raises(ImportError, match="contact projection"):
        _projection_fit("native")
    for invalid in ("auto", None, ["native"], True, 1):
        with pytest.raises(ValueError, match="projection_solver"):
            _projection_fit(invalid)
    calls = []

    def uncertain(*args):
        calls.append(args[-1])
        return None

    monkeypatch.setattr(native, "_extension", lambda: SimpleNamespace(_contact_fit=uncertain))
    fit = _projection_fit("native")
    x, _, binding = fit(np.eye(2), np.ones(2), np.eye(2), np.array([0., .4]), initial_active=(0,))
    np.testing.assert_allclose(x, [0., .4])
    assert calls == [(0,)] and set(binding) == {0, 1}


@pytest.mark.parametrize("m,n", [(1, 6), (3, 14), (8, 8), (10, 4)])
def test_projection_constrained_least_squares_is_optimal(kernel, serial_linprog, m, n):
    rng = np.random.default_rng(7894 + n)
    for i in range(12):
        a, b = rng.normal(size=(m, n)), rng.normal(size=m)*4.
        if i % 3 == 0 and m > 1:
            a[-1] = 2.*a[0]
        c = np.vstack((np.eye(n), -np.eye(n), rng.normal(size=(n, n))))
        d = rng.uniform(.1, .8, len(c))
        d[:2] = 0.
        initial = (0, 1) if i % 2 else ()
        inputs = [z.copy() for z in (a, b, c, d)]
        x, count, binding = kernel(a, b, c, d, initial)
        assert count >= 1
        np.testing.assert_array_less(c @ x-d, 1.e-8)
        np.testing.assert_allclose(c[binding] @ x, d[binding], atol=1.e-9)
        grad = a.T @ (a @ x-b)
        # A convex quadratic is minimized iff no feasible direction descends.
        result = serial_linprog(grad, c, d, bounds=(None, None))
        assert result.success and grad @ x-result.fun < 1.e-7
        reference, _, _ = _fit(a, b, c, d, initial_active=initial)
        np.testing.assert_allclose(a @ x, a @ reference, atol=1.e-8)
        for source, copy in zip((a, b, c, d), inputs):
            np.testing.assert_array_equal(source, copy)


def test_native_projection_checks_active_set_rank_dimensions_and_finiteness(kernel):
    a, b = np.eye(2), np.ones(2)
    c, d = np.array([[1., 0.], [2., 0.]]), np.zeros(2)
    assert kernel(a, b, c, d, [0, 1]) is None
    assert kernel(a, b, c, d+1., [0]) is None
    assert kernel(a, b, c, d-1.) is None
    for bad in ([-1], [2], [1, 1]):
        with pytest.raises(ValueError, match="active"):
            kernel(a, b, c, d, bad)
    for args in ((a, b[:-1], c, d), (a, b, c[:, :1], d), (a, b, c, d[:-1]),
                 (a, b, c, d*np.nan), (a[:0], b[:0], c, d)):
        with pytest.raises(ValueError, match="arrays"):
            kernel(*args)
    point, count, binding = kernel(a[:, :0], b, c[:, :0], d)
    assert not point.size and count == 0 and binding == []
    free, _, _ = kernel(a, b, c[:0], d[:0])
    np.testing.assert_allclose(free, b)


def test_native_projection_detects_poorly_conditioned_basis(kernel):
    # Large QR diagonal entries alone miss this nearly dependent pair.
    c = np.array([[1.e-8, 0.], [1., 1.e-8]])
    assert kernel(np.eye(2), np.ones(2), c, np.zeros(2), [0, 1]) is None
    # For the objective the same geometry must select a truncated SVD.
    x, _, _ = kernel(c.T.copy(), np.ones(2), c[:0], np.zeros(0))
    expected, _, _ = _fit(c.T, np.ones(2), c[:0], np.zeros(0))
    np.testing.assert_allclose(x, expected, atol=1.e-12)
