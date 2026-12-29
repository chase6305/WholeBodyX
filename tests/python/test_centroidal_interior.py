"""Independent optima and fallback checks for constrained CoM previews."""

import numpy as np
import pytest

from wholebodyx import OSQPSolver
from wholebodyx.centroidal import CoMPreviewMPC

SUPPORT = np.array([[-.12, -.09], [.12, -.09], [.12, .09], [-.12, .09]])


@pytest.mark.parametrize("n", [8, 20, 60, 100])
def test_active_pulses_balance_known_jerk_multipliers(n):
    planner = CoMPreviewMPC(SUPPORT, .8, horizon=n)
    # These opposing pulses return velocity and acceleration to zero.
    expected = np.zeros((n, 2))
    expected[:4, 0] = [3., -3., -3., 3.]
    expected[4:8, 1] = -expected[:4, 0]
    dt = planner.dt
    states = np.zeros((n + 1, 3, 2))
    for k, jerk in enumerate(expected):
        p, v, a = states[k]
        states[k + 1] = [p + dt*v + .5*dt**2*a + dt**3/6*jerk,
                         v + dt*a + .5*dt**2*jerk, a + dt*jerk]
    # The velocity impulse response is (lag + 1/2) dt². Choose the
    # tracking residual to balance jerk cost and signed bound multipliers.
    lag = np.arange(n)[:, None] - np.arange(n)
    response = np.maximum(lag + .5, 0) * dt**2
    correction = np.linalg.solve(response.T, 1e-5 * expected + .001 * np.sign(expected))
    velocities = states[1:, 1] + correction / .01
    plan = planner.plan(*states[0], states[1:, 0], target_velocities=velocities)
    assert planner._interior_solves == 1
    assert planner._direct_solves == planner._qp_solves == 0
    assert planner.validate_plan(plan) == 0
    np.testing.assert_allclose(plan.jerks, expected, rtol=0., atol=1e-4)
    np.testing.assert_allclose(plan.states, states, rtol=0., atol=1e-5)
    planner.reset()
    assert planner._interior_solves == 0 and planner.last_plan is None


@pytest.mark.parametrize("kind", ["disabled", "replacement", "factorization", "physical"])
def test_constrained_fallback_preserves_original_solver(monkeypatch, kind):
    from wholebodyx import _preview_qp
    planner = CoMPreviewMPC(SUPPORT, .8, unconstrained_fast_path=kind != "disabled")
    if kind == "replacement":
        planner.solver = OSQPSolver()
    elif kind == "factorization":
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("injected")
        monkeypatch.setattr(_preview_qp, "cholesky_banded", fail)
        monkeypatch.setattr(_preview_qp, "cho_factor", fail)
    elif kind == "physical":
        monkeypatch.setattr(planner, "validate_plan", lambda plan: np.inf)
    zero = np.zeros(2)
    plan = planner.plan(zero, zero, zero, np.tile([.08, .04], (20, 1)))
    assert planner._qp_solves == 1 and planner._interior_solves == 0
    assert planner.solver._solver is not None
    assert CoMPreviewMPC.validate_plan(planner, plan) <= 1e-6


@pytest.mark.parametrize("mode, index", [("active", 170), ("active", 232), ("mixed", 124)])
def test_long_preview_cold_rejections_have_feasible_solutions(mode, index):
    from soak_com_preview import Case

    case = Case(100, mode, seed=20261112)
    for k in range(index):
        case.next_input(k)
    case.report["attempts"] = index
    case.step()
    assert case.report["witnesses"] == 1
    assert case.report["interior_accepts"] == 1
    assert case.report["backend_calls"] == 0
    assert case.report["max_physical_violation"] <= 1e-10


@pytest.mark.parametrize("edges", [3, 5, 8])
def test_planar_operators_match_expanded_qp(edges):
    from wholebodyx._preview_qp import _PreviewCoordinates

    theta = np.arange(edges) * 2 * np.pi / edges + .25
    planner = CoMPreviewMPC(np.column_stack((.15*np.cos(theta), .12*np.sin(theta))), .82)
    model = _PreviewCoordinates(planner)
    transform = np.kron(model.transform, np.eye(2))
    matrix = planner.problem._constraint @ transform
    rng = np.random.default_rng(edges)
    x = rng.normal(size=matrix.shape[1])
    y = rng.normal(size=matrix.shape[0])
    weights = rng.uniform(.01, 2., len(matrix))
    np.testing.assert_allclose(model.apply(x), matrix @ x, atol=1e-11)
    np.testing.assert_allclose(model.transpose(y), matrix.T @ y, atol=1e-11)
    np.testing.assert_allclose(model.normal_matrix(weights),
                               np.eye(len(x)) + matrix.T @ (weights[:, None] * matrix),
                               atol=1e-9)


def test_original_qp_certificate_requires_all_kkt_conditions():
    from wholebodyx._preview_qp import _certified
    from wholebodyx.qp import QuadraticProgram

    def problem(gradient):
        return QuadraticProgram(np.eye(1), np.array([gradient]), np.eye(1),
                                np.array([-1.]), np.array([1.]))

    at_upper = np.array([1.])
    assert _certified(problem(-2.), at_upper, np.array([1., 0.]))
    assert _certified(problem(2.), -at_upper, np.array([0., 1.]))
    # Each invalid candidate violates a different part of the certificate.
    assert not _certified(problem(0.), at_upper, np.array([-1., 0.]))
    assert not _certified(problem(-2.), at_upper, np.array([.9, 0.]))
    assert not _certified(problem(-1.), np.zeros(1), np.array([1., 0.]))
    assert not _certified(problem(-2.), np.nextafter(at_upper, np.inf), np.array([1., 0.]))


def test_infeasible_initial_zmp_skips_trial_and_clears_plan():
    planner = CoMPreviewMPC(SUPPORT, .8)
    zero = np.zeros(2)
    planner.plan(zero, zero, zero, np.zeros((20, 2)))
    with pytest.raises(RuntimeError, match="CoM MPC failed"):
        planner.plan([.4, 0.], zero, zero, np.zeros((20, 2)))
    assert planner._coordinates is None
    assert planner._qp_solves == 1 and planner.last_plan is None


def test_refinement_rechecks_dual_sign_and_inactive_bounds():
    from wholebodyx._preview_qp import _refine
    from wholebodyx.qp import QuadraticProgram

    def refine(gradient):
        qp = QuadraticProgram(np.eye(2), np.array(gradient), np.eye(2),
                              -np.ones(2), np.ones(2))
        x = np.array([1., 0.])
        dual = np.array([1.000001, 0., 0., 0.])
        stationarity = x + qp.gradient + dual[:2]
        result = _refine(qp, np.eye(1), x, dual, stationarity)
        np.testing.assert_array_equal(x, [1., 0.])
        np.testing.assert_array_equal(dual, [1.000001, 0., 0., 0.])
        return result

    np.testing.assert_allclose(refine([-2., -.01]), [1., .01])
    assert refine([0., -.01]) is None  # negative multiplier
    assert refine([-2., -2.]) is None  # exceeds the second upper bound


@pytest.mark.parametrize("dt, horizon", [(.02, 20), (.1, 60), (.15, 100), (.5, 20)])
def test_interior_seed_stops_measured_motion(dt, horizon):
    from wholebodyx._preview_qp import _initial_jerks

    initial = np.array([[.05, .01], [-.14, .09], [.36, -.2]])
    v, a = initial[1:]
    for jerk in _initial_jerks(initial, dt, horizon):
        v = v + dt*a + .5*dt**2*jerk
        a = a + dt*jerk
    np.testing.assert_allclose([v, a], 0., atol=1e-13)


def test_retry_starts_with_fresh_jerks_and_keeps_qp_fallback(monkeypatch):
    from wholebodyx import _preview_qp

    planner = CoMPreviewMPC(SUPPORT, .8)
    starts = []

    def fail(model, problem, bounds, start, barrier, **options):
        starts.append(start.copy())
        start.fill(np.nan)
        raise np.linalg.LinAlgError("injected")

    monkeypatch.setattr(_preview_qp, "_predict_correct", fail)
    plan = planner.plan([0., 0.], [.02, -.01], [.05, .03], np.tile([.08, .04], (20, 1)))
    assert len(starts) == 3  # one banded and both original dense attempts
    for seed in starts[1:]:
        np.testing.assert_array_equal(starts[0], seed)
        assert np.isfinite(seed).all()
    assert planner._qp_solves == 1 and planner.validate_plan(plan) <= 1e-6


def test_shift_requires_matching_time_and_state():
    from wholebodyx._preview_qp import _starts

    planner = CoMPreviewMPC(SUPPORT, .8)
    first = planner.plan(*np.zeros((3, 2)), np.tile([.08, .06], (20, 1)), stamp=1.)
    state = first.states[1]
    shifted = np.vstack((first.jerks[1:], [0., 0.]))
    candidates = list(_starts(planner, state, 1.1))
    np.testing.assert_allclose(candidates[0][0], planner._unconstrained_factor @ shifted.ravel())
    assert len(candidates) == 3
    assert len(list(_starts(planner, state, 1.05))) == 2
    assert len(list(_starts(planner, state + .002, 1.1))) == 2
    planner.reset()
    assert len(list(_starts(planner, state, 1.1))) == 2


def test_original_units_refinement_recovers_scaled_stationarity():
    from wholebodyx._preview_qp import _refine
    from wholebodyx.qp import QuadraticProgram

    # A transformed residual rounded down to zero cannot account for the
    # multiplier error. The original QP still exposes it at the active face.
    problem = QuadraticProgram(np.eye(2), np.array([-2., 0.]), np.eye(2),
                               -np.ones(2), np.ones(2))
    x = np.array([1., 0.])
    dual = np.array([1.000001, 0., 0., 0.])
    result = _refine(problem, np.eye(1), x, dual, np.zeros(2))
    np.testing.assert_array_equal(result, x)
    np.testing.assert_array_equal(dual, [1.000001, 0., 0., 0.])


@pytest.mark.parametrize("n, dt, edges", [(8, .1, 4), (20, .1, 4), (32, .02, 3), (60, .1, 5), (100, .15, 8)])
def test_banded_newton_matches_full_normal_equation(n, dt, edges):
    from wholebodyx._preview_qp import _PreviewCoordinates

    theta = np.arange(edges) * 2 * np.pi / edges + .25
    support = np.column_stack((.15*np.cos(theta), .12*np.sin(theta)))
    planner = CoMPreviewMPC(support, .82, horizon=n, dt=dt)
    model = _PreviewCoordinates(planner)
    band = model.band
    rng = np.random.default_rng(n)
    weights = rng.uniform(.01, 2., len(planner.problem._constraint))
    packed = band.normal_matrix(weights)
    full = np.zeros((2*n, 2*n))
    for lag in range(8):
        j = np.arange(2*n-lag)
        full[j+lag, j] = full[j, j+lag] = packed[lag, :len(j)]

    # Compare every entry, including the truncated first three stages,
    # off-band zeros and the terminal capture contribution.
    change = np.kron(band.change, np.eye(2))
    dense = model.normal_matrix(weights)
    np.testing.assert_allclose(full, change.T @ dense @ change, rtol=1e-9, atol=1e-9)
    solve = band.factor(weights)
    for rhs in rng.normal(size=(2, 2*n)):
        np.testing.assert_allclose(solve(rhs), np.linalg.solve(dense, rhs),
                                   atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("failure", ["factor", "certificate"])
def test_banded_failure_retries_dense_from_fresh_seed(monkeypatch, failure):
    from wholebodyx import _preview_qp

    planner = CoMPreviewMPC(SUPPORT, .8, horizon=60)
    original = _preview_qp._predict_correct
    starts = []

    def trial(model, problem, bounds, start, barrier, *, band=None):
        starts.append(start.copy())
        if band is not None:
            start.fill(np.nan)
            if failure == "factor":
                raise np.linalg.LinAlgError("injected")
            return None
        return original(model, problem, bounds, start, barrier)

    monkeypatch.setattr(_preview_qp, "_predict_correct", trial)
    plan = planner.plan([0., 0.], [.02, -.01], [.05, .03], np.tile([.08, .04], (60, 1)))
    assert len(starts) >= 2
    np.testing.assert_array_equal(starts[0], starts[1])
    assert planner._interior_solves == 1 and planner._qp_solves == 0
    assert planner.validate_plan(plan) <= 1e-6


def test_long_active_preview_uses_banded_factor(monkeypatch):
    from wholebodyx import _preview_qp

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected dense retry")

    monkeypatch.setattr(_preview_qp, "cho_factor", unexpected)
    planner = CoMPreviewMPC(SUPPORT, .8, horizon=100)
    plan = planner.plan(*np.zeros((3, 2)), np.tile([.08, .04], (100, 1)))
    assert planner._interior_solves == 1
    assert planner.validate_plan(plan) == 0


@pytest.mark.parametrize("reserve", [0., .005])
def test_shift_dual_preserves_row_order_and_drops_terminal_multiplier(reserve):
    from wholebodyx._preview_qp import _shift_dual

    n = 32
    planner = CoMPreviewMPC(SUPPORT[:3], .8, horizon=n, capture_reserve=reserve)
    dual = np.arange(len(planner.problem._constraint) + 10*n, dtype=float) + 1
    shifted = _shift_dual(planner, dual)
    widths = [2, 6, 2, 12, 3, 2, 6, 2]
    start = 0
    for i, width in enumerate(widths):
        stages = 1 if i == 4 and not reserve else n
        end = start + stages*width
        before = dual[start:end].reshape(stages, width)
        after = shifted[start:end].reshape(stages, width)
        np.testing.assert_array_equal(after[:-1], before[1:])
        np.testing.assert_array_equal(after[-1], np.zeros(width))
        start = end
    assert start == len(dual)
    np.testing.assert_array_equal(dual, np.arange(len(dual)) + 1)


def test_primal_dual_seed_only_reused_for_matching_state_and_cleared_on_reset():
    from wholebodyx._preview_qp import _trials, _shift_dual

    planner = CoMPreviewMPC(SUPPORT, .8, horizon=60)
    zero = np.zeros((3, 2))
    targets = np.tile([.08, .06], (60, 1))
    first = planner.plan(*zero, targets)
    model = planner._coordinates
    dual = model.dual.copy()
    _, _, options = next(_trials(planner, first.states[1], .1, model))
    np.testing.assert_array_equal(options["guess"], _shift_dual(planner, dual))
    model.dual = dual
    _, _, options = next(_trials(planner, first.states[1], .05, model))
    assert "guess" not in options
    model.dual = dual
    _, _, options = next(_trials(planner, zero, .01, model))
    np.testing.assert_array_equal(options["guess"], dual)
    planner.plan(*zero, targets)
    assert model.dual is not None
    planner.plan(*zero, np.zeros_like(targets))
    assert model.dual is None
    planner.plan(*zero, targets)
    assert model.dual is not None
    planner.reset()
    assert model.dual is None


def test_failed_warm_trial_keeps_fresh_primal_and_backend_paths(monkeypatch):
    from wholebodyx import _preview_qp

    planner = CoMPreviewMPC(SUPPORT, .8, horizon=32)
    zero = np.zeros((3, 2))
    targets = np.tile([.08, .06], (32, 1))
    first = planner.plan(*zero, targets)
    original = _preview_qp._predict_correct
    guesses = []

    def trial(model, problem, bounds, start, barrier, **options):
        guesses.append(options.get("guess") is not None)
        if guesses[-1]:
            start.fill(np.nan)
            raise FloatingPointError
        assert np.isfinite(start).all()
        return original(model, problem, bounds, start, barrier, **options)

    monkeypatch.setattr(_preview_qp, "_predict_correct", trial)
    second = planner.plan(*zero, targets, stamp=.01)
    assert guesses[:2] == [True, False]
    np.testing.assert_allclose(first.jerks, second.jerks)
    assert planner._interior_solves == 2
    planner.solver = OSQPSolver(eps_abs=1e-7, eps_rel=1e-7, max_iter=50000)
    planner.plan(*zero, np.zeros_like(targets))
    assert planner._coordinates.dual is None and planner._qp_solves == 1
