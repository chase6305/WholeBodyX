"""Independent optima and fallback checks for constrained CoM previews."""

import numpy as np
import pytest

from wholebodyx import OSQPSolver
from wholebodyx.centroidal import CoMPreviewMPC

SUPPORT = np.array([[-.12, -.09], [.12, -.09], [.12, .09], [-.12, .09]])


@pytest.mark.parametrize("n", [20, 60, 100])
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


def test_multiplier_refinement_preserves_primal_and_rechecks_dual_sign():
    from wholebodyx._preview_qp import _certified
    from wholebodyx.qp import QuadraticProgram

    def problem(gradient):
        return QuadraticProgram(np.eye(1), np.array([gradient]), np.eye(1),
                                np.array([-1.]), np.array([1.]))

    at_upper = np.ones(1)
    dual = np.array([1.000001, 0.])
    assert not _certified(problem(-2.), at_upper, dual)
    assert _certified(problem(-2.), at_upper, dual, refine=True)
    # A negative upper-bound multiplier would cancel the residual here.
    assert not _certified(problem(0.), at_upper, dual, refine=True)
    assert not _certified(problem(-2.), np.nextafter(at_upper, np.inf), dual, refine=True)
    np.testing.assert_array_equal(at_upper, [1.])
    np.testing.assert_array_equal(dual, [1.000001, 0.])
