"""Optional capture-point inset at each future CoM knot."""

import numpy as np
import pytest

from wholebodyx import OSQPSolver
from wholebodyx.centroidal import CoMPlan, CoMPreviewMPC
from wholebodyx._preview_qp import _PreviewCoordinates

SUPPORT = np.array([[-.12, -.09], [.12, -.09], [.12, .09], [-.12, .09]])


@pytest.mark.parametrize("value", [-.01, np.nan, np.inf, True, "0.01", [0.]])
def test_capture_reserve_requires_nonnegative_finite_distance(value):
    with pytest.raises(ValueError, match="capture reserve"):
        CoMPreviewMPC(SUPPORT, .8, capture_reserve=value)


def test_capture_check_includes_first_prediction_but_excludes_initial_state():
    original = CoMPreviewMPC(SUPPORT, .8)
    inset = CoMPreviewMPC(SUPPORT, .8, capture_reserve=.01)
    with pytest.raises(AttributeError):
        inset.capture_reserve = 0.

    def coasting(p, v):
        t = np.arange(21)*.1
        states = np.zeros((21, 3, 2))
        states[:, 0, 0] = p + v*t - .01*t*t
        states[:, 1, 0] = v - .02*t
        states[:, 2, 0] = -.02
        return CoMPlan(states, np.zeros((20, 2)), 0., .1, .8, 9.81)

    # Terminal point, ZMP and all velocity/acceleration controls are feasible.
    plan = coasting(.107, -.002)
    assert original.validate_plan(plan) == 0.
    capture = plan.states[:, 0, 0] + np.sqrt(.8/9.81) * plan.states[:, 1, 0]
    assert capture[1] > .105 > capture[2]
    assert inset.validate_plan(plan) == pytest.approx(capture[1] - .105)
    assert inset.validate_plan(coasting(.1065, -.004)) == 0.


@pytest.mark.parametrize("n", [8, 20, 45])
def test_capture_rows_match_independent_rollout(n, monkeypatch):
    theta = np.arange(5)*2*np.pi/5 + .23
    support = np.column_stack((.14*np.cos(theta), .12*np.sin(theta)))
    mpc = CoMPreviewMPC(support, .82, horizon=n, dt=.08, capture_reserve=.004)
    captured = []
    build = mpc.problem.problem

    def record(*args):
        problem = build(*args)
        captured.append(problem)
        return problem

    monkeypatch.setattr(mpc.problem, "problem", record)
    initial = np.array([[.003, -.004], [-.002, .001], [.001, .002]])
    mpc.plan(*initial, np.zeros((n, 2)))
    problem, = captured
    assert len(problem.upper) == (10 + 5*5)*n
    assert np.isneginf(problem.lower[-5*n:]).all()
    np.testing.assert_array_equal(mpc.zmp_map, np.kron(mpc.z_control, mpc.normals))
    rng = np.random.default_rng(n)
    jerks = rng.normal(size=(n, 2))
    residuals = []
    p, v, a = initial
    dt = mpc.dt
    for j in jerks:
        p, v, a = (p + dt*v + dt**2*a/2 + dt**3*j/6,
                   v + dt*a + dt**2*j/2, a + dt*j)
        capture = p + np.sqrt(.82/9.81)*v
        residuals.append(mpc.normals @ capture - mpc.offsets + .004)
    actual = problem.constraint[-5*n:] @ jerks.ravel() - problem.upper[-5*n:]
    np.testing.assert_allclose(actual.reshape(n, 5), residuals, atol=1e-13)


def test_banded_capture_rows_match_dense_solve():
    planner = CoMPreviewMPC(SUPPORT, .8, horizon=60, capture_reserve=.005)
    model = _PreviewCoordinates(planner)
    rng = np.random.default_rng(42)
    weights = rng.uniform(.01, 2., len(planner.problem._constraint))
    rhs = rng.normal(size=120)
    expected = np.linalg.solve(model.normal_matrix(weights), rhs)
    np.testing.assert_allclose(model.band.factor(weights)(rhs), expected, atol=1e-8)


@pytest.mark.parametrize("n", [8, 20, 60])
def test_reserved_capture_points_allow_reversal_after_saturation(n):
    from check_com_replans import replay

    row = replay(n, "outside", .01, 25, capture_reserve=.005)
    assert row["replans"] == 25 and row["failure"] is None
    assert row["min_predicted_capture_clearance"] >= .005 - 1e-10
    assert row["max_violation"] <= 1e-10
    assert row["max_acceleration_jump"] <= 1e-12
    assert row["osqp_calls"] == 0


def test_reserved_preview_uses_the_same_rows_in_osqp():
    targets = np.tile([.13, .105], (20, 1))
    initial = np.zeros((3, 2))
    fast = CoMPreviewMPC(SUPPORT, .8, capture_reserve=.005)
    backend = CoMPreviewMPC(SUPPORT, .8, capture_reserve=.005, unconstrained_fast_path=False)
    backend.solver = OSQPSolver(eps_abs=1e-9, eps_rel=1e-9, max_iter=50000)
    a = fast.plan(*initial, targets)
    b = backend.plan(*initial, targets)
    assert backend._qp_solves == fast._interior_solves == 1
    assert fast.validate_plan(b) <= 1e-6
    np.testing.assert_allclose(a.states, b.states, atol=2e-5)


def test_rotated_support_recovery_keeps_original_certificate(monkeypatch):
    from wholebodyx import _preview_qp

    # Snapshot from a direction change at a rotated rectangular support.
    u, v = [.1303504510187004, .07422102073685988], [-.03475405362214936, .14591831878427317]
    support = np.array([u, v, np.negative(u), np.negative(v)])
    initial = [[.06263190920423121, .08882256476941318],
               [-.19028574449260321, .09911729245451191],
               [-.22952340550473652, .028319758021465836]]
    target = [-.09834767770668018, .13248673250443974]
    planner = CoMPreviewMPC(support, .55, dt=.05, horizon=32, capture_reserve=.005)
    attempts = []
    original = _preview_qp._predict_correct

    def solve(*args, **kwargs):
        attempts.append(kwargs.get("damping"))
        if len(attempts) <= 2:
            return None  # Exercise the retry even on a different BLAS.
        return original(*args, **kwargs)

    monkeypatch.setattr(_preview_qp, "_predict_correct", solve)
    plan = planner.plan(*initial, np.tile(target, (32, 1)))
    assert attempts[:3] == [1e-12, None, 0.]
    assert planner._interior_solves == 1 and planner._qp_solves == 0
    assert planner.validate_plan(plan) <= 1e-10


def test_short_triangular_support_near_acceleration_limit():
    # A short preview from a switching trajectory. The initial lateral
    # acceleration is almost at its lower bound.
    support = [[-.12647898736736765, -.06451327059525166],
               [.13307715770456832, -.055370577586431304],
               [-.0065981703372006775, .11988384818168302]]
    planner = CoMPreviewMPC(support, .55, horizon=20, dt=.05, capture_reserve=.001)
    plan = planner.plan([-.027793344561120308, -.007680108299815206],
                        [-.1944755896025127, .009848978530534337],
                        [-.06831029545095002, -.5999999999966704],
                        np.tile([-.00888622181758994, .07664661700170242], (20, 1)))
    assert planner._interior_solves == 1
    assert planner.validate_plan(plan) <= 1e-10


def test_long_preview_reverses_from_near_capture_boundary():
    # At this reversal the large active multipliers can overwhelm the
    # positive definite cost before the original QP certificate passes.
    u = [-.024559954145919206, .14797570291216847]
    v = [-.13517988763482436, -.06501075279548961]
    support = np.array([u, v, np.negative(u), np.negative(v)])
    planner = CoMPreviewMPC(support, 1.1, horizon=100, capture_reserve=.001)
    goal = [-.06613408250675731, -.16741052276063598]
    plan = planner.plan([.03615133346081189, .10968200526419225],
                        [6.760473055146922e-7, 1.8970512029054541e-6],
                        [-1.7968927123619265e-6, -5.830376612071809e-6],
                        np.tile(goal, (100, 1)))
    assert planner._interior_solves == 1 and planner._qp_solves == 0
    assert planner.validate_plan(plan) <= 1e-10


def test_damping_priority_only_changes_on_cold_start_near_capture_face():
    from wholebodyx._preview_qp import _trials

    planner = CoMPreviewMPC(SUPPORT, .8, capture_reserve=.005)
    model = _PreviewCoordinates(planner)
    initial = np.zeros((3, 2))

    def order():
        return [kw.get("damping") for _, _, kw in _trials(planner, initial, 0., model)
                if "band" in kw]

    assert order() == [None, 0., 1e-12, 1e-13]
    # The position alone is clear of the face. Outward velocity puts
    # the capture point just inside the additional inset.
    initial[:, 0] = [.1, .03, 0.]
    assert order() == [1e-12, None, 0., 1e-13]
    planner.plan(*initial, np.zeros((20, 2)))
    assert order() == [None, 0., 1e-12, 1e-13]
    planner.reset()
    assert order() == [1e-12, None, 0., 1e-13]


def test_replans_keep_undamped_recovery_at_narrow_faces():
    from check_com_capture import replay

    # This switch near the lateral acceleration limit loses feasibility
    # numerically if the undamped, reduced-padding attempt is dropped.
    result = replay(20, 4, .05, .8, .01, 1182, 200)
    assert result["completed"] == 200
    assert result["backend"] == 0
    assert result["max_violation"] <= 1e-10
