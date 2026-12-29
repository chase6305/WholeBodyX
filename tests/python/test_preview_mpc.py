"""Alternative preview parameterizations against independently lifted QPs."""

from types import SimpleNamespace

import numpy as np
import pytest

from wholebodyx import (FeedforwardJointMPC, JointLimits, JointMPC, JointTrajectory,
                       MoveBlockingMPC, OSQPSolver, QPResult, QuadraticProgram, RobotState,
                       SmoothJointMPC, StoppingJointMPC)


PLANNERS = (SmoothJointMPC, MoveBlockingMPC, StoppingJointMPC, FeedforwardJointMPC)
LIMITS = JointLimits([-1., -2.], [1., 2.], [1., .7], [3., 2.])
STATE = RobotState([.92, -.4], [.12, -.2], 5.)


def reference_qp(planner, state, targets):
    """One velocity per interval, with explicit equality rows for holds."""
    n, dof = targets.shape
    eye = np.eye(n*dof)
    dynamics = np.kron(np.tri(n) * planner.dt, np.eye(dof))
    changes = eye.copy()
    changes[dof:] -= eye[:-dof]
    prior = np.zeros(n*dof)
    prior[:dof] = state.v
    q0 = np.tile(state.q, n)
    w = np.repeat([planner.tracking_weight]*(n-1) + [planner.terminal_weight], dof)
    h = dynamics.T @ np.diag(w) @ dynamics + planner.control_weight * eye
    g = dynamics.T @ (w * (q0 - targets.ravel()))
    if getattr(planner, "slew_weight", 0.):
        h += planner.slew_weight * (changes.T @ changes)
        g -= planner.slew_weight * changes.T @ prior
    if isinstance(planner, FeedforwardJointMPC):
        velocities = np.diff(targets, axis=0) / planner.dt
        g -= planner.control_weight * planner.feedforward_gain * np.vstack((velocities[0], velocities)).ravel()
    limits = planner.limits
    rows = [eye, dynamics]
    bound = np.tile(limits.velocity, n)
    lo = [-bound, np.tile(limits.lower, n) - q0]
    hi = [bound, np.tile(limits.upper, n) - q0]
    if limits.acceleration is not None:
        delta = planner.dt * np.tile(limits.acceleration, n)
        rows.append(changes)
        lo.append(prior - delta)
        hi.append(prior + delta)
    if isinstance(planner, StoppingJointMPC):
        rows.append(eye[-dof:])
        lo.append(np.zeros(dof))
        hi.append(np.zeros(dof))
    for i in set(range(1, n)) - set(np.cumsum(planner.block_lengths)):
        rows.append(changes[i*dof:(i+1)*dof])
        lo.append(np.zeros(dof))
        hi.append(np.zeros(dof))
    qp = QuadraticProgram(h, g, np.vstack(rows), np.concatenate(lo), np.concatenate(hi))
    result = OSQPSolver(eps_abs=1e-10, eps_rel=1e-10).solve(qp)
    assert result.success
    return result.x.reshape(n, dof)


@pytest.mark.parametrize("kind", PLANNERS)
@pytest.mark.parametrize("acceleration", [None, [3., 2.]])
@pytest.mark.parametrize("banded", [False, True])
def test_trajectory_matches_full_velocity_model(kind, acceleration, banded, monkeypatch):
    limits = JointLimits(LIMITS.lower, LIMITS.upper, LIMITS.velocity, acceleration)
    options = {"block_lengths": (2, 1, 4, 2)} if kind is MoveBlockingMPC else {}
    planner = kind(limits, horizon=9, dt=.09, **options)
    monkeypatch.setattr(planner, "_prefer_banded", lambda: banded)
    targets = np.column_stack((np.linspace(1.2, .8, 9), np.linspace(.3, -.9, 9)))
    answer = planner.solve_trajectory(STATE, targets)
    expected = reference_qp(planner, STATE, targets)
    assert answer.solver.success and answer.plan.stamp == STATE.stamp
    assert (answer.solver.detail == "banded preview") == banded
    assert answer.solver.x.size == len(planner.block_lengths) * 2
    np.testing.assert_allclose(answer.plan.velocities, expected, atol=2e-6)
    np.testing.assert_allclose(answer.plan.positions[1:],
                               STATE.q + planner.dt * np.cumsum(expected, axis=0), atol=2e-6)


@pytest.mark.parametrize("kind", PLANNERS)
def test_constant_and_repeated_goal_agree(kind):
    planner = kind(LIMITS)
    point = planner.solve(STATE, [.3, -.6])
    trajectory = planner.solve_trajectory(STATE, np.tile([.3, -.6], (planner.horizon, 1)))
    np.testing.assert_allclose(point.plan.velocities, trajectory.plan.velocities, atol=1e-6)
    assert planner.fixed_matrix_bytes > 0
    planner.reset()
    assert planner._last_plan is None
    with pytest.raises(ValueError):
        planner.solve(STATE, np.zeros((15, 2)))
    for invalid in (np.zeros((14, 2)), np.zeros((15, 1)), np.full((15, 2), np.nan)):
        with pytest.raises(ValueError):
            planner.solve_trajectory(STATE, invalid)


def test_smoothing_penalizes_change_from_measurement_even_at_one_step():
    state = RobotState([0.], [.3])
    planner = SmoothJointMPC(JointLimits([-2.], [2.], [1.]), horizon=1, slew_weight=1.)
    result = planner.solve(state, [0.])
    expected = .3 / (1. + .1 + 30.*.1**2)
    assert result.plan.velocities[0, 0] == pytest.approx(expected)
    with pytest.raises(ValueError):
        SmoothJointMPC(LIMITS, slew_weight=0.)


def test_stopping_plan_can_be_extended_at_rest():
    limits = JointLimits([-1.], [1.], [1.], [1.])
    state = RobotState([.95], [.2])
    moving = JointMPC(limits, horizon=2).solve(state, [1.5]).plan
    assert moving.velocities[-1, 0] > .1
    stop = StoppingJointMPC(limits, horizon=2).solve(state, [1.5]).plan
    np.testing.assert_allclose(stop.velocities[:, 0], [.1, 0.], atol=1e-7)
    assert stop.positions[-1, 0] <= 1.
    assert StoppingJointMPC(limits, horizon=1).solve(state, [0.]).plan is None


@pytest.mark.parametrize("blocks", [(), (3,), (1, 0, 3), (2., 2), (True, 3), (-2, 6)])
def test_reject_invalid_blocks(blocks):
    with pytest.raises(ValueError, match="block lengths"):
        MoveBlockingMPC(LIMITS, horizon=4, block_lengths=blocks)


def test_blocked_warm_start_uses_shifted_interval_velocities_at_block_starts():
    planner = MoveBlockingMPC(LIMITS, horizon=6, block_lengths=(1, 2, 3))
    first = planner.solve(STATE, [.4, -.8])
    assert first.plan is not None
    assert not first.solver.x.flags.writeable
    expected = first.plan.velocities[[1, 2, 4]].ravel()
    captured = []

    def solve(problem, warm_start):
        captured.append(warm_start)
        return QPResult("iteration_limit")

    planner.solver = SimpleNamespace(solve=solve)
    state = RobotState(first.plan.positions[1], first.plan.velocities[0], STATE.stamp + .1)
    result = planner.solve(state, [.4, -.8])
    assert result.plan is None and planner._last_plan is first.plan
    np.testing.assert_array_equal(captured[0], expected)


@pytest.mark.parametrize("kind", PLANNERS)
@pytest.mark.parametrize("failure", ["nan", "complex", "short", "box", "slew"])
def test_bad_solver_decisions_never_replace_last_plan(kind, failure):
    planner = kind(LIMITS)
    first = planner.solve(STATE, [.9, -.55])
    x = np.zeros(len(planner.block_lengths) * 2)
    if failure == "complex":
        x = x.astype(complex)
    elif failure == "short":
        x = x[:-1]
    else:
        x[0] = {"box": 5., "nan": np.nan, "slew": -.5}[failure]
    planner.solver = SimpleNamespace(solve=lambda *a, **kw: QPResult("solved", x, 7, 0.))
    bad = planner.solve(STATE, [.9, -.55])
    assert bad.plan is None and bad.solver.status == "error"
    assert bad.solver.iterations == 7 and planner._last_plan is first.plan


def test_nonzero_final_command_rejected_independently_of_solver():
    planner = StoppingJointMPC(LIMITS)
    x = np.zeros(2*planner.horizon)
    x[-1] = .02
    planner.solver = SimpleNamespace(solve=lambda *a, **kw: QPResult("solved", x, 7, 0.))
    result = planner.solve(RobotState([0., 0.], [0., 0.]), [0., 0.])
    assert result.plan is None and "terminal" in result.solver.detail


def test_first_knot_is_checked_even_for_an_out_of_box_measured_position():
    planner = MoveBlockingMPC(JointLimits([-1.], [1.], [1.]), horizon=4, block_lengths=[4])
    # The final knot could be in the box, but knot 1 cannot get there.
    assert planner.solve(RobotState([1.2], [0.]), [0.]).plan is None


def test_default_blocks_keep_a_fine_prefix_and_cover_odd_horizons():
    for horizon, expected in ((1, (1,)), (4, (1, 1, 1, 1)), (8, (1, 1, 1, 3, 2))):
        planner = MoveBlockingMPC(LIMITS, horizon=horizon)
        assert planner.block_lengths == expected
        assert planner.formulate(STATE, STATE.q).gradient.size == len(expected) * 2
    with pytest.raises(ValueError, match="block lengths"):
        MoveBlockingMPC(LIMITS, block_lengths=3)


def test_stopping_residual_is_zeroed_before_checking_physical_slew():
    limits = JointLimits([-1.], [1.], [1.], [1.])
    state = RobotState([0.], [0.])
    planner = StoppingJointMPC(limits, horizon=3)
    x = np.array([.1, .1, 8e-7])
    planner.solver = SimpleNamespace(solve=lambda *a, **kw: QPResult("solved", x, 7, 0.))
    result = planner.solve(state, [0.])
    assert result.solver.x[-1] == result.plan.velocities[-1, 0] == 0.
    assert x[-1] == 8e-7
    x[1] += 1.5e-6
    assert planner.solve(state, [0.]).plan is None
    assert planner._last_plan is result.plan


@pytest.mark.parametrize("kind", PLANNERS)
def test_complex_goals_are_rejected_before_lossy_conversion(kind):
    planner = kind(LIMITS)
    with pytest.raises(ValueError, match="real"):
        planner.solve(STATE, np.zeros(2, dtype=complex))
    with pytest.raises(ValueError, match="real"):
        planner.solve_trajectory(STATE, np.zeros((15, 2), dtype=complex))


@pytest.mark.parametrize("kind", PLANNERS)
def test_trajectory_samples_at_absolute_future_knots_and_snapshots_reused_buffer(kind):
    buffer = np.empty(2)
    visits = []

    def position(stamp):
        visits.append(stamp)
        buffer[:] = (stamp / 10., -stamp / 20.)
        return buffer

    planner = kind(LIMITS, horizon=5, dt=.07)
    callback = JointTrajectory(position)
    problem = planner.formulate_trajectory(STATE, callback)
    future = STATE.stamp + np.arange(1, 6) * .07
    expected = planner.formulate_trajectory(STATE, np.c_[future / 10., -future / 20.])
    np.testing.assert_allclose(problem.gradient, expected.gradient, atol=1e-12)
    np.testing.assert_allclose(visits, np.r_[STATE.stamp, future] if kind is FeedforwardJointMPC else future)
    assert not callback.sample(STATE.stamp).flags.writeable


def test_zero_cost_motion_is_exact_when_reference_secants_are_feasible():
    planner = FeedforwardJointMPC(JointLimits([-2.], [2.], [1.], [2.]), horizon=6, dt=.1)
    state = RobotState([0.], [0.], 2.)
    trajectory = JointTrajectory(lambda t: [.5 * (t - 2.)**2])
    reply = planner.solve_trajectory(state, trajectory)
    np.testing.assert_allclose(reply.plan.velocities[:, 0], .05 + np.arange(6)*.1, atol=1e-7)
    np.testing.assert_allclose(reply.plan.positions[:, 0], .5 * (np.arange(7)*.1)**2, atol=1e-7)


def test_one_interval_feedforward_requires_a_current_reference_sample():
    planner = FeedforwardJointMPC(JointLimits([-1.], [1.], [1.]), horizon=1)
    state = RobotState([0.], [0.])
    reply = planner.solve_trajectory(state, JointTrajectory(lambda t: [.5*t]))
    np.testing.assert_allclose(reply.plan.velocities, [[.5]], atol=1e-7)
    point = planner.solve(state, [.05])
    future_only = planner.solve_trajectory(state, [[.05]])
    np.testing.assert_allclose(future_only.plan.velocities, point.plan.velocities, atol=1e-7)
    assert point.plan.velocities[0, 0] < .5


def test_trajectory_invalid_shape_clock_and_complex_samples_fail_before_solve():
    with pytest.raises(TypeError, match="callable"):
        JointTrajectory(None)
    for stamp in [np.nan, np.inf, -.1]:
        with pytest.raises(ValueError, match="stamp"):
            JointTrajectory(lambda t: [0.]).sample(stamp)
    planner = SmoothJointMPC(LIMITS)
    for bad in ([1.], [1., 2j], [1., np.inf], [[1., 2.]]):
        with pytest.raises(ValueError):
            planner.solve_trajectory(STATE, JointTrajectory(lambda t: bad))
    assert planner._last_plan is None


@pytest.mark.parametrize("kind", PLANNERS)
def test_banded_solver_returns_original_block_velocities(kind, monkeypatch):
    planner = kind(LIMITS, horizon=10, dt=.02)
    monkeypatch.setattr(planner, "_prefer_banded", lambda: True)
    initial_bytes = planner.fixed_matrix_bytes
    targets = np.linspace([.93, -.35], [.65, -.7], planner.horizon)
    result = planner.solve_trajectory(STATE, targets)
    assert result.solver.success and result.solver.detail == "banded preview"
    assert planner.fixed_matrix_bytes > initial_bytes
    expected = reference_qp(planner, STATE, targets)
    np.testing.assert_allclose(result.plan.velocities, expected, atol=2e-6)
    repeated = np.repeat(result.solver.x.reshape(-1, 2), planner.block_lengths, axis=0)
    np.testing.assert_array_equal(repeated, result.plan.velocities)
    problem = planner.formulate_trajectory(STATE, targets)
    values = problem.constraint @ result.solver.x
    assert np.all(values >= problem.lower - 1e-6) and np.all(values <= problem.upper + 1e-6)


def test_explicit_solver_and_solve_hooks_only_see_public_velocity_formulation(monkeypatch):
    for solver in (None, OSQPSolver()):
        planner = SmoothJointMPC(LIMITS, dt=.02, solver=solver)
        monkeypatch.setattr(planner, "_prefer_banded", lambda: True)
        public = planner.formulate(STATE, [.8, -.2])
        captured = []

        def fail(qp, warm_start):
            captured.append(qp)
            return QPResult("iteration_limit")

        monkeypatch.setattr(planner.solver, "solve", fail)
        result = planner.solve(STATE, [.8, -.2])
        assert result.plan is None and result.solver.status == "iteration_limit"
        assert len(captured) == 1 and planner._banded is None
        np.testing.assert_array_equal(captured[0].gradient, public.gradient)
        np.testing.assert_array_equal(captured[0].constraint.toarray(), public.constraint.toarray())


def test_banded_failure_retries_original_model_and_counts_both_attempts(monkeypatch):
    planner = MoveBlockingMPC(LIMITS, dt=.02)
    monkeypatch.setattr(planner, "_prefer_banded", lambda: True)
    monkeypatch.setattr(planner, "_solve_banded", lambda *args: QPResult("iteration_limit", iterations=37))
    result = planner.solve(STATE, [.8, -.2])
    assert result.plan is not None and result.solver.iterations > 37
    np.testing.assert_allclose(result.plan.velocities,
                               reference_qp(planner, STATE, np.tile([.8, -.2], (15, 1))), atol=2e-6)


def test_banded_retry_handles_a_single_free_command():
    planner = StoppingJointMPC(JointLimits([-1.], [1.], [.5], [2.]), horizon=2, dt=.04)
    state = RobotState([-.925], [.016])
    qp = planner.formulate(state, [.92])
    result = planner._solve_banded(qp, None)
    assert result.success and not result.x.flags.writeable
    np.testing.assert_allclose(result.x, [.08, 0.], atol=1e-8)


@pytest.mark.parametrize("kind", PLANNERS)
def test_long_horizon_mixed_active_and_free_joints_reuse_fixed_structure(kind):
    options = {"block_lengths": (1, 2)*20} if kind is MoveBlockingMPC else {}
    planner = kind(LIMITS, horizon=60, dt=.02, **options)
    state = RobotState([.9, 0.], [0., 0.])
    for goal in ([.9, 0.], [1.3, 0.], [-.7, -.3]):
        reply = planner.solve(state, goal)
        assert reply.solver.detail == "banded preview"
        if goal[0] == .9:
            assert reply.solver.iterations == 0
            initial = planner.fixed_matrix_bytes
        else:
            assert reply.solver.iterations > 0
            assert planner.fixed_matrix_bytes == initial
        if goal[1] == 0.:
            np.testing.assert_array_equal(reply.plan.velocities[:, 1], 0.)
        values = reply.plan.velocities
        assert np.max(np.abs(values) - LIMITS.velocity) <= 1e-7
        assert np.max(np.abs(np.diff(np.vstack((state.v, values)), axis=0))
                      - planner.dt*LIMITS.acceleration) <= 1e-7
        assert np.max(reply.plan.positions - LIMITS.upper) <= 1e-7
        state = RobotState(reply.plan.positions[1], values[0], state.stamp + planner.dt)


def test_banded_certificate_checks_original_velocity_model_and_dual_signs():
    planner = MoveBlockingMPC(LIMITS, horizon=7, block_lengths=(3, 2, 2))
    state = RobotState([0., 0.], [0., 0.])
    qp = planner.formulate(state, [0., 0.])
    assert planner._solve_banded(qp, None).success
    model = planner._banded
    dual = np.zeros((2 * len(model.scale), 2))
    # A feasible command can still be suboptimal.
    assert np.isinf(model._violations(qp, np.full_like(qp.gradient, .001), dual)).all()
    # Equal upper/lower multipliers cancel in stationarity, but both
    # constraints are slack at the origin.
    dual[:, 1] = .01
    np.testing.assert_array_equal(model._violations(qp, np.zeros_like(qp.gradient), dual), [0., np.inf])
    dual[:, 1] = -1e-12
    np.testing.assert_array_equal(model._violations(qp, np.zeros_like(qp.gradient), dual), [0., np.inf])


@pytest.mark.parametrize("margin", [1e-8, 1e-10, 1e-12])
def test_reversing_at_the_braking_boundary_preserves_other_joints(margin):
    limits = JointLimits([-1.]*3, [1.]*3, [4.]*3, [24.]*3)
    planner = FeedforwardJointMPC(limits, horizon=15, dt=.02)
    # The two moving joints can only just brake before a position limit.
    # Keep an unconstrained joint between them in the packed solve.
    direction = np.array([1., 0., -1.])
    minimum = np.maximum(-4., 2.5 - .48*np.arange(1, 16))
    brake = np.maximum(0., minimum)
    q = 1. - .02*brake.sum() - margin
    state = RobotState(q*direction, 2.5*direction)
    qp = planner.formulate(state, -direction)
    expected = np.outer(minimum, direction).ravel()
    # At the componentwise minimum, the gradient points out of the
    # feasible descent cone. Convexity makes this the exact solution.
    assert np.all((qp.hessian @ expected + qp.gradient).reshape(-1, 3) * direction >= 0.)
    result = planner._solve_banded(qp, np.outer(brake, direction).ravel())
    assert result.success and result.violation < 1e-8
    np.testing.assert_allclose(result.x, expected, atol=1e-8, rtol=0.)


def test_recovery_only_recomputes_uncertified_joints(monkeypatch):
    planner = FeedforwardJointMPC(LIMITS, horizon=12, dt=.02)
    qp = planner.formulate(STATE, [-1., 1.])
    assert planner._solve_banded(qp, None).success
    model = planner._banded
    solve = model._constrained
    calls = []

    def corrupt_one(solution, dual, active, *args, retry):
        steps, pending = solve(solution, dual, active, *args, retry=retry)
        calls.append((active.tolist(), steps))
        if not retry:
            dual[0, 1] = -1.
        return steps, pending

    monkeypatch.setattr(model, "_constrained", corrupt_one)
    result = planner._solve_banded(qp, None)
    assert result.success and [indices for indices, _ in calls] == [[0, 1], [1]]
    assert result.iterations == sum(steps for _, steps in calls)


def test_overridden_problem_does_not_reuse_banded_factors(monkeypatch):
    planner = SmoothJointMPC(LIMITS, horizon=45)
    state = RobotState([0., 0.], [0., 0.])
    assert planner.solve(state, [0., 0.]).solver.detail == "banded preview"
    v = np.full(90, .02)
    identity = np.eye(len(v))
    changed = QuadraticProgram(identity, -v, identity, -v, v)
    monkeypatch.setattr(planner, "formulate", lambda *_: changed)
    result = planner.solve(state, [0., 0.])
    assert result.solver.success and result.solver.detail != "banded preview"
    np.testing.assert_allclose(result.solver.x, v, atol=1e-7)


@pytest.mark.parametrize("kind", PLANNERS)
def test_common_objective_scale_preserves_constrained_preview(kind):
    state = RobotState([-.6, .4], [.04, 0.])
    plans = []
    for scale in (1., 1e-12, 1e8):
        options = {"slew_weight": scale} if kind is SmoothJointMPC else {}
        planner = kind(LIMITS, horizon=45, dt=.02, tracking_weight=10.*scale,
                       control_weight=.1*scale, terminal_weight=30.*scale, **options)
        out = planner.solve(state, [.15, .37])
        assert out.solver.success
        plans.append(out.plan.velocities)
    for velocities in plans[1:]:
        np.testing.assert_allclose(velocities, plans[0], atol=1e-7)


def test_infeasible_long_preview_keeps_last_plan_and_reports_failure():
    planner = StoppingJointMPC(LIMITS, horizon=45, dt=.02)
    last = planner.solve(STATE, [0., 0.]).plan
    assert last is not None
    bad = planner.solve(RobotState([1., 0.], [1., 0.]), [0., 0.])
    assert not bad.solver.success and bad.plan is None
    assert planner._last_plan is last


@pytest.mark.parametrize("kind", [SmoothJointMPC, FeedforwardJointMPC])
def test_nearly_fixed_velocity_recovers_from_stale_opposite_motion(kind):
    planner = kind(JointLimits([-1.], [.72], [.8], [.01]), horizon=90, dt=.01)
    state = RobotState([0.], [.8])
    # Every step at the speed limit reaches the position bound exactly.
    reference = JointTrajectory(lambda t: [1. + .8*t])
    problem = planner.formulate_trajectory(state, reference)
    for warm in (None, np.full(90, -.8)):
        result = planner._solve_banded(problem, warm)
        assert result.success
        np.testing.assert_allclose(result.x, .8, atol=1e-8)


@pytest.mark.parametrize("kind", PLANNERS)
def test_current_plus_future_array_matches_timed_samples_without_guessing_first_slope(kind):
    planner = kind(LIMITS, horizon=7, dt=.05)
    path = JointTrajectory(lambda t: [.8 + .01*t, -.6 + .003*t*t])
    positions = np.array([path.sample(STATE.stamp + i*.05) for i in range(8)])
    positions[0] += [.03, -.1]
    timed = JointTrajectory(lambda t: positions[round((t - STATE.stamp)/.05)])
    expected = planner.formulate_trajectory(STATE, timed)
    numeric = planner.formulate_trajectory(STATE, positions)
    np.testing.assert_array_equal(numeric.gradient, expected.gradient)
    future_only = planner.formulate_trajectory(STATE, positions[1:])
    if kind is FeedforwardJointMPC:
        assert not np.array_equal(numeric.gradient[:2], future_only.gradient[:2])
    else:
        np.testing.assert_array_equal(numeric.gradient, future_only.gradient)


@pytest.mark.parametrize("gain", [0., .25, .5, 1.])
def test_feedforward_gain_blends_velocity_costs_without_changing_constraints(gain):
    kwargs = dict(horizon=8, dt=.08)
    planner = FeedforwardJointMPC(LIMITS, **kwargs, feedforward_gain=gain)
    assert planner.feedforward_gain == gain
    with pytest.raises(AttributeError):
        planner.feedforward_gain = 2.
    st = RobotState([.1, -.2], [0., .2])
    knots = np.linspace(st.q, [.2, -.45], 9)**2
    full = FeedforwardJointMPC(LIMITS, **kwargs)
    no_velocity = MoveBlockingMPC(LIMITS, **kwargs, block_lengths=(1,)*8)
    for targets in (knots, knots[1:]):
        bare = no_velocity.formulate_trajectory(st, targets)
        ref = full.formulate_trajectory(st, targets)
        qp = planner.formulate_trajectory(st, targets)
        np.testing.assert_allclose(qp.gradient, (1. - gain)*bare.gradient + gain*ref.gradient)
        np.testing.assert_array_equal(qp.hessian.toarray(), bare.hessian.toarray())
        np.testing.assert_array_equal(qp.constraint.toarray(), bare.constraint.toarray())
        np.testing.assert_array_equal(qp.lower, bare.lower)
        np.testing.assert_array_equal(qp.upper, bare.upper)
    result = planner.solve_trajectory(st, knots[1:])
    np.testing.assert_allclose(result.plan.velocities, reference_qp(planner, st, knots[1:]), atol=2e-6)
    np.testing.assert_array_equal(planner.formulate(st, knots[0]).gradient,
                                  no_velocity.formulate(st, knots[0]).gradient)


def test_zero_feedforward_gain_skips_sampling_the_current_target():
    planner = FeedforwardJointMPC(LIMITS, horizon=2, dt=.05, feedforward_gain=0.)
    visits = []
    path = JointTrajectory(lambda t: visits.append(t) or [.3, -.2])
    assert planner.solve_trajectory(STATE, path).solver.success
    assert visits == [STATE.stamp + .05, STATE.stamp + .1]


@pytest.mark.parametrize("gain", [-.01, 1.01, np.nan, np.inf, True, np.bool_(False), "0.2", 1j, [.2], None])
def test_feedforward_gain_rejects_invalid_values(gain):
    with pytest.raises(ValueError, match="feedforward_gain"):
        FeedforwardJointMPC(LIMITS, feedforward_gain=gain)


@pytest.mark.parametrize("gain", [0., .35, 1.])
@pytest.mark.parametrize("banded", [False, True])
def test_feedforward_and_slew_cost_match_lifted_velocity_qp(gain, banded, monkeypatch):
    planner = FeedforwardJointMPC(LIMITS, horizon=10, dt=.05, feedforward_gain=gain, slew_weight=.4)
    assert planner.slew_weight == .4
    monkeypatch.setattr(planner, "_prefer_banded", lambda: banded)
    targets = np.linspace([.91, -.4], [.55, -.18], planner.horizon)
    targets[::2] += [.005, -.005]
    result = planner.solve_trajectory(STATE, targets)
    expected = reference_qp(planner, STATE, targets)
    np.testing.assert_allclose(result.plan.velocities, expected, atol=2e-6)
    if gain == 0.:
        smooth = SmoothJointMPC(LIMITS, horizon=10, dt=.05, slew_weight=.4)
        np.testing.assert_allclose(smooth.solve_trajectory(STATE, targets).plan.velocities,
                                   result.plan.velocities, atol=2e-6)


@pytest.mark.parametrize("slew", [-.01, np.inf, np.nan, True, None, 1j])
def test_invalid_optional_feedforward_slew_weight(slew):
    with pytest.raises(ValueError, match="slew weight"):
        FeedforwardJointMPC(LIMITS, slew_weight=slew)
