"""Reachable rest intervals, minimum effort and fixed-goal integration."""

import numpy as np
import pytest

from wholebodyx import (JointLimits, JointOrder, OSQPSolver, QuadraticProgram,
                       ReachabilityJointMPC, ReorderedPlanner, RobotState)


LIMITS = JointLimits([-1., -2.], [1., 1.], [1., 2.], [4., 10.])
START = RobotState([0., 0.], [0., 0.], 4.)


def test_earliest_common_rest_and_minimum_effort():
    planner = ReachabilityJointMPC(LIMITS)
    # With four moving intervals the first joint covers at most .24 rad.
    # The fifth raises capacity to .34. The slower joint can move uniformly.
    expected = np.zeros((15, 2))
    expected[:5, 0] = [.4, .8, .8, .8, .4]
    expected[:5, 1] = .2
    for _ in range(2):
        outcome = planner.solve(START, [.32, .1])
        assert outcome.solver.success and not outcome.solver.x.flags.writeable
        np.testing.assert_allclose(outcome.solver.x, expected.ravel(), atol=1e-14)
        np.testing.assert_array_equal(outcome.plan.velocities[5:], 0.)
        np.testing.assert_allclose(outcome.plan.positions[5], [.32, .1])
        assert outcome.plan.stamp == START.stamp and outcome.solver.violation < 1e-12
        planner.reset()


def test_endpoint_projection_includes_position_limits_and_finite_time():
    limits = JointLimits([-.2, -1.], [1., 1.], [1., 1.], [4., 4.])
    plan = ReachabilityJointMPC(limits, horizon=5).solve(START, [-8., 8.]).plan
    np.testing.assert_allclose(plan.positions[-1], [-.2, .24])
    np.testing.assert_allclose(plan.velocities[:, 0], [-.4, -.6, -.6, -.4, 0.])
    np.testing.assert_allclose(plan.velocities[:, 1], [.4, .8, .8, .4, 0.])


def test_exact_braking_at_a_limit_does_not_cost_an_extra_interval():
    # Subtracting the rounded positions makes the requested travel slightly
    # larger than the four-interval braking distance.
    dt, d = .02, .0616291501533112
    q = 2.5368387
    upper = q + dt * 6 * d
    limits = JointLimits([-1.], [upper], [.301], [d / dt])
    planner = ReachabilityJointMPC(limits, horizon=8, dt=dt)
    plan = planner.solve(RobotState([q], [4*d]), [upper]).plan
    np.testing.assert_allclose(plan.velocities[:3, 0], d * np.arange(3, 0, -1))
    np.testing.assert_array_equal(plan.velocities[3:], 0.)


def test_long_saturated_plan_can_be_replanned_at_the_position_limit():
    limits = JointLimits([-1.125], [1.125], [.1], [1.])
    planner = ReachabilityJointMPC(limits, dt=.1, horizon=231)
    plan = planner.solve(RobotState([-1.125], [0.]), [1.125]).plan
    np.testing.assert_allclose(plan.velocities[:225], .1)
    stopped = RobotState(plan.positions[225], plan.velocities[224], 22.5)
    result = planner.solve(stopped, [1.125])
    assert result.solver.success
    np.testing.assert_allclose(result.plan.velocities, 0., atol=1e-12)


def test_replanning_at_a_braking_boundary_preserves_other_axes_cruise_speed():
    limits = JointLimits([-2., -2.], [2., 2.], [.8, .6], [.75, 1.])
    planner = ReachabilityJointMPC(limits, horizon=100, dt=.1)
    start = RobotState([-.7, .1], [0., 0.])
    goal = np.array([2., .45])
    plan = planner.solve(start, goal).plan
    for k in (2, 12, 25, 36, 41):
        state = RobotState(plan.positions[k], plan.velocities[k-1], k * planner.dt)
        next_plan = planner.solve(state, goal).plan
        np.testing.assert_allclose(next_plan.velocities[:-k], plan.velocities[k:], atol=1e-12)


def test_opposite_initial_motion_may_require_a_reversal():
    state = RobotState([.94], [.4])
    limits = JointLimits([-1.], [1.], [1.], [1.])
    result = ReachabilityJointMPC(limits, horizon=12).solve(state, [.90])
    v = result.plan.velocities[:, 0]
    np.testing.assert_allclose(v[:4], [.3, .2, .1, 0.], atol=1e-14)
    assert np.min(v) < 0. and v[-1] == 0.
    assert result.plan.positions.max() == pytest.approx(1.)
    assert result.plan.positions[-1, 0] == pytest.approx(.90)


@pytest.mark.parametrize("acceleration", [None, [2.]])
def test_initial_position_must_return_inside_the_box_at_the_first_knot(acceleration):
    limits = JointLimits([-1.], [1.], [.8], acceleration)
    planner = ReachabilityJointMPC(limits, horizon=12)
    result = planner.solve(RobotState([1.04], [-.4]), [1.])
    assert result.plan.positions[1, 0] <= 1.
    assert result.plan.positions[-1, 0] == pytest.approx(1.)
    failed = planner.solve(RobotState([1.09], [-.8]), [.5])
    assert failed.plan is None and failed.solver.status == "infeasible"


@pytest.mark.parametrize("q, v, horizon", [(.95, .4, 30), (0., .4, 3), (0., 1.2, 30)])
def test_cannot_brake_before_limit_or_within_horizon(q, v, horizon):
    planner = ReachabilityJointMPC(JointLimits([-1.], [1.], [1.], [1.]), horizon)
    outcome = planner.solve(RobotState([q], [v]), [-.9])
    assert outcome.plan is None and outcome.solver.status == "infeasible"


def test_one_step_always_requires_immediate_rest():
    planner = ReachabilityJointMPC(LIMITS, horizon=1)
    np.testing.assert_array_equal(planner.solve(START, [.2, .5]).plan.velocities, [[0., 0.]])
    assert planner.solve(RobotState(START.q, [.5, 0.]), [0., 0.]).plan is None


def test_no_slew_limits_and_large_speed_range_preserve_small_goal():
    limits = JointLimits([-1.], [1.], [1e16])
    result = ReachabilityJointMPC(limits).solve(RobotState([0.], [1.]), [1e-10])
    assert result.plan.velocities[0, 0] == pytest.approx(1e-9, abs=1e-20)
    np.testing.assert_array_equal(result.plan.velocities[1:], 0.)


def _full_qp(state, goal, k, dt):
    """Explicit acceleration, position, velocity and rest constraints."""
    n = goal.size
    eye = np.eye(n*k)
    change = eye - np.eye(n*k, k=-n)
    prior = np.r_[state.v, np.zeros((k-1)*n)]
    pos = np.kron(np.tri(k) * dt, np.eye(n))
    rows = np.vstack([eye, change, pos, eye[-n:], pos[-n:]])
    slew = np.tile(dt * LIMITS.acceleration, k)
    speed = np.tile(LIMITS.velocity, k)
    equal = np.r_[np.zeros(n), goal - state.q]
    lo = np.r_[-speed, prior-slew, np.tile(LIMITS.lower-state.q, k), equal]
    hi = np.r_[speed, prior+slew, np.tile(LIMITS.upper-state.q, k), equal]
    qp = QuadraticProgram(eye, np.zeros(n*k), rows, lo, hi)
    return OSQPSolver(eps_abs=1e-10, eps_rel=1e-10).solve(qp)


def test_minimum_time_and_effort_match_uncondensed_independent_constraints():
    state = RobotState([.93, -.4], [.52, -.8])
    planner = ReachabilityJointMPC(LIMITS, horizon=20)
    for goal in ([.6, -.2], [-1., .9], [1., -.75], [.94, -1.1]):
        plan = planner.solve(state, goal).plan
        k = np.flatnonzero(np.any(plan.velocities != 0., axis=1))[-1] + 2
        target = plan.positions[-1]
        result = _full_qp(state, target, k, planner.dt)
        assert result.success
        np.testing.assert_allclose(plan.velocities[:k].ravel(), result.x, atol=2e-7)
        assert _full_qp(state, target, k-1, planner.dt).status == "infeasible"


def test_ordering_and_input_contract():
    order = JointOrder(["fast", "slow"], ["slow", "fast"])
    planner = ReachabilityJointMPC(order.limits_to_backend(LIMITS))
    wrapped = ReorderedPlanner(planner, order)
    np.testing.assert_allclose(wrapped.solve(START, [.32, .1]).plan.positions[-1], [.32, .1])
    for goal in ([.2], [[1., 0.]], [.1, np.inf], [1.j, 0.]):
        with pytest.raises(ValueError):
            planner.solve(START, goal)
    with pytest.raises(ValueError):
        planner.limits.velocity.setflags(write=True)
    for options in ({"horizon": True}, {"dt": 0.}):
        with pytest.raises(ValueError):
            ReachabilityJointMPC(LIMITS, **options)
