"""Coupled velocity rows, priority preservation and loop rejection."""

from types import SimpleNamespace

import numpy as np
import pytest

from wholebodyx import (
    BackendRegistry, ConstrainedWBC, JointLimits, JointOrder, LinearTask, OSQPSolver,
    QuadraticProgram, ReorderedController, RobotState, VelocityConstraint, VelocitySession,
)
from wholebodyx.simulation import JointIntegrator


LIMITS = JointLimits([-2.]*3, [2.]*3, [1., 1., .7])
STATE = RobotState([0.]*3, [0.]*3, 1.)


def test_equalities_one_sided_rows_and_priorities():
    difference = VelocityConstraint([[1., -1., 0.]], .2, .2)
    total = VelocityConstraint([[1., 1., 0.]], -np.inf, .6)
    controller = ConstrainedWBC(LIMITS, constraints=[difference])
    primary = LinearTask([[1., 0., 0.]], [1.])
    secondary = LinearTask([[0., 1., 0.]], [-1.])
    third = LinearTask([[0., 1., 1.]], [-.2], weight=1e6)
    equal = controller.step(STATE, [primary, secondary], .02, constraints=[total])
    np.testing.assert_allclose(equal.command.velocity, [.1, -.1, 0.], atol=1e-12)
    result = controller.step_levels(STATE, [[primary], [secondary, third]], .02, constraints=[total])
    assert result.solver.success and result.solver.violation < 1e-12
    assert result.command.stamp == 1. and result.command.valid_until == 1.02
    np.testing.assert_allclose(result.command.velocity, [.4, .2, -.4], atol=1e-12)
    np.testing.assert_array_equal(result.command.velocity, result.solver.x)
    assert not result.solver.x.flags.writeable
    # Per-call bounds do not leak into a later solve.
    again = controller.step(STATE, [primary], .02)
    np.testing.assert_allclose(again.command.velocity, [1., .8, 0.], atol=1e-12)


def test_bound_only_problem_uses_minimum_speed_including_duplicate_rows():
    limits = VelocityConstraint([[1., 2., 0.], [2., 4., 0.], [0., 0., 0.]], [.5, 1., 0.], np.inf)
    controller = ConstrainedWBC(LIMITS)
    for tasks in ([], [LinearTask(np.eye(3), [1., 1., 1.], weight=0.)]):
        result = controller.step(STATE, tasks, .1, constraints=[limits])
        np.testing.assert_allclose(result.command.velocity, [.1, .2, 0.], atol=1e-12)


@pytest.mark.parametrize("scale", [1e-12, 1., 1e5])
def test_small_initial_residual_can_require_a_large_displacement(scale):
    # The nearest point in the joint box is almost feasible. Along the
    # equality, the second joint must still move by .001 rad/s.
    constraint = VelocityConstraint(
        np.array([[1., 0., 0.], [1., 1e-7, 0.]])*scale, [0., 1e-10*scale], [0., np.inf]
    )
    result = ConstrainedWBC(LIMITS).step(STATE, [], .02, constraints=[constraint])
    np.testing.assert_allclose(result.command.velocity, [0., .001, 0.], atol=1e-9)


def test_full_rank_soft_cost_matches_independent_qp_with_slew_and_coupled_rows():
    limits = JointLimits([-1.]*3, [1.]*3, [1., .9, 1.], [2., 3., 4.])
    state = RobotState([.96, -.25, .3], [.2, -.3, .1])
    a = np.array([[1., 3., .2], [0., 1., -1.], [-1., -1., .2], [-.5, 0., .7]])
    target = np.array([2., 0., .3, -1.])
    weight = np.array([1., 3., .5, .1])
    task = LinearTask(a, target, weight)
    c = np.array([[1., 1., 1.], [1., -1., .2]])
    limits_task = VelocityConstraint(c, [.05, -.4], [.05, .145])
    result = ConstrainedWBC(limits).step(state, [task], .1, constraints=[limits_task])
    lo, hi = limits.velocity_bounds(state, .1)
    qp = QuadraticProgram(
        a.T @ np.diag(weight) @ a, -a.T @ (target*weight), np.vstack((np.eye(3), c)),
        np.r_[lo, limits_task.lower], np.r_[hi, limits_task.upper],
    )
    reference = OSQPSolver(eps_abs=1e-11, eps_rel=1e-11).solve(qp)
    assert reference.success and result.solver.success
    np.testing.assert_allclose(result.command.velocity, reference.x, atol=1e-8)


def test_hard_rows_cannot_be_relaxed_to_satisfy_soft_rows_or_slew_limits():
    task = LinearTask(np.eye(3), [1., -1., .2], weight=1e15)
    row = [[1., 1., 0.]]
    left = VelocityConstraint(row, .5, np.inf)
    right = VelocityConstraint(row, -np.inf, .4)
    controller = ConstrainedWBC(LIMITS, constraints=[left])
    assert controller.step(STATE, [task], .02).solver.success
    for conflict in (right, VelocityConstraint([[0.]*3], 1e-20, np.inf)):
        failed = controller.step(STATE, [task], .02, constraints=[conflict])
        assert failed.solver.status == "infeasible" and failed.command is None
    limits = JointLimits([-1.]*3, [1.]*3, [1.]*3, [1.]*3)
    assert ConstrainedWBC(limits, constraints=[left]).step(STATE, [task], .1).command is None
    controller.reset()
    assert controller.step(STATE, [], .02).solver.success


@pytest.mark.parametrize("levels", [True, False])
def test_reordered_constraints_map_joints_only(levels):
    order = JointOrder(("a", "b", "c"), ("c", "a", "b"))
    limits = order.limits_to_backend(LIMITS)
    controller = ReorderedController(ConstrainedWBC(limits), order)
    row = VelocityConstraint([[1., 2., 3.]], .28, .28)
    task = LinearTask([[1., 0., 0.]], [.8], 2.)
    if levels:
        result = controller.step_levels(STATE, [[task]], .02, constraints=[row])
    else:
        result = controller.step(STATE, [task], .02, constraints=[row])
    expected = [.8, -.08, -.12]
    np.testing.assert_allclose(result.command.velocity, expected, atol=1e-12)
    np.testing.assert_allclose(result.solver.x, order.to_backend(expected), atol=1e-12)
    np.testing.assert_array_equal(order.constraint_to_backend(row).jacobian, [[3., 1., 2.]])


def test_constraint_callback_runs_on_the_measured_state_and_failure_latches():
    visits = []

    def bounds(state, dt):
        visits.append((state.stamp, dt))
        speed = .2 if len(visits) == 1 else 3.
        return [VelocityConstraint([[1., 0., 0.]], speed, speed)]

    controller = BackendRegistry().create_controller("constrained", LIMITS, constraints=bounds)
    model = SimpleNamespace(limits=LIMITS, joint_names=("a", "b", "c"))
    driver = JointIntegrator(LIMITS, STATE, control_dt=.02)
    session = VelocitySession(model, driver, controller, .02)
    session.reset()
    np.testing.assert_allclose(session.step().command.velocity, [.2, 0., 0.], atol=1e-12)
    with pytest.raises(RuntimeError, match="infeasible"):
        session.step()
    assert visits == [(1., .02), (1.02, .02)] and session.fault
    np.testing.assert_allclose(driver.read().q, [.004, 0., 0.], atol=1e-12)
    np.testing.assert_array_equal(driver.read().v, np.zeros(3))


@pytest.mark.parametrize("a,low,high", [
    ([[1j]], 0., 1.), ([[np.nan]], 0., 1.), ([[]], 0., 1.), ([], 0., 1.),
    ([[1.]], 1., .5), ([[1.]], 1j, 1.), ([[1.]], np.nan, 1.), ([[1.]], 0., [1., 2.]),
    ([[1.]], -np.inf, -np.inf), ([[1.]], np.inf, np.inf),
])
def test_constraint_validation(a, low, high):
    with pytest.raises(ValueError):
        VelocityConstraint(a, low, high)


def test_constraint_snapshots_and_bad_dimensions():
    row, high = np.ones((1, 3)), np.ones(1)
    item = VelocityConstraint(row, 0., high)
    row[:] = high[:] = 2.
    np.testing.assert_array_equal(item.jacobian, np.ones((1, 3)))
    assert item.upper[0] == 1.
    for data in (item.jacobian, item.lower, item.upper):
        with pytest.raises(ValueError):
            data.setflags(write=True)
    controller = ConstrainedWBC(LIMITS)
    with pytest.raises(ValueError, match="dimensions"):
        controller.step(STATE, [], .02, constraints=[VelocityConstraint([[1.]], .2, .2)])
    with pytest.raises(TypeError, match="VelocityConstraint"):
        controller.step(STATE, [], .02, constraints=[LinearTask([[1., 0., 0.]], [0.])])
