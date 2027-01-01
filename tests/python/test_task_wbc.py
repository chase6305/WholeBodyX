"""Priority, worst-case residual and hard-bound checks for velocity control."""

import numpy as np
import pytest

from wholebodyx import JointLimits, LinearTask, RobotState
from wholebodyx.task_wbc import HierarchicalWBC, MinimaxWBC


LIMITS = JointLimits([-2., -2.], [2., 2.], [1., 1.])
STATE = RobotState([0., 0.], [0., 0.], 1.)
KINDS = (HierarchicalWBC, MinimaxWBC)


def test_priorities_preserve_achieved_output_including_at_saturation():
    controller = HierarchicalWBC(LIMITS)
    primary = LinearTask([[1., 1.]], [1.5])
    secondary = LinearTask([[1., 0.]], [-1.], 1e9)
    result = controller.step(STATE, [primary, secondary], .1)
    np.testing.assert_allclose(result.command.velocity, [.5, 1.], atol=1e-10)
    reversed_result = controller.step(STATE, [secondary, primary], .1)
    np.testing.assert_allclose(reversed_result.command.velocity, [-1., 1.], atol=1e-10)
    saturated = LinearTask([[1., 0.]], [10.])
    result = controller.step(STATE, [saturated, LinearTask([[1., 1.]], [.2])], .1)
    np.testing.assert_allclose(result.command.velocity, [1., -.8], atol=1e-10)


def test_equal_priority_group_uses_weights_before_lower_priorities():
    controller = HierarchicalWBC(LIMITS)
    a = LinearTask([[1., 0.]], [1.], 3.)
    b = LinearTask([[1., 0.]], [-1.], 1.)
    c = LinearTask([[1., 1.]], [.4], 1e6)
    result = controller.step_levels(STATE, [[a, b], [c]], .1)
    np.testing.assert_allclose(result.command.velocity, [.5, -.1], atol=1e-10)


def test_rank_deficient_priorities_and_disabled_rows():
    controller = HierarchicalWBC(LIMITS)
    first = LinearTask([[1., 1.], [2., 2.], [0., 1.]], [.3, .6, 1.], [1., 1., 0.])
    second = LinearTask([[1., 1.]], [-1.])
    last = LinearTask([[0., 1.]], [-.3])
    result = controller.step(STATE, [first, second, last], .1)
    np.testing.assert_allclose(result.command.velocity, [.6, -.3], atol=1e-10)


def test_minimax_equalizes_weighted_conflicting_errors():
    controller = MinimaxWBC(LIMITS)
    a = LinearTask([[1., 0.]], [1.], 4.)
    b = LinearTask([[1., 0.]], [-1.])
    for tasks in ([a, b], [b, a]):
        result = controller.step(STATE, tasks, .1)
        np.testing.assert_allclose(result.command.velocity, [1./3, 0.], atol=1e-10)
        assert result.solver.x.shape == (2,)


def test_minimax_coupled_saturation_and_zero_weight():
    controller = MinimaxWBC(LIMITS)
    task = LinearTask([[1., 1.], [1., -1.], [1., 0.]], [3., 1., -500.], [1., 1., 0.])
    result = controller.step(STATE, [task], .1)
    np.testing.assert_allclose(result.command.velocity, [1., 1.], atol=1e-10)


@pytest.mark.parametrize("kind", KINDS)
def test_minimum_norm_ties_and_time_window(kind):
    controller = kind(LIMITS)
    tasks = [LinearTask([[1., 1.]], [1.])]
    for _ in range(2):
        result = controller.step(STATE, iter(tasks), .1)
        assert result.solver.success and not result.solver.x.flags.writeable
        assert result.command.stamp == STATE.stamp
        assert result.command.valid_until == STATE.stamp + .1
        np.testing.assert_allclose(result.command.velocity, [.5, .5], atol=1e-10)
        controller.reset()


@pytest.mark.parametrize("kind", KINDS)
def test_discrete_braking_and_collapsed_bounds(kind):
    limits = JointLimits([-1., -1.], [1., 1.], [1., 1.], [1., 1.])
    controller = kind(limits)
    state = RobotState([.97, -.99], [.3, -.2])
    bounds = limits.velocity_bounds(state, .1)
    for tasks in ([], [LinearTask(np.eye(2), [-1., 1.])]):
        result = controller.step(state, tasks, .1)
        v = result.command.velocity
        np.testing.assert_allclose(v, [.2, -.1], atol=1e-10)
        assert np.all(v >= bounds[0]) and np.all(v <= bounds[1])
    result = controller.step(RobotState([.999, 0.], [.6, 0.]), [], .1)
    assert result.command is None and result.solver.status == "infeasible"


@pytest.mark.parametrize("kind", KINDS)
def test_invalid_inputs_are_not_hidden_by_saturation_or_full_rank(kind):
    controller = kind(LIMITS)
    with pytest.raises(ValueError, match="dimensions"):
        controller.step(STATE, [LinearTask(np.eye(2), [1., 1.]), LinearTask([[1.]], [2.])], .1)
    with pytest.raises(ValueError, match="dt"):
        controller.step(STATE, [], 0.)


def test_unreachable_minimax_row_does_not_mask_another_task():
    # The zero row makes the primary optimum 2 irrespective of velocity.
    # Least squares can still track the other two rows exactly.
    task = LinearTask([[0., 0.], [1., 1.], [0., 1.]], [2., .5, .2])
    result = MinimaxWBC(LIMITS).step(STATE, [task], .1)
    np.testing.assert_allclose(result.command.velocity, [.3, .2], atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("factor", [1e-100, 1., 1e100])
def test_common_unit_conversion_preserves_command_and_priority_acceptance(kind, factor):
    a = LinearTask([[factor, factor]], [.4*factor])
    b = LinearTask([[factor, 0.]], [.15*factor])
    result = kind(LIMITS).step(STATE, [a, b], .1)
    np.testing.assert_allclose(result.command.velocity, [.15, .25], atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_small_but_resolvable_direction_is_not_lost_at_zero_residual(kind):
    delta = 2.**-24
    jacobian = np.array([[1., 1.], [1., 1. + delta]])
    velocity = np.array([.75, -.25])
    task = LinearTask(jacobian, jacobian @ velocity, [1., 4.])
    result = kind(LIMITS).step(STATE, [task], .1)
    np.testing.assert_allclose(result.command.velocity, velocity, atol=2e-8)
    np.testing.assert_allclose(jacobian @ result.command.velocity, task.target_velocity, atol=1e-13)


@pytest.mark.parametrize("kind", KINDS)
def test_positive_posture_projection_respects_nonzero_minimum_and_checks_later_tasks(kind):
    limits = JointLimits([-2., -2.], [2., 2.], [1., 1.], [1., 2.])
    state = RobotState([.3, .3], [.4, -.3])
    result = kind(limits).step(state, [LinearTask(np.eye(2), [-.2, 0.], [3., .2])], .1)
    np.testing.assert_allclose(result.command.velocity, [.3, -.1], atol=1e-12)
    assert result.solver.iterations == 0


def test_exact_box_projection_is_already_optimal_for_all_minimax_ties():
    limits = JointLimits([-2., -2.], [2., 2.], [1., 1.], [1., 1.])
    state = RobotState([0., 0.], [.375, 0.])
    jacobian = np.array([[1., 1.], [1., -1.], [1., 0.], [1., 1.]])
    expected = [.25, 0.]
    task = LinearTask(jacobian, jacobian @ expected)
    result = MinimaxWBC(limits).step(state, [task], .125)
    assert result.solver.iterations == 0
    np.testing.assert_array_equal(result.command.velocity, expected)


def test_lower_priority_can_move_an_incidentally_active_joint_bound():
    limits = JointLimits([-2., -2.], [2., 2.], [1., 1.], [1., 2.])
    state = RobotState([0., 0.], [.6, 0.])
    # At the first optimum the closest velocity is (.5, 0.) with qdot_0 at
    # its lower bound. Maintaining the sum allows leaving that bound.
    tasks = [LinearTask([[1., 1.]], [.5]), LinearTask([[1., 0.]], [.6])]
    result = HierarchicalWBC(limits).step(state, tasks, .1)
    np.testing.assert_allclose(result.command.velocity, [.6, -.1], atol=1e-12)


@pytest.mark.parametrize("kind", KINDS)
def test_saturated_vertex_keeps_unrelated_directions_available(kind):
    limits = JointLimits([-2.]*8, [2.]*8, [1.]*8)
    state = RobotState([0.]*8, [0.]*8)
    primary = LinearTask([[1.]*6 + [0., 0.]], [9.])
    secondary = LinearTask([[0.]*6 + [1., 1.]], [.4])
    result = kind(limits).step(state, [primary, secondary], .1)
    np.testing.assert_allclose(result.command.velocity, [1.]*6 + [.2, .2], atol=1e-12)
