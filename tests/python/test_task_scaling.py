"""Common task progress, redundancy, locking and rank selection."""

import numpy as np
import pytest

from wholebodyx import (BackendRegistry, JointLimits, JointOrder, LinearTask, ReorderedController,
                       RobotState, TaskScalingWBC)


LIMITS = JointLimits([-1.]*3, [1.]*3, [.2, 1., .8])
START = RobotState([0.]*3, [0.]*3, 3.)
JACOBIAN = np.array([[1., 1., 0.], [0., 0., 1.]])


@pytest.mark.parametrize("factor", [1e-90, 1., 1e90])
def test_redistribute_before_slowing_both_outputs(factor):
    controller = TaskScalingWBC(LIMITS)
    task = LinearTask(JACOBIAN * factor, np.array([2., 1.]) * factor)
    result = controller.step(START, iter([task]), .1)
    assert result.command.stamp == 3. and result.command.valid_until == 3.1
    assert not result.solver.x.flags.writeable
    # The first two joints together can reach 1.2, so 60% is also an upper
    # bound. Simply scaling the pseudoinverse [1, 1, 1] could reach only 20%.
    assert controller.last_scale == pytest.approx(.6)
    np.testing.assert_allclose(result.command.velocity, [.2, 1., .6], atol=1e-12)
    np.testing.assert_allclose(JACOBIAN @ result.command.velocity, [1.2, .6])


@pytest.mark.parametrize("target, expected", [(.2, [.1, .1]), (.6, [.2, .4])])
def test_minimize_velocity_norm_at_full_scale(target, expected):
    controller = TaskScalingWBC(LIMITS)
    task = LinearTask(JACOBIAN, [target, .3])
    result = controller.step(START, [task], .1)
    assert controller.last_scale == pytest.approx(1.)
    np.testing.assert_allclose(result.command.velocity, [*expected, .3], atol=1e-12)


def test_project_conflicting_rows_before_scaling_and_ignore_zero_weights():
    limits = JointLimits([-2., -2.], [2., 2.], [.3, 1.])
    controller = TaskScalingWBC(limits)
    tasks = [LinearTask([[1., 0.]], [1.], 4.),
             LinearTask([[1., 0.], [0., 1.], [0., 1.]], [-1., .8, 100.], [1., 1., 0.])]
    result = controller.step(RobotState([0., 0.], [0., 0.]), tasks, .1)
    # The weighted least-squares target is [.6, .8]. Only half fits.
    assert controller.last_scale == pytest.approx(.5)
    np.testing.assert_allclose(result.command.velocity, [.3, .4], atol=1e-12)


def test_progress_measured_from_required_braking_command():
    limits = JointLimits([-1.]*2, [1.]*2, [1.]*2, [1., 1.])
    state = RobotState([0., 0.], [.4, 0.])
    controller = TaskScalingWBC(limits)
    for goal, expected, fraction in [([.6, .2], [.45, .1], .5), ([-.2, .2], [.3, 0.], 0.)]:
        result = controller.step(state, [LinearTask(np.eye(2), goal)], .1)
        np.testing.assert_allclose(result.command.velocity, expected, atol=1e-12)
        assert controller.last_scale == pytest.approx(fraction)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_roundoff_at_braking_speed_does_not_stop_other_identity_tasks(sign):
    limits = JointLimits([-1.]*2, [1.]*2, [1.]*2, [1., 5.])
    state = RobotState([0., 0.], [sign*.4, 0.])
    controller = TaskScalingWBC(limits)
    lo, hi = limits.velocity_bounds(state, .1)
    brake = lo[0] if sign > 0 else hi[0]
    # The planner and the WBC can reach the same braking speed through
    # different arithmetic. A one-ULP discrepancy must not stall joint 2.
    for request, fraction in [(np.nextafter(brake, 0.), 1.), (brake - sign*1e-10, 0.)]:
        task = LinearTask(np.eye(2), [request, .35])
        result = controller.step(state, [task], .1)
        assert controller.last_scale == pytest.approx(fraction)
        assert (lo <= result.command.velocity).all() and (result.command.velocity <= hi).all()
        np.testing.assert_allclose(result.command.velocity, [brake, .35*fraction], atol=1e-15)


@pytest.mark.parametrize("q", [np.nextafter(.97, 0.), .97, np.nextafter(.97, 1.)])
def test_collapsed_braking_interval_does_not_throttle_an_unrelated_joint(q):
    limits = JointLimits([-1.]*2, [1.]*2, [1.]*2, [1., 5.])
    state = RobotState([q, 0.], [.3, 0.])
    controller = TaskScalingWBC(limits)
    result = controller.step(state, [LinearTask(np.eye(2), [-.6, .35])], .1)
    np.testing.assert_allclose(result.command.velocity, [.2, .35], atol=1e-12)
    assert controller.last_scale == pytest.approx(1.)


def test_uncertain_sign_in_an_ill_conditioned_direction_does_not_stop_all_tasks():
    limits = JointLimits([-1.]*2, [1.]*2, [1.]*2, [1., 10.])
    controller = TaskScalingWBC(limits)
    state = RobotState([0., 0.], [.4, 0.])
    jacobian = np.array([[1., 1.], [1., 1. + 1e-5]])
    target = jacobian @ [.3, .5]
    target[0] -= 1e-15  # Would require about 1e-10 rad/s below the first bound.
    result = controller.step(state, [LinearTask(jacobian, target)], .1)
    assert controller.last_scale == pytest.approx(1.)
    lo, hi = limits.velocity_bounds(state, .1)
    assert np.all(result.command.velocity >= lo) and np.all(result.command.velocity <= hi)
    np.testing.assert_allclose(result.command.velocity, [.3, .5], atol=1e-9)


def test_small_singular_value_cutoff_is_explicit_and_scale_independent():
    registry = BackendRegistry()
    jacobian = np.diag([1., 1e-10, 1.])
    task = LinearTask(jacobian, jacobian @ [.1, .3, .5])
    base = registry.create_controller("task-scaling", LIMITS)
    fine = registry.create_controller("task-scaling", LIMITS, rcond=1e-12)
    np.testing.assert_allclose(base.step(START, [task], .05).command.velocity, [.1, 0., .5])
    np.testing.assert_allclose(fine.step(START, [task], .05).command.velocity, [.1, .3, .5])
    for bad in (0., -1., 1., 2., np.nan, np.inf):
        with pytest.raises(ValueError, match="rcond"):
            TaskScalingWBC(LIMITS, rcond=bad)


def test_fraction_is_cleared_after_reset_bad_input_or_infeasibility():
    controller = TaskScalingWBC(JointLimits([-1.], [1.], [1.], [1.]))
    state = RobotState([0.], [.4])
    for tasks in ([], [LinearTask([[0.]], [99.])], [LinearTask([[1.]], [2.], 0.)]):
        assert controller.last_scale is None
        np.testing.assert_allclose(controller.step(state, tasks, .1).command.velocity, [.3])
        assert controller.last_scale == 1.
        controller.reset()
    controller.step(state, [], .1)
    with pytest.raises(ValueError, match="dimensions"):
        controller.step(state, [LinearTask([[1., 1.]], [1.])], .1)
    assert controller.last_scale is None
    controller.step(state, [], .1)
    result = controller.step(RobotState([1.], [.4]), [], .1)
    assert result.command is None and controller.last_scale is None
    assert result.solver.status == "infeasible"


def test_order_wrapper_preserves_the_common_fraction():
    order = JointOrder(["a", "b", "c"], ["b", "c", "a"])
    backend = TaskScalingWBC(order.limits_to_backend(LIMITS))
    controller = ReorderedController(backend, order)
    result = controller.step(START, [LinearTask(JACOBIAN, [2., 1.])], .1)
    assert backend.last_scale == pytest.approx(.6)
    np.testing.assert_allclose(result.command.velocity, [.2, 1., .6], atol=1e-12)


def test_nearly_opposing_faces_allow_a_tangent_direction():
    limits = JointLimits([-1.]*3, [1.]*3, [1.]*3, [1., 1., 10.])
    state = RobotState([0.]*3, [.4, -.4, 0.])
    controller = TaskScalingWBC(limits)
    jacobian = np.array([[1., -1., 0.], [1., 1., 1.]])
    task = LinearTask(jacobian, [.6 - 1e-11, .5], [1., 1e-8])
    result = controller.step(state, [task], .1)
    assert controller.last_scale == pytest.approx(1.)
    np.testing.assert_allclose(result.command.velocity, [.3, -.3, .5], atol=1e-9)
    blocked = LinearTask(jacobian, [.59, .5], [1., 1e-8])
    result = controller.step(state, [blocked], .1)
    assert controller.last_scale == pytest.approx(0.)
    np.testing.assert_allclose(result.command.velocity, [.3, -.3, 0.], atol=1e-12)


def test_saturated_single_output_leaves_unused_joint_at_minimum_speed():
    controller = TaskScalingWBC(LIMITS)
    result = controller.step(START, [LinearTask([[1., -1., 0.]], [2.])], .1)
    assert controller.last_scale == pytest.approx(.6)
    np.testing.assert_allclose(result.command.velocity, [.2, -1., 0.], atol=1e-12)
