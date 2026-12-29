"""Robust tracking against analytic optima and an independent lifted QP."""

import numpy as np
import pytest

from wholebodyx import (BackendRegistry, HuberWBC, JointLimits, KinematicWBC,
                       LinearTask, OSQPSolver, QuadraticProgram, RobotState)


def lifted_velocity(task, lo, hi, delta, reg):
    # Minimize reg/2 ||v||² + sum w_i (s_i²/2 + delta z_i) subject to
    # z_i >= |(Jv - target)_i - s_i|. Eliminating s and z gives Huber loss.
    a, b, w = task.jacobian, task.target_velocity, task.weight
    rows, joints = a.shape
    eye = np.eye(rows)
    h = np.diag(np.r_[np.full(joints, reg), w, np.zeros(rows)])
    g = np.r_[np.zeros(joints + rows), w * delta]
    constraint = np.vstack((
        np.eye(joints, joints + 2*rows),
        np.column_stack((a, -eye, -eye)),
        np.column_stack((-a, eye, -eye)),
    ))
    lower = np.r_[lo, np.full(2*rows, -np.inf)]
    upper = np.r_[hi, b, -b]
    result = OSQPSolver(eps_abs=1e-9, eps_rel=1e-9, normalize_constraints=True).solve(
        QuadraticProgram(h, g, constraint, lower, upper)
    )
    assert result.success
    return result.x[:joints]


@pytest.mark.parametrize("delta", [.03, .25, 2.])
@pytest.mark.parametrize("joints", [2, 6, 12])
def test_huber_matches_lifted_box_qp(joints, delta):
    rng = np.random.default_rng(350 + joints)
    n = joints + 4
    jacobian = rng.normal(size=(n, joints))
    jacobian[1] = jacobian[0]
    task = LinearTask(jacobian, rng.uniform(-2., 2., n), rng.uniform(.3, 3., n))
    limits = JointLimits(-np.ones(joints), np.ones(joints), np.ones(joints), np.full(joints, 3.))
    state = RobotState(np.zeros(joints), rng.uniform(-.3, .3, joints), 3.)
    lo, hi = limits.velocity_bounds(state, .1)
    controller = HuberWBC(limits, delta=delta, regularization=.05)
    result = controller.step(state, iter([task]), .1)
    assert result.solver.success and result.command.valid_until == 3.1
    assert np.all(lo <= result.solver.x) and np.all(result.solver.x <= hi)
    np.testing.assert_array_equal(result.command.velocity, result.solver.x)
    np.testing.assert_allclose(result.solver.x, lifted_velocity(task, lo, hi, delta, .05), atol=1e-6)


@pytest.mark.parametrize("outlier", [10., 1e3, 1e12])
def test_outlier_magnitude_stops_affecting_velocity_above_the_threshold(outlier):
    limits = JointLimits([-1.], [1.], [1.])
    state = RobotState([0.], [0.])
    task = LinearTask(np.ones((4, 1)), [.1, .1, outlier, -1e10], [1., 1., 1., 0.])
    controller = BackendRegistry().create_controller("huber", limits, delta=.25, regularization=1e-6)
    answer = controller.step(state, [task], .1)
    assert answer.command.velocity[0] == pytest.approx(.45 / (2 + 1e-6), abs=1e-10)
    assert not answer.command.velocity.flags.writeable


def test_quadratic_region_agrees_with_weighted_regularized_control():
    limits = JointLimits([-1., -1.], [1., 1.], [1., 1.])
    controller = HuberWBC(limits, delta=10., regularization=.4)
    reference = KinematicWBC(limits, regularization=.4)
    tasks = [LinearTask([[1., 1.], [-1., 1.]], [3., .4], [2., 1.])]
    state = RobotState([.95, -.7], [.2, .3])
    result = controller.step(state, tasks, .1)
    expected = reference.step(state, tasks, .1)
    np.testing.assert_allclose(result.command.velocity, expected.command.velocity, atol=1e-7)


def test_simultaneous_breakpoints_duplicate_rows_and_binding_limits_preserve_optimum():
    limits = JointLimits([-1.]*8, [1.]*8, [.5]*8)
    state = RobotState([0.]*8, [0.]*8)
    target = np.array([-.5, .5, 0., .4, -.2, .1, .5, -.5])
    controller = HuberWBC(limits, delta=.125)
    a = np.random.default_rng(21).standard_normal((13, 8))
    a[1::2] = a[:-1:2]
    error = .125 * np.where(np.arange(13) % 3, 1., -1.)
    # Choose a posture task that cancels the gradient on free joints.
    required = np.where(np.abs(target) == .5, -target, 0.)
    gradient = a.T @ error + controller.regularization*target
    posture = LinearTask(np.eye(8), target + (gradient - required)/100., 100.)
    track = LinearTask(a, a @ target - error)
    for tasks in ([posture, track], [track, posture]):
        controller.reset()
        result = controller.step(state, tasks, .1)
        np.testing.assert_allclose(result.command.velocity, target, atol=2e-7)


def test_zero_rows_collapsed_bounds_and_infeasible_braking():
    limits = JointLimits([-1., -1.], [1., 1.], [1., 1.], [1., 1.])
    controller = HuberWBC(limits)
    state = RobotState([.97, -.99], [.3, -.2])
    for tasks in ([], [LinearTask(np.eye(2), [-9., 8.])], [LinearTask(np.eye(2), [1., 2.], 0.)]):
        result = controller.step(state, tasks, .1)
        np.testing.assert_allclose(result.command.velocity, [.2, -.1], atol=1e-10)
    bad = controller.step(RobotState([.999, 0.], [.6, 0.]), [], .1)
    assert bad.command is None and bad.solver.status == "infeasible"
    with pytest.raises(ValueError, match="dimensions"):
        controller.step(state, [LinearTask([[1.]], [1.])], .1)


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan])
@pytest.mark.parametrize("name", ["delta", "regularization"])
def test_invalid_parameters(name, value):
    with pytest.raises(ValueError, match=name):
        HuberWBC(JointLimits([-1.], [1.], [1.]), **{name: value})


def test_numerical_failure_returns_no_command_and_does_not_poison_next_step(monkeypatch):
    controller = HuberWBC(JointLimits([-1.], [1.], [1.]))
    state = RobotState([0.], [0.])
    task = LinearTask([[1.]], [.2])
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise np.linalg.LinAlgError("test decomposition failure")
        patch.setattr(np.linalg, "svd", fail)
        failure = controller.step(state, [task], .1)
        assert failure.command is None and failure.solver.status == "error"
    assert controller.step(state, [task], .1).command.velocity[0] == pytest.approx(.2 / (1. + 1e-6))
