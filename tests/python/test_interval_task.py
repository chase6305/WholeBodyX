"""Soft task ranges, residual preservation, and minimum-speed tie breaks."""

import numpy as np
import pytest

from wholebodyx import (BrakingBarrierWBC, ConstrainedWBC, HierarchicalWBC, IntervalTask,
                        JointLimits, JointOrder, LinearTask, ReorderedController, RobotState,
                        VelocityConstraint)


LIMITS = JointLimits([-2., -2.], [2., 2.], [1., 1.])
STATE = RobotState([0., 0.], [0., 0.])


@pytest.mark.parametrize("kind", [HierarchicalWBC, ConstrainedWBC, BrakingBarrierWBC])
def test_lower_levels_can_use_the_whole_band_and_only_joint_speeds_break_ties(kind):
    controller = kind(LIMITS)
    band = IntervalTask([[1., 0.]], .2, .8)
    total = LinearTask([[1., 1.]], [1.])
    result = controller.step_levels(STATE, [[band], [total]], .02)
    # Minimizing both joint and auxiliary target norms would give (1/3, 2/3).
    np.testing.assert_allclose(result.command.velocity, [.5, .5], atol=1e-11)
    np.testing.assert_array_equal(result.solver.x, result.command.velocity)
    for request, expected in ((-1., [.2, .8]), (.7, [.7, .3]), (1., [.8, .2])):
        task = LinearTask([[1., 0.]], [request])
        result = controller.step_levels(STATE, [[band], [total], [task]], .02)
        np.testing.assert_allclose(result.command.velocity, expected, atol=1e-11)


@pytest.mark.parametrize("unit", [1.e-8, .1, 1., 1.e3, 1.e8])
def test_conflicting_one_sided_intervals_keep_the_optimal_residuals(unit):
    controller = ConstrainedWBC(LIMITS)
    high = IntervalTask([[unit, 0.]], .8*unit, np.inf, weight=1./unit**2)
    low = IntervalTask([[1., 0.]], -np.inf, -.2, weight=3.)
    free = IntervalTask(np.eye(2), [-np.inf, -.9], [np.inf, -.8], weight=[1e90, 0.])
    posture = LinearTask(np.eye(2), [1., .7])
    result = controller.step_levels(STATE, [[high, low, free], [posture]], .05)
    np.testing.assert_allclose(result.command.velocity, [.05, .7], atol=1e-10)
    # Turning the very same rows into hard constraints makes the task infeasible.
    hard = [VelocityConstraint(t.jacobian, t.lower, t.upper) for t in (high, low)]
    assert controller.step(STATE, [posture], .05, constraints=hard).solver.status == "infeasible"


def test_constant_soft_loss_does_not_set_the_unit_scale_for_other_rows():
    controller = HierarchicalWBC(LIMITS)
    fixed = IntervalTask([[0., 0.]], 5.e-15, 1.e-14, weight=1.e28)
    requested = IntervalTask([[1., 0.]], .6, .9)
    opposite = LinearTask([[1., 0.]], [-.8])
    result = controller.step_levels(STATE, [[fixed, requested, opposite]], .02)
    np.testing.assert_allclose(result.command.velocity, [-.1, 0.], atol=1.e-12)


def test_equal_endpoints_are_targets_and_mixed_rows_survive_reordering():
    controller = ConstrainedWBC(LIMITS)
    x = IntervalTask([[1., 0.]], .2, .6)
    total = IntervalTask([[1., 1.]], 1., 1.)
    demand = LinearTask([[1., 0.]], [1.])
    order = JointOrder(("x", "y"), ("y", "x"))
    wrapped = ReorderedController(controller, order)
    result = wrapped.step_levels(STATE, [[x, total], [demand]], .05)
    np.testing.assert_allclose(result.command.velocity, [.6, .4], atol=1e-11)
    np.testing.assert_allclose(result.solver.x, [.4, .6], atol=1e-11)
    coupled = VelocityConstraint([[1., -1.]], -np.inf, .1)
    result = wrapped.step_levels(STATE, [[x, total], [demand]], .05, constraints=[coupled])
    np.testing.assert_allclose(result.command.velocity, [.55, .45], atol=1e-11)
    with pytest.raises(TypeError):
        controller.step(STATE, [], .05, constraints=[x])


def test_braking_candidates_compare_distance_to_intervals_before_next_level():
    limits = JointLimits([-1.], [1.], [1.], [1.])
    state = RobotState([0.], [.15])
    controller = BrakingBarrierWBC(limits)
    band = IntervalTask([[1.]], .18, .22)
    posture = LinearTask([[1.]], [.25])
    result = controller.step_levels(state, [[band], [posture]], .1)
    assert result.command.velocity[0] == pytest.approx(.22)
    assert controller.last_stop_steps == 3
    result = controller.step(state, [band], .1)
    assert result.command.velocity[0] == pytest.approx(.18)
    assert controller.last_stop_steps == 2


def test_interval_optimality_by_independent_feasible_descent_checks(serial_linprog):
    rng = np.random.default_rng(96283)
    limits = JointLimits([-2.]*4, [2.]*4, [1.]*4)
    state = RobotState([0.]*4, [0.]*4)
    controller = ConstrainedWBC(limits)
    hard = VelocityConstraint([[1., -1., 1., 0.]], -.3, .1)
    for _ in range(12):
        levels = []
        for n in (3, 2, 1):
            center = rng.normal(size=n)
            width = rng.uniform(0., .8, n)
            levels.append(IntervalTask(rng.normal(size=(n, 4)), center-width, center+width,
                                       rng.uniform(.2, 2., n)))
        result = controller.step_levels(state, [[t] for t in levels], .1, constraints=[hard])
        v = result.command.velocity
        a = [hard.jacobian, -hard.jacobian]
        b = [hard.upper, -hard.lower]
        assert (np.vstack(a) @ v <= np.concatenate(b) + 1.e-9).all()
        # For every convex level, no feasible direction can reduce its
        # linearization. Preserve earlier optimal errors as linear rows.
        for t in [*levels, IntervalTask(np.eye(4), 0., 0.)]:
            y = t.jacobian @ v
            error = y-np.clip(y, t.lower, t.upper)
            gradient = t.jacobian.T @ (t.weight*error)
            best = serial_linprog(gradient, np.vstack(a), np.concatenate(b), bounds=(-1., 1.))
            assert best.success and gradient @ v <= best.fun+1.e-7
            outside = abs(error) > 1.e-8
            a.extend([t.jacobian, -t.jacobian])
            b.extend([np.where(outside, y, t.upper), -np.where(outside, y, t.lower)])


def test_interval_task_snapshots_inputs_and_validates_rows():
    source = np.eye(2)
    lower = np.array([.2, .1])
    weight = np.ones(2)
    band = IntervalTask(source, lower, 1., weight)
    source.fill(0.)
    lower.fill(99.)
    weight.fill(0.)
    np.testing.assert_allclose(band.jacobian, np.eye(2))
    np.testing.assert_allclose(band.lower, [.2, .1])
    np.testing.assert_allclose(band.weight, [1., 1.])
    for field in (band.jacobian, band.lower, band.upper, band.weight):
        with pytest.raises(ValueError):
            field.setflags(write=True)
    for low, high, w in ((1., 0., 1.), (0., np.nan, 1.), (np.inf, np.inf, 1.),
                         (0., 1., [1.]), (0., 1., -1.), (0., 1., np.inf), (0., 1., 1j)):
        with pytest.raises(ValueError):
            IntervalTask(np.eye(2), low, high, w)
    with pytest.raises(ValueError, match="dimensions"):
        HierarchicalWBC(LIMITS).step(STATE, [IntervalTask([[1.]], 0., 1.)], .02)
