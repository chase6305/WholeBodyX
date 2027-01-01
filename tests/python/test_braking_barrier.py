"""Continuous segment geometry and proportional stops for affine point motions."""

import numpy as np
import pytest

from wholebodyx import (BallObstacle, BrakingBarrierWBC, ClearanceCost, JointLimits,
                       LinearTask, RobotState, VelocityConstraint)


def test_segment_minimum_includes_interior_and_stationary_intervals():
    obstacle = BallObstacle([0., 0.], 1., padding=.2)
    q = np.array([[-2., 0.], [2., 0.], [2., 0.], [0., 2.]])
    assert (obstacle.clearance(q) > 0.).all()
    expected = np.array([-1.2, .8, np.sqrt(2.) - 1.2])
    np.testing.assert_allclose(obstacle.segment_clearance(q), expected)
    paths = np.stack((q, q[::-1]))
    np.testing.assert_allclose(obstacle.segment_clearance(paths), [expected, expected[::-1]])
    assert np.isposinf(ClearanceCost([obstacle])(None, paths, None)).all()


def test_projection_measures_relative_separation_in_a_snapshot():
    diff = np.hstack((np.eye(2), -np.eye(2)))
    center = np.zeros(2)
    obstacle = BallObstacle(center, .5, projection=diff)
    center[:] = 99.
    diff[:] = 0.
    with pytest.raises(ValueError):
        obstacle.projection.setflags(write=True)
    with pytest.raises(ValueError):
        obstacle.center.setflags(write=True)
    paths = np.array([[0., .2, 2., 0.], [3., .2, 2., 0.]])
    assert obstacle.segment_clearance(paths)[0] == pytest.approx(-.3)
    with pytest.raises(ValueError):
        obstacle.segment_clearance([[0.]*4])
    with pytest.raises(ValueError):
        obstacle.clearance([0., 0.])


def test_goal_can_cap_soft_buffer_without_changing_exclusion_radius():
    obstacle = BallObstacle([0., 0.], .9, padding=.1)
    other = BallObstacle([-2., 0.], .3)
    cost = ClearanceCost([obstacle, other], buffer=.3, weight=5., goal=[1.2, 0.])
    paths = np.array([[[1.2, 0.], [2., 0.]], [[1.1, 0.], [1.5, 0.]], [[.99, 0.], [1.3, 0.]]])
    assert cost.buffers == pytest.approx((.2, .3))
    np.testing.assert_allclose(cost(None, paths, None), [0., .05, np.inf], atol=1e-14)


def test_approach_stops_on_padded_boundary_with_a_valid_backup_at_each_tick():
    limits = JointLimits([-1., -1.], [1., 1.], [1., 1.], [3., 3.])
    obstacle = BallObstacle([0., 0.], .23, padding=.02)
    controller = BrakingBarrierWBC(limits, obstacles=[obstacle])
    state = RobotState([-.7, 0.], [0., 0.])
    task = LinearTask(np.eye(2), [1., 0.])
    dt = .1
    speeds = []
    for _ in range(10):
        result = controller.step(state, [task], dt)
        assert result.command is not None
        m = controller.last_stop_steps
        v = result.command.velocity
        ramp = np.arange(m, -1, -1)[:, None]*(v/m)
        path = np.vstack((state.q, state.q + dt*np.cumsum(ramp, axis=0)))
        assert np.min(obstacle.segment_clearance(path)) >= -1e-10
        assert np.all(abs(np.diff(np.vstack((state.v, ramp)), axis=0)) <= .3 + 1e-10)
        assert np.all(path >= limits.lower) and np.all(path <= limits.upper)
        assert (ramp[-1] == 0.).all()
        speeds.append(v[0])
        state = RobotState(path[1], v, state.stamp + dt)
    np.testing.assert_allclose(speeds, [.3, .6, .9, 1., .85, 17/30, 17/60, 0., 0., 0.], atol=1e-10)
    assert state.q[0] == pytest.approx(-.25)
    controller.reset()
    assert controller.last_stop_steps is None


def test_exactly_three_slew_steps_still_admit_the_only_feasible_two_step_ramp():
    limits = JointLimits([-1.], [1.], [1.], [1.])
    controller = BrakingBarrierWBC(limits, obstacles=[BallObstacle([.14], .11)])
    # (3*.1)/.1 is just above three in binary floating point.
    state = RobotState([0.], [3*.1])
    for expected, m in [(.2, 2), (.1, 1), (0., 1)]:
        result = controller.step(state, [LinearTask([[1.]], [1.])], .1)
        assert result.command is not None
        assert controller.last_stop_steps == m
        assert result.command.velocity[0] == pytest.approx(expected)
        state = RobotState(state.q + .1*result.command.velocity, result.command.velocity,
                           state.stamp + .1)


@pytest.mark.parametrize("speed", [-.7, -.35, .0, .22, .56, .68])
def test_command_matches_enumerating_all_ramp_lengths(speed):
    # One projected ball cuts the line q0 + q1 = 0.7. With the additional
    # equality v0 = 2*v1, enumerate all braking durations and project the
    # scalar tracking minimizer onto each feasible interval.
    limits = JointLimits([-1., -1.], [.6, .9], [1., 1.2], [1.1, 2.])
    ball = BallObstacle([1.], .3, projection=[[1., 1.]])
    controller = BrakingBarrierWBC(limits, obstacles=[ball])
    state = RobotState([.31, .24], [speed, speed/2.])
    tasks = [LinearTask(np.eye(2), [.75, .6], [2., 1.])]
    line = VelocityConstraint([[1., -2.]], 0., 0.)
    result = controller.step(state, tasks, .1, constraints=[line])
    direction = np.array([1., .5])
    unconstrained = (2.*.75 + .5*.6)/(2. + .25)
    candidates = []
    for m in range(1, 11):
        duration = .1*sum(1. - j/m for j in range(m))
        slew = limits.acceleration*.1
        low = np.maximum.reduce([-limits.velocity, state.v-slew,
                                 (limits.lower-state.q)/duration, -m*slew])
        high = np.minimum.reduce([limits.velocity, state.v+slew,
                                  (limits.upper-state.q)/duration, m*slew])
        a = np.max(low/direction)
        b = min(np.min(high/direction), .15/(1.5*duration))
        if a <= b + 1e-12:
            candidates.append(np.clip(unconstrained, a, b))
    if not candidates:
        assert result.command is None and result.solver.status == "infeasible"
        assert controller.last_stop_steps is None
    else:
        expected = min(candidates, key=lambda x: abs(x - unconstrained))
        np.testing.assert_allclose(result.command.velocity, expected*direction, atol=1e-10)


def test_hierarchy_includes_velocity_constraints_and_clears_steps_on_failure():
    limits = JointLimits([-1., -1.], [1., 1.], [1., 1.])
    ball = BallObstacle([1.], .5, projection=[[1., 1.]])
    ctrl = BrakingBarrierWBC(limits, obstacles=[ball])
    state = RobotState([0., 0.], [0., 0.])
    levels = [[LinearTask([[1., 0.]], [.8])], [LinearTask([[0., 1.]], [.5])]]
    constraint = VelocityConstraint([[0., 1.]], -.8, np.inf)
    result = ctrl.step_levels(state, levels, 1., constraints=[constraint])
    np.testing.assert_allclose(result.command.velocity, [.8, -.3], atol=1e-12)
    assert ctrl.last_stop_steps == 1
    for invalid in ([.51, 0.], [1.5, .5]):
        result = ctrl.step(RobotState(invalid, state.v), [], .1)
        assert result.command is None and result.solver.status == "infeasible"
        assert ctrl.last_stop_steps is None


@pytest.mark.parametrize("create", [
    lambda: BallObstacle([], 1.),
    lambda: BallObstacle([0.], 0.),
    lambda: BallObstacle([0.], .2, padding=-.1),
    lambda: BallObstacle([np.nan], .2),
    lambda: BallObstacle([0., 0.], .2, projection=[[1.]]),
    lambda: ClearanceCost([]),
    lambda: ClearanceCost([BallObstacle([0.], .1), BallObstacle([0., 0.], .1)]),
    lambda: ClearanceCost([BallObstacle([0.], .1)], buffer=-1.),
    lambda: BrakingBarrierWBC(JointLimits([-1.], [1.], [1.]),
                              obstacles=[BallObstacle([0., 0.], .1)]),
])
def test_bad_geometry_is_rejected(create):
    with pytest.raises(ValueError):
        create()
