"""Robust feedback bounds checked by independent disturbance rollouts."""

from itertools import product

import numpy as np
import pytest

from wholebodyx import (
    ConstrainedWBC, JointLimits, JointTrajectory, LinearTask, OSQPSolver,
    QPResult, QuadraticProgram, RobotState, TubeJointMPC, VelocityCommand,
)
from wholebodyx.simulation import JointIntegrator


LIMITS = JointLimits([-1., -2.], [1., 2.], [1., .7], [3.2, 2.8])
STATE = RobotState([.96, -1.91], [.13, -.12], 5.)


def offsets(p, j):
    """All corners per joint, including the step switching to a nominal hold."""
    n = p.horizon
    signs = np.array(list(product((-1., 1.), repeat=2*(n+1))))
    error = np.zeros((len(signs), n + 2))
    speed = np.zeros((len(signs), n + 1))
    for k in range(n + 1):
        action = p.velocity_reserve[j] * signs[:, 2*k]
        offset = p.disturbance[j] * signs[:, 2*k+1]
        speed[:, k] = action - p.feedback*error[:, k]/p.dt
        error[:, k+1] = error[:, k] + p.dt*speed[:, k] + offset
    return error, speed, np.diff(speed, axis=1, prepend=0.)


def scenario_plan(p, state, target, j):
    """Independent lifted QP in (q_1..q_N, u_0..u_{N-1}) for one joint."""
    error, speed, change = offsets(p, j)
    n, limits = p.horizon, p.limits
    q, v = np.split(np.eye(2*n), 2)
    dynamics = np.diff(q, axis=0, prepend=np.zeros_like(q[:1])) - p.dt*v
    initial = np.zeros(n)
    initial[0] = state.q[j]
    rows, lower, upper = [dynamics], [initial], [initial]
    # Repeated rows for different scenarios have the same left side.
    # Intersect them before solving and include the infinite hold envelope.
    position = np.max(abs(error[:, 1:-1]), axis=0)
    np.testing.assert_allclose(position, p.radii[1:, j], atol=1e-15)
    hold = 0.
    for _ in range(200):
        action = p.velocity_reserve[j] - p.feedback*hold/p.dt
        hold += p.dt*action + p.disturbance[j]
    position[-1] = max(hold, position[-1])
    dv = np.max(abs(speed[:, :-1]), axis=0)
    rows.extend((q, v))
    lower.extend((limits.lower[j] + position, -limits.velocity[j] + dv))
    upper.extend((limits.upper[j] - position, limits.velocity[j] - dv))
    if limits.acceleration is not None:
        rows.append(np.diff(np.vstack((np.zeros_like(v[:1]), v, np.zeros_like(v[:1]))), axis=0))
        previous = np.zeros(n+1)
        previous[0] = state.v[j]
        margin = limits.acceleration[j]*p.dt - np.max(abs(change), axis=0)
        lower.append(previous - margin)
        upper.append(previous + margin)
    weights = np.array([p.tracking_weight]*(n-1) + [p.terminal_weight])
    h = np.diag(np.r_[weights, np.full(n, p.control_weight)])
    g = np.r_[-weights*target[:, j], np.zeros(n)]
    qp = QuadraticProgram(h, g, np.vstack(rows), np.concatenate(lower), np.concatenate(upper))
    result = OSQPSolver(eps_abs=1e-10, eps_rel=1e-10, max_iter=10000).solve(qp)
    assert result.success
    return result.x[n:]


@pytest.mark.parametrize("feedback", [.3, 1.])
@pytest.mark.parametrize("acceleration", [None, LIMITS.acceleration])
@pytest.mark.parametrize("banded", [False, True])
def test_tightening_matches_explicit_scenarios(feedback, acceleration, banded, monkeypatch):
    limits = JointLimits(LIMITS.lower, LIMITS.upper, LIMITS.velocity, acceleration)
    p = TubeJointMPC(limits, horizon=4, dt=.1, disturbance=[.005, .01],
                     velocity_reserve=[.01, .005], feedback=feedback)
    monkeypatch.setattr(p, "_prefer_banded", lambda: banded)
    targets = np.array([[1.2, -2.25], [1.1, -1.86], [1.25, -1.6], [1.5, -1.3]])
    result = p.solve_trajectory(STATE, targets)
    assert result.plan is not None
    assert (result.solver.detail == "banded preview") == banded
    expected = np.column_stack([scenario_plan(p, STATE, targets, j) for j in range(2)])
    np.testing.assert_allclose(result.plan.velocities, expected, atol=2e-6)


@pytest.mark.parametrize("n", [1, 3, 4])
def test_every_feedback_corner_respects_joint_limits_and_can_enter_hold(n):
    limits = JointLimits([-.5], [.5], [.7], [3.])
    state = RobotState([.46], [.14], .6)
    p = TubeJointMPC(limits, horizon=n, dt=.1, disturbance=.006, velocity_reserve=.025)
    plan = p.solve(state, [.9]).plan
    assert plan is not None
    for signs in product((-1., 1.), repeat=2*n):
        plant = JointIntegrator(limits, state, control_dt=p.dt)
        for k in range(n):
            cmd = p.command(plant.read())
            v = cmd.velocity + signs[2*k]*p.velocity_reserve
            plant.write(VelocityCommand(v, cmd.stamp, cmd.valid_until))
            plant.inject_configuration_offset(signs[2*k+1]*p.disturbance)
            assert abs(plant.read().q[0] - plan.positions[k+1, 0]) <= p.radii[k+1, 0] + 1e-10
        # At the last measured state, a nominal hold remains feasible
        # even if disturbance and correction switch sides.
        final = plant.read()
        center = -p.feedback*(final.q - plan.positions[-1])/p.dt
        lo, hi = limits.velocity_bounds(final, p.dt)
        assert lo[0] - 1e-8 <= center[0] - p.velocity_reserve[0]
        assert center[0] + p.velocity_reserve[0] <= hi[0] + 1e-8
        with pytest.raises(ValueError):
            p.command(final)


@pytest.mark.parametrize("n,dt,a,d,h,goal,feedback", [
    (100, .005, 2.1, .0000235, .0035, 17., .2),
    (60, .01, 19., .000877, .03, 13., .5),
])
def test_large_target_follows_slew_envelope_without_losing_precision(n, dt, a, d, h, goal, feedback):
    # Far enough that the objective decreases with every command throughout
    # the speed box. The largest feasible sequence is determined by forward
    # acceleration and the backward pass from a zero nominal hold.
    limits = JointLimits([-7.], [7.], [4.], [a])
    p = TubeJointMPC(limits, horizon=n, dt=dt, disturbance=d, velocity_reserve=h,
                     feedback=feedback, control_weight=.0001)
    state = RobotState([0.], [0.])
    result = p.solve(state, [goal])
    assert result.plan is not None
    assert result.solver.detail == "banded preview"
    radii = (d + dt*h) * (1. - (1. - feedback)**np.arange(n)) / feedback
    slew = a*dt - 2.*h - feedback/dt * (feedback*radii + d + dt*h)
    forward = np.cumsum(np.r_[a*dt - h, slew[:-1]])
    reverse = np.cumsum(slew[::-1])[::-1]
    np.testing.assert_allclose(result.plan.velocities[:, 0], np.minimum(forward, reverse), atol=1e-8)


def test_wbc_corrections_and_disturbances_share_the_same_budget():
    p = TubeJointMPC(LIMITS, dt=.1, horizon=25, disturbance=[.003, .004],
                     velocity_reserve=[.03, .02], feedback=.45,
                     feedforward_gain=.65, slew_weight=.2)
    path = JointTrajectory(lambda t: np.array([1.4, -2.6]) + .05*np.sin(3.*t))
    plan = p.solve_trajectory(STATE, path).plan
    plant = JointIntegrator(LIMITS, STATE, control_dt=p.dt)
    controller = ConstrainedWBC(LIMITS)
    for k in range(p.horizon):
        state = plant.read()
        desired = LinearTask(np.eye(2), [3., -3.])
        bounds = p.velocity_constraint(state)
        command = controller.step(state, [desired], p.dt, constraints=[bounds]).command
        assert command is not None
        nominal = p.command(state)
        np.testing.assert_allclose(command.velocity - nominal.velocity,
                                   [.03, -.02], atol=1e-8)
        plant.write(command)
        plant.inject_configuration_offset([.003, -.004])
        # The adversarial correction and offset both push outwards, so
        # these two coordinates should meet opposite sides of the tube.
        actual = plant.read().q - plan.positions[k+1]
        np.testing.assert_allclose(actual, p.radii[k+1]*[1., -1.], atol=1e-8)


def test_measurement_and_clock_must_match_the_active_plan():
    p = TubeJointMPC(LIMITS, horizon=5, dt=.1, disturbance=.001)
    with pytest.raises(ValueError, match="successful plan"):
        p.command(STATE)
    plan = p.solve(STATE, [0., 0.]).plan
    assert plan is not None
    first = p.command(STATE)
    assert first.stamp == STATE.stamp and first.valid_until == STATE.stamp + p.dt
    for t in (STATE.stamp - 1., STATE.stamp + .05, plan.valid_until):
        with pytest.raises(ValueError):
            p.velocity_constraint(RobotState(STATE.q, STATE.v, t))
    with pytest.raises(ValueError, match="outside the tube"):
        p.command(RobotState(plan.positions[1] + .002, first.velocity, first.valid_until))
    with pytest.raises(ValueError, match="measured joint limits"):
        p.command(RobotState(STATE.q, [1., -.7], STATE.stamp))
    # The caller can re-enable writes to ordinary JointPlan arrays.
    plan.velocities.setflags(write=True)
    plan.velocities[:] = -10.
    np.testing.assert_array_equal(first.velocity, p.command(STATE).velocity)
    p.reset()
    with pytest.raises(ValueError, match="successful plan"):
        p.command(STATE)


def test_failed_or_invalid_replan_cannot_replay_previous_policy():
    p = TubeJointMPC(LIMITS, horizon=6, dt=.1, disturbance=.002)
    assert p.solve(STATE, [0., 0.]).plan is not None
    impossible = RobotState([1., -2.], [1., -.7], STATE.stamp)
    assert p.solve(impossible, [0., 0.]).plan is None
    with pytest.raises(ValueError, match="successful plan"):
        p.command(STATE)
    assert p.solve(STATE, [0., 0.]).plan is not None
    with pytest.raises(ValueError):
        p.solve_trajectory(STATE, np.zeros((1, 2)))
    with pytest.raises(ValueError, match="successful plan"):
        p.velocity_constraint(STATE)


def test_external_solver_must_meet_tightened_limits():
    class AtLimit:
        def solve(self, problem, *, warm_start):
            return QPResult("solved", np.array([.1]))

    # Without the disturbance this would reach exactly the upper limit.
    p = TubeJointMPC(JointLimits([-1.], [1.], [1.]), horizon=1, dt=.1,
                     disturbance=.005, solver=AtLimit())
    state = RobotState([.99], [0.])
    result = p.solve(state, [1.])
    assert result.solver.status == "error" and result.plan is None
    assert "tightened" in result.solver.detail
    with pytest.raises(ValueError):
        p.command(state)


@pytest.mark.parametrize("kwargs", [
    {"feedback": 0.}, {"feedback": True}, {"feedback": 1.01}, {"feedback": np.nan},
    {"disturbance": -1.}, {"disturbance": [0.]}, {"disturbance": [.001, np.inf]},
    {"disturbance": 1.e-3j}, {"velocity_reserve": [0., -1.]}, {"velocity_reserve": False},
    {"disturbance": .02, "feedback": 1.},  # slew at hold
    {"disturbance": .01, "feedback": .001},  # position at hold
    {"disturbance": .08, "feedback": .1},  # speed at hold
])
def test_reject_invalid_and_unsustainable_budgets(kwargs):
    with pytest.raises(ValueError):
        TubeJointMPC(LIMITS, dt=.1, **{"disturbance": .003, **kwargs})


def test_feedback_budgets_are_frozen_per_joint_snapshots():
    original = np.array([.003, .002])
    p = TubeJointMPC(LIMITS, dt=.1, disturbance=original, velocity_reserve=.001)
    original[:] = 0.
    np.testing.assert_array_equal(p.disturbance, [.003, .002])
    np.testing.assert_array_equal(p.velocity_reserve, [.001, .001])
    for x in (p.radii, p.hold_radius, p.disturbance, p.velocity_reserve):
        with pytest.raises(ValueError):
            x.setflags(write=True)


def test_reordered_policy_converts_commands_and_constraint_columns():
    from wholebodyx import JointOrder, ReorderedPlanner

    order = JointOrder(("left", "right"), ("right", "left"))
    paired = ReorderedPlanner(TubeJointMPC(order.limits_to_backend(LIMITS), disturbance=[.002, .003],
                                          velocity_reserve=[.02, .03]), order)
    plan = paired.solve(STATE, [1., .3]).plan
    first = paired.command(STATE)
    np.testing.assert_allclose(first.velocity, plan.velocities[0])
    measured = RobotState(plan.positions[1] + [.003, -.002], first.velocity, first.valid_until)
    corrected = paired.command(measured)
    np.testing.assert_allclose(corrected.velocity, plan.velocities[1] - np.array([.015, -.01]))
    bounds = paired.velocity_constraint(measured)
    np.testing.assert_allclose(bounds.jacobian @ corrected.velocity - bounds.lower, [.02, .03])
    np.testing.assert_allclose(bounds.upper - bounds.jacobian @ corrected.velocity, [.02, .03])
