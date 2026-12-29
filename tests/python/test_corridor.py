"""Feedback viability against scenario-tree LPs and adversarial closed loops."""

import numpy as np
import pytest
from scipy.optimize import linprog

from wholebodyx import (CorridorWBC, JointCorridor, JointLimits, JointTrajectory, LinearTask,
                        MinimaxJointMPC, RobotState, VelocityConstraint)
from wholebodyx.simulation import JointIntegrator


LIMITS = JointLimits([-1.], [1.], [1.], [4.])
START = RobotState([0.], [0.], stamp=3.)


def _tree(limits, state, target, scale, d, dt, cap=None):
    """Lift all extreme disturbance histories, sharing each prefix's actions."""
    n = len(target)
    # One velocity per node, one shared normalized error radius.
    size = 2**n
    rows, rhs, bounds = [], [], []
    histories = [((), state.q[0])]
    for k in range(n):
        children = []
        for prefix, start in histories:
            index = len(bounds)
            speed = limits.velocity[0] if k+1 < n else 0.
            bounds.append((-speed, speed))
            if limits.acceleration is not None:
                change = np.zeros(size)
                change[index] = 1.
                if prefix:
                    change[prefix[-1]] = -1.
                base = 0. if prefix else state.v[0]
                slew = dt*limits.acceleration[0]
                rows.extend([change, -change])
                rhs.extend([slew+base, slew-base])
            path = prefix + (index,)
            motion = np.zeros(size)
            motion[list(path)] = dt
            for offset in (-d, d):
                q = start+offset
                rows.extend([motion, -motion])
                rhs.extend([limits.upper[0]-q, q-limits.lower[0]])
                if cap is not None and np.isfinite(cap[k]):
                    rows.extend([motion, -motion])
                    rhs.extend([target[k]+cap[k]-q, q-target[k]+cap[k]])
                above, below = motion.copy(), -motion
                above[-1] = below[-1] = -scale[k]
                rows.extend([above, below])
                rhs.extend([target[k]-q, q-target[k]])
                children.append((path, q))
        histories = children
    bounds.append((0., None))
    cost = np.zeros(size)
    cost[-1] = 1.
    return linprog(cost, rows, rhs, bounds=bounds, method="highs", options={"threads": 1})


@pytest.mark.filterwarnings("ignore:Unrecognized options detected.*:scipy.optimize.OptimizeWarning")
@pytest.mark.parametrize("slew,d", [(None, .02), (4., 0.), (4., .001), (4., .02), (4., .05), (4., .096)])
@pytest.mark.parametrize("profile", [np.ones(6), np.array([2., 1., .1, 1., .75, .5])])
def test_minimum_error_matches_independent_causal_linear_program(slew, d, profile):
    lim = JointLimits([-.15], [.25], [1.], None if slew is None else [slew])
    state = RobotState([.04], [-.12], stamp=3.)
    goal = np.array([.04, .04, .19, .19, .12, .13])
    expected = _tree(lim, state, goal, profile, d, .1)
    mpc = MinimaxJointMPC(lim, 6, dt=.1, disturbance=d, error_profile=profile)
    result = mpc.solve_trajectory(state, goal[:, None])
    if expected.status == 2:
        assert result.solver.status == "infeasible" and mpc.corridor is None
        return
    assert expected.success and result.solver.success
    assert mpc.error_bounds[0] == pytest.approx(expected.fun, abs=2e-8)
    assert np.max(abs(result.plan.positions[1:, 0]-goal)/profile) <= expected.fun+2e-8
    assert result.plan.velocities[-1, 0] == 0.
    np.testing.assert_array_equal(result.plan.velocities.ravel(), result.solver.x)
    np.testing.assert_array_equal(mpc.command(state).velocity, result.plan.velocities[0])


@pytest.mark.filterwarnings("ignore:Unrecognized options detected.*:scipy.optimize.OptimizeWarning")
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("cap", [0., .01, .025, .1, np.inf])
def test_absolute_deadline_is_independent_of_relative_weights(native, cap):
    planner = MinimaxJointMPC
    if native:
        pytest.importorskip("wholebodyx_native")
        from wholebodyx.native import NativeMinimaxJointMPC
        planner = NativeMinimaxJointMPC
    target = np.array([0., 0., .19, .19, .19, .19])
    profile = np.array([1., 1., 2., 1., .5, 1.])
    limit = np.full(6, np.inf)
    limit[2] = cap
    expected = _tree(LIMITS, START, target, profile, .001, .1, limit)
    mpc = planner(LIMITS, 6, .1, disturbance=.001, error_limit=limit, error_profile=profile)
    limit[:] = -1.
    result = mpc.solve_trajectory(START, target[:, None])
    if expected.status == 2:
        assert result.solver.status == "infeasible" and mpc.error_bounds is None
        return
    assert expected.success and result.solver.success
    assert mpc.error_bounds[0] == pytest.approx(expected.fun, abs=2e-9)
    width = np.minimum(mpc.error_bounds*profile, mpc.error_limit[:, 0])
    np.testing.assert_allclose(mpc.corridor.upper[:, 0], target+width, atol=1e-10)
    np.testing.assert_allclose(mpc.corridor.lower[:, 0], target-width, atol=1e-10)
    with pytest.raises(ValueError):
        mpc.error_limit.setflags(write=True)


@pytest.mark.parametrize("disturbance,first", [(0., .25), (.001, .265), (.01, .4), (.02, None)])
def test_future_deadline_can_require_motion_against_a_soft_task(disturbance, first):
    lower = np.full((6, 1), -1.)
    lower[2] = .19
    corridor = JointCorridor(LIMITS, lower, np.ones_like(lower), .1,
                             stamp=START.stamp, disturbance=disturbance)
    wbc = CorridorWBC(corridor)
    demand = LinearTask([[1.]], [-1.])
    lo, hi = corridor.velocity_bounds(START)
    if first is None:
        assert lo[0] > hi[0]
        assert wbc.step(START, [demand], .1).solver.status == "infeasible"
        return
    assert lo[0] == pytest.approx(first)
    assert hi[0] == pytest.approx(.4)
    plant = JointIntegrator(LIMITS, START, control_dt=.1)
    for k in range(6):
        control = wbc.step(plant.read(), [demand], .1)
        assert control.command is not None
        plant.write(control.command)
        plant.inject_configuration_offset([-disturbance])
        if k == 2:
            assert plant.read().q[0] == pytest.approx(.19)
    assert plant.read().v[0] == 0.


def test_corridor_preserves_priority_with_coupled_constraints_and_expires():
    lim = JointLimits([-1., -1.], [1., 1.], [1., 1.])
    lower = np.array([[-.1, .04], [-.1, .04]])
    corridor = JointCorridor(lim, lower, np.ones_like(lower), .1, stamp=3.)
    lower[:] = .9
    wbc = CorridorWBC(corridor)
    state = RobotState([0., 0.], [0., 0.], 3.)
    high = LinearTask([[1., 0.]], [1.])
    low = LinearTask([[0., 1.]], [1.])
    paired = VelocityConstraint([[1., 1.]], -.2, .9)
    result = wbc.step_levels(state, [[high], [low]], .1, constraints=[paired])
    np.testing.assert_allclose(result.command.velocity, [.5, .4], atol=1e-9)
    blocked = VelocityConstraint([[0., 1.]], -1., 0.)
    assert wbc.step(state, [low], .1, constraints=[blocked]).solver.status == "infeasible"
    with pytest.raises(ValueError, match="control period"):
        wbc.step(state, [low], .05)
    for stamp in (2.9, 3.05, 3.2):
        with pytest.raises(ValueError):
            wbc.step(RobotState(state.q, state.v, stamp), [low], .1)
    late = RobotState(state.q, state.v, 3.1)
    assert wbc.step(late, [], .1).command is None
    for snapshot in (corridor.lower, corridor.upper, corridor.disturbance):
        with pytest.raises(ValueError):
            snapshot.setflags(write=True)


@pytest.mark.parametrize("native", [False, True])
def test_feedback_survives_all_history_corners_and_resets(native):
    planner = MinimaxJointMPC
    if native:
        pytest.importorskip("wholebodyx_native")
        from wholebodyx.native import NativeMinimaxJointMPC
        planner = NativeMinimaxJointMPC
    mpc = planner(LIMITS, horizon=6, dt=.1, disturbance=.001)
    traj = JointTrajectory(lambda t: [0. if t < 3.25 else .19])
    result = mpc.solve_trajectory(START, traj)
    assert result.plan is not None and mpc.error_bounds[0] == pytest.approx(.0538, abs=2e-9)
    corridor = mpc.corridor
    assert mpc.command(START).velocity[0] == pytest.approx(.064, abs=2e-8)
    for path in range(64):
        state = START
        for t in range(mpc.horizon):
            lo, hi = corridor.velocity_bounds(state)
            # Exercise both extrema, even when command() would prefer the interior.
            v = hi if (path+t) % 2 else lo
            assert lo[0] <= hi[0]
            physical = LIMITS.velocity_bounds(state, mpc.dt)
            assert physical[0][0]-1e-9 <= v[0] <= physical[1][0]+1e-9
            offset = .001 if (path >> t) & 1 else -.001
            state = RobotState(state.q+.1*v+offset, v, state.stamp+.1)
            assert corridor.lower[t, 0]-1e-10 <= state.q[0] <= corridor.upper[t, 0]+1e-10
        assert not state.v[0]
    mpc.reset()
    assert mpc.corridor is None and mpc.error_bounds is None
    with pytest.raises(ValueError, match="successful plan"):
        mpc.command(START)
    assert corridor.velocity_bounds(START)[0][0] == pytest.approx(.064, abs=2e-8)
    assert mpc.solve(START, [.1]).plan is not None
    assert mpc.solve(RobotState([1.], [1.]), [0.]).solver.status == "infeasible"
    assert mpc.corridor is None
    with pytest.raises(ValueError):
        mpc.command(START)


@pytest.mark.parametrize("native", [False, True])
def test_stationary_joint_behavior_is_independent_of_moving_neighbors(native):
    planner = MinimaxJointMPC
    if native:
        pytest.importorskip("wholebodyx_native")
        from wholebodyx.native import NativeMinimaxJointMPC
        planner = NativeMinimaxJointMPC
    n = 26
    alone = planner(LIMITS, n, .05)
    single = alone.solve(START, [.25]).plan
    combined = planner(JointLimits([-1., -1.], [1., 1.], [1., 1.], [4., 4.]), n, .05,
                       disturbance=[0., .013])
    refs = np.column_stack((np.full(n, .25), np.linspace(0., .2, n)))
    both = combined.solve_trajectory(RobotState([0., 0.], [0., 0.], 3.), refs).plan
    np.testing.assert_allclose(both.velocities[:, 0], single.velocities[:, 0], atol=1e-12)
    np.testing.assert_allclose(combined.error_bounds[0], alone.error_bounds[0], atol=1e-12)


def test_backend_agreement_on_long_disturbed_nonuniform_windows():
    pytest.importorskip("wholebodyx_native")
    from wholebodyx.native import NativeJointCorridor, NativeMinimaxJointMPC
    lim = JointLimits([-.8, -.7, -.5], [.9, .8, .6], [1., 1.2, 1.5], [6., 3., 4.])
    state = RobotState([-.3, .15, .08], [.15, -.1, .25], 8.)
    n, dt = 100, .02
    times = dt*np.arange(1, n+1)[:, None]
    target = state.q + .12*np.sin(times*[2., 1., 3.5])
    scale = np.ones_like(target)
    scale[24::25] = [.2, .1, .5]
    settings = dict(horizon=n, dt=dt, error_profile=scale, disturbance=[.0005, .0025, .005])
    direct, native = [kind(lim, **settings) for kind in (MinimaxJointMPC, NativeMinimaxJointMPC)]
    scale.fill(0.)
    plans = [mpc.solve_trajectory(state, target).plan for mpc in (direct, native)]
    assert all(plan is not None for plan in plans)
    np.testing.assert_allclose(plans[0].velocities, plans[1].velocities, atol=1e-9)
    np.testing.assert_allclose(direct.error_bounds, native.error_bounds, atol=1e-10)
    corridor = NativeJointCorridor(lim, direct.corridor.lower, direct.corridor.upper, dt,
                                    stamp=state.stamp, disturbance=direct.disturbance)
    controller = CorridorWBC(corridor)
    for k in range(n):
        expected = direct.corridor.velocity_bounds(state)
        np.testing.assert_allclose(native.corridor.velocity_bounds(state), expected, atol=1e-9)
        command = controller.step(state, [LinearTask(np.eye(3), (-1.)**k*lim.velocity)], dt).command
        assert command is not None
        disturb = direct.disturbance * np.sign(np.cos(k + np.arange(3)))
        state = RobotState(state.q + dt*command.velocity + disturb, command.velocity, state.stamp + dt)
        miss = abs(state.q-target[k])
        assert (miss <= direct.error_profile[k]*direct.error_bounds + 1e-9).all()
    np.testing.assert_array_equal(state.v, 0.)


@pytest.mark.parametrize("kwargs", [
    {"disturbance": -1.}, {"disturbance": [0., 0.]}, {"disturbance": np.inf},
    {"error_profile": [1., 0.]}, {"error_profile": [1., np.nan]},
    {"error_profile": np.ones((2, 2))}, {"error_profile": [1., 2., 3.]},
    {"error_limit": [1., -1.]}, {"error_limit": [.1, np.nan]},
    {"error_limit": [1.+1j, 0.]}, {"error_limit": np.ones((2, 2))},
    {"horizon": 0}, {"dt": 0.},
])
def test_invalid_minimax_inputs(kwargs):
    with pytest.raises(ValueError):
        MinimaxJointMPC(LIMITS, **{"horizon": 2, **kwargs})


def test_corridor_and_feedback_reject_invalid_inputs_and_time():
    for lower, upper in [([[1.]], [[0.]]), ([[0., 0.]], [[1., 1.]]),
                         ([[np.nan]], [[1.]]), ([[0.]], [[1.], [1.]])]:
        with pytest.raises(ValueError):
            JointCorridor(LIMITS, lower, upper, .1)
    planner = MinimaxJointMPC(LIMITS, horizon=4)
    planner.solve(START, [.1])
    with pytest.raises(ValueError):
        planner.command(RobotState([0.], [0.], 3.05))
    with pytest.raises(ValueError):
        planner.command(RobotState([1.], [0.], 3.2))
    with pytest.raises(ValueError):
        planner.solve(START, [np.nan])
    assert planner.corridor is None
