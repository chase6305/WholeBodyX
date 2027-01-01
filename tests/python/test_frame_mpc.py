"""Cartesian Gauss-Newton MPC, compared to a full linear velocity QP."""

from types import SimpleNamespace

import numpy as np
import pytest

from wholebodyx import (
    BackendRegistry, FramePoint, FrameTrackingMPC, FrameTrajectory, JointLimits, JointMPC, JointOrder,
    JointTrajectory, MPCReferenceManager, ReorderedPlanner,
    OSQPSolver, QPResult, QuadraticProgram, RobotState, SparseQuadraticProgram,
)
from wholebodyx.model import PlanarDualArm


class LinearModel:
    joint_names = ("a", "b")
    limits = JointLimits([-1., -1.], [1., 1.], [.9, .7], [2., 5.])
    jac = {"hand": np.array([[.5, .3], [1., .2], [-.1, -.2]]),
           "tool": np.array([[-.2, .4], [.9, -.5], [0., .1]])}

    def pose(self, q, frame):
        return SimpleNamespace(translation=self.jac[frame] @ q + .3)

    def jacobian(self, q, frame):
        return np.vstack((self.jac[frame], np.zeros((3, 2))))


def velocity_reference(model, state, targets, limits, dt, posture):
    n = len(targets)
    dynamics = dt*np.kron(np.tri(n), np.eye(2))
    j = np.vstack((model.jac["hand"], model.jac["tool"], np.eye(2)))
    mapping = np.kron(np.eye(n), j) @ dynamics
    error = np.column_stack(((j[:6] @ state.q + .3) - targets.reshape(n, 6),
                             np.tile(state.q - posture, (n, 1))))
    weights = np.kron([10.]*(n-1) + [30.], [.75]*3 + [2.]*3 + [.05]*2)
    eye = np.eye(2*n)
    h = mapping.T @ np.diag(weights) @ mapping + .01*eye
    g = mapping.T @ (weights * error.ravel())
    a = [dynamics, eye]
    lo = [np.tile(limits.lower - state.q, n), np.tile(-limits.velocity, n)]
    hi = [np.tile(limits.upper - state.q, n), np.tile(limits.velocity, n)]
    if limits.acceleration is not None:
        a.append(eye - np.eye(2*n, k=-2))
        prior = np.r_[state.v, np.zeros(2*n-2)]
        lo.append(prior - dt*np.tile(limits.acceleration, n))
        hi.append(prior + dt*np.tile(limits.acceleration, n))
    qp = QuadraticProgram(h, g, np.vstack(a), np.concatenate(lo), np.concatenate(hi))
    answer = OSQPSolver(eps_abs=1e-10, eps_rel=1e-10).solve(qp)
    assert answer.success
    return answer.x


@pytest.mark.parametrize("n", [1, 2, 11])
@pytest.mark.parametrize("slew", [True, False])
@pytest.mark.parametrize("external", [True, False])
def test_one_step_matches_constrained_linear_optimum(n, slew, external):
    model = LinearModel()
    state = RobotState([.94, -.6], [.18, -.2], 7.)
    limits = model.limits if slew else JointLimits([-1., -1.], [1., 1.], [.9, .7])
    posture = np.array([.7, .3])
    target = np.linspace([[1., 1.6, .8], [0., 2., .8]],
                         [[.3, .4, -.2], [-.6, .5, -.8]], n)
    solver = OSQPSolver(eps_abs=1e-9, eps_rel=1e-9, max_iter=20000) if external else None
    planner = FrameTrackingMPC(
        model, ["hand", "tool"], limits=limits, dt=.08, horizon=n, max_iterations=1,
        frame_weights=[.75, 2.], posture_weight=.05, solver=solver,
    )
    result = planner.solve_positions(state, target, posture=posture)
    ref = velocity_reference(model, state, target, limits, planner.dt, posture)
    assert result.solver.success and result.solver.violation < 1e-6
    assert not result.solver.x.flags.writeable and result.plan.stamp == state.stamp
    np.testing.assert_allclose(result.solver.x, ref, atol=3e-6)
    np.testing.assert_array_equal(result.plan.velocities.ravel(), result.solver.x)
    np.testing.assert_allclose(result.plan.positions[1:], state.q + .08*np.cumsum(ref.reshape(n, 2), 0),
                               atol=2e-6)
    assert len(planner.last_costs) == 2 and planner.last_costs[0] > planner.last_costs[1]


def test_both_straight_arms_can_retract_despite_zero_radial_gradient():
    model = PlanarDualArm()
    state = RobotState(np.zeros(6), np.zeros(6))
    target = np.array([[.65, .4, 0.], [.63, -.4, 0.]])
    planner = FrameTrackingMPC(model, ["left_ee", "right_ee"], horizon=20)
    result = planner.solve_positions(state, target)
    q = result.plan.positions[1:]
    v = result.plan.velocities
    assert np.max(np.abs(v)) <= 1. + 1e-7
    assert np.max(np.abs(np.diff(v, axis=0, prepend=state.v[None]))) <= .2 + 1e-7
    error = np.stack([model.translations(q, f) for f in planner.frames], axis=1) - target
    assert np.max(np.linalg.norm(error[-1], axis=1)) < .1
    per_knot = np.sum(error**2, axis=(1, 2)) + .005*np.sum(q**2, axis=1)
    cost = .5 * (10.*sum(per_knot[:-1]) + 30.*per_knot[-1] + .01*np.sum(v**2))
    assert planner.last_costs[-1] == pytest.approx(cost)
    assert 2 <= len(planner.last_costs) <= 5
    assert np.all(np.diff(planner.last_costs) < 0.)


def test_joint_references_map_to_frames_and_use_absolute_time():
    model = PlanarDualArm()
    state = RobotState([.1, .2, .3, 0., 0., 0.], np.zeros(6), 5.)
    planner = FrameTrackingMPC(model, "left_ee", horizon=6)
    assert planner.frames == ("left_ee",)
    goal = np.full(6, .25)
    xyz = model.pose(goal, "left_ee").translation
    expected = planner.solve_positions(state, [xyz], posture=goal).plan.velocities
    planner.reset()
    assert planner.last_costs == ()
    np.testing.assert_allclose(planner.solve(state, goal).plan.velocities, expected, atol=1e-7)
    knots = np.tile(goal, (7, 1))
    knots[0] = 7.
    stamps = []

    def sample(t):
        stamps.append(t)
        return goal

    for target in (knots, knots[1:], JointTrajectory(sample)):
        planner.reset()
        actual = planner.solve_trajectory(state, target)
        np.testing.assert_allclose(actual.plan.velocities, expected, atol=1e-7)
    np.testing.assert_allclose(stamps, state.stamp + planner.dt*np.arange(1, 7))


def test_frame_planner_works_in_synchronous_reference_manager():
    model = LinearModel()
    registry = BackendRegistry()
    registry.register("hand", planner=lambda limits, **params: FrameTrackingMPC(
        model, "hand", limits=limits, **params
    ))
    p = registry.create_planner("hand", model.limits, horizon=6)
    manager = MPCReferenceManager(p, p.limits, replan_period=.1)
    goal = JointTrajectory(lambda t: np.array([t*.2, -.1]))
    state = RobotState([0., 0.], [0., 0.])
    for k in range(7):
        reply = manager.update(state, goal, .05)
        assert reply.success and reply.replanned == (k % 2 == 0)
        state = RobotState(reply.position, reply.velocity, state.stamp + .05)
    assert state.q[0] > 0 and state.q[1] < 0
    manager.reset()
    assert not p.last_costs


def test_finite_horizon_braking_and_infeasible_refresh_preserve_history():
    p = FrameTrackingMPC(LinearModel(), "hand", dt=.1, horizon=1)
    state = RobotState([.92, 0.], [1., 0.])
    outcome = p.solve(state, [.8, -.1])
    assert outcome.plan.velocities[0, 0] == pytest.approx(.8)
    costs = p.last_costs
    bad = p.solve(RobotState([.93, 0.], [1., 0.]), [.8, -.1])
    assert bad.plan is None and bad.solver.status == "infeasible"
    assert p.last_costs == costs and p._last_plan is outcome.plan
    p.reset()
    assert p._last_plan is None and p.last_costs == ()


@pytest.mark.parametrize("x", [None, np.zeros(2), [1j]*8, [np.nan]*8, [3.]*8, ["a"]*8])
def test_malformed_solver_output_never_becomes_a_plan(x):
    calls = []

    def solve(qp, *, warm_start):
        assert isinstance(qp, SparseQuadraticProgram)
        assert qp.hessian.shape == (8, 8) and qp.constraint.shape == (24, 8)
        calls.append(warm_start.copy())
        warm_start[:] = 10.
        return QPResult("solved", x, iterations=42)

    solver = SimpleNamespace(solve=solve, reset=lambda: calls.clear())
    p = FrameTrackingMPC(LinearModel(), "hand", horizon=4, solver=solver)
    outcome = p.solve_positions(RobotState([0., 0.], [0., 0.]), [[.3, .4, .6]])
    assert outcome.plan is None and outcome.solver.status == "error"
    assert outcome.solver.iterations == 42 and not p.last_costs
    assert len(calls) == 1
    p.reset()
    assert not calls


@pytest.mark.parametrize("settings", [
    dict(frames=[]), dict(frames=["tool", "tool"]), dict(frames=[""]), dict(frames=[1]),
    dict(frame_weights=[-1.]), dict(frame_weights=[1., 2.]), dict(frame_weights=[np.nan]),
    dict(posture_weight=-1.), dict(posture_weight=np.inf), dict(posture_weight=True),
    dict(max_iterations=False), dict(max_iterations=0), dict(max_iterations=2.5),
    dict(limits=JointLimits([-1.], [1.], [1.])),
])
def test_configuration_validation(settings):
    with pytest.raises(ValueError):
        FrameTrackingMPC(LinearModel(), **{"frames": "tool", **settings})


def test_invalid_targets_and_jacobians():
    model = LinearModel()
    planner = FrameTrackingMPC(model, "hand", horizon=3)
    state = RobotState([0., 0.], [0., 0.])
    for invalid in ([0., 0., 0.], [[1., 2.]], np.zeros((4, 1, 3)), [[1j]*3], [[np.inf]*3]):
        with pytest.raises(ValueError):
            planner.solve_positions(state, invalid)
    with pytest.raises(ValueError, match="posture"):
        planner.solve_positions(state, [[0.]*3], posture=[1.])
    with pytest.raises(ValueError, match="goal"):
        planner.solve(state, [0.])
    model.jacobian = lambda q, frame: np.ones((3, 2))
    with pytest.raises(ValueError, match="Jacobian"):
        planner.solve(state, [.1, -.3])


@pytest.mark.parametrize("fallback", [True, False])
@pytest.mark.parametrize("observer", [None, "left_ee", "right_ee"])
def test_offset_velocity_in_moving_coordinates_matches_finite_differences(observer, fallback):
    full = PlanarDualArm()
    model = (SimpleNamespace(joint_names=full.joint_names, pose=full.pose, jacobian=full.jacobian)
             if fallback else full)
    offset = [.27, -.12, .04]
    point = FramePoint("right_ee", offset, relative_to=observer)
    offset[0] = -10.
    assert point.offset == (.27, -.12, .04)

    def expected(q):
        pose = full.pose(q, "right_ee")
        p = pose.translation + pose.rotation @ point.offset
        if observer is None:
            return p
        ref = full.pose(q, observer)
        return ref.rotation.T @ (p - ref.translation)

    q = np.array([.25, .75, -.2, -.6, .4, .12])
    position, jacobian = point.kinematics(model, q)
    eps = 1e-6
    numeric = np.column_stack([(expected(q + d) - expected(q - d))/(2*eps)
                               for d in np.eye(6)*eps])
    np.testing.assert_allclose(position, expected(q), atol=1e-14)
    np.testing.assert_allclose(jacobian, numeric, atol=1e-9)


def test_multiple_local_and_relative_points_share_frames_and_preserve_input_order():
    model = PlanarDualArm()
    state = RobotState([.2, -.7, .4, .1, .4, -.5], np.zeros(6))
    points = ("left_ee", FramePoint("right_ee", (.17, 0., 0.)),
              FramePoint("left_ee", (0., -.15, 0.), relative_to="right_ee"))
    p = FrameTrackingMPC(model, points, horizon=8, frame_weights=[1., .1, 10.])
    goal = state.q + [.05, -.12, .09, -.08, .04, .12]
    poses = [model.pose(goal, f) for f in ("left_ee", "right_ee")]
    left, right = poses
    targets = [left.translation, right.translation + .17*right.rotation[:, 0],
               right.rotation.T @ (left.translation - .15*left.rotation[:, 1] - right.translation)]
    actual = p.solve_positions(state, targets, posture=goal)
    assert actual.plan is not None and p.frames == points
    p.reset()
    from_joint = p.solve(state, goal)
    np.testing.assert_allclose(actual.plan.velocities, from_joint.plan.velocities, atol=1e-7)
    with pytest.raises(ValueError, match="distinct"):
        FrameTrackingMPC(model, ("left_ee", FramePoint("left_ee")))


@pytest.mark.parametrize("args", [
    ("",), ("x", [.1]), ("x", [1j, 0., 0.]), ("x", [1., np.nan, .3]),
    ("x", [0.]*3, 3), ("x", [0.]*3, ""),
])
def test_frame_point_validation(args):
    with pytest.raises(ValueError):
        FramePoint(*args)


def test_invalid_model_batch_outputs_are_rejected():
    model = PlanarDualArm()
    p = FrameTrackingMPC(model, FramePoint("left_ee", (.1, 0., 0.)))
    state = RobotState(np.zeros(6), np.zeros(6))
    for invalid in (np.zeros((1, 1, 6)), np.full((1, 1, 3, 3), np.inf)):
        model.frame_kinematics = lambda *args, **kwargs: (np.zeros((1, 1, 3)), invalid, None)
        with pytest.raises(ValueError, match="rotation"):
            p.solve(state, state.q)


def test_frame_trajectory_snapshots_each_sample_and_replans_on_replacement():
    model = LinearModel()
    start = RobotState([.1, -.1], [0., 0.], 3.)
    planner = FrameTrackingMPC(model, "tool", dt=.05, horizon=4)
    manager = MPCReferenceManager(planner, planner.limits)
    stamps = []
    scratch = np.empty((1, 3))

    def curves(stamp):
        stamps.append(stamp)
        scratch[:] = [[stamp*.1, (stamp - 3.)**2, .6]]
        return scratch

    path = FrameTrajectory(curves)
    result = manager.update(start, path, .02)
    assert result.replanned
    scratch[:] = 1e5
    np.testing.assert_allclose(stamps, [3.05, 3.1, 3.15, 3.2])
    expected = FrameTrackingMPC(model, "tool", dt=.05, horizon=4).solve_positions(
        start, [[[t*.1, (t - 3.)**2, .6]] for t in stamps]
    )
    np.testing.assert_allclose(manager.plan.velocities, expected.plan.velocities, atol=1e-10)
    state = RobotState(*manager.plan.sample(3.02), 3.02)
    assert manager.update(state, path, .02).reason == "reused"
    assert len(stamps) == 4
    replacement = FrameTrajectory(curves)
    assert manager.update(state, replacement, .02).reason == "goal_changed"
    np.testing.assert_allclose(stamps[4:], [3.07, 3.12, 3.17, 3.22])
    bad = manager.update(state, FrameTrajectory(lambda _: np.zeros((2, 3))), .02)
    assert not bad.success and "point counts" in bad.solver.detail and manager.plan is None
    assert manager.update(state, path, .02).replanned


def test_reordering_keeps_frame_trajectory_and_maps_joint_posture():
    model = LinearModel()
    order = JointOrder(("b", "a"), model.joint_names)
    state = RobotState([.1, -.5], [.1, -.2], .2)
    posture = [.2, -.4]
    path = FrameTrajectory(lambda t: [[.3, .2 + .1*t, .4], [.1, -.5, .7]])
    p = FrameTrackingMPC(model, ("hand", "tool"))
    result = ReorderedPlanner(p, order).solve_positions(state, path, posture=posture)
    p.reset()
    reference = p.solve_positions(order.state_to_backend(state), path, posture=order.to_backend(posture))
    np.testing.assert_array_equal(result.solver.x, reference.solver.x)
    np.testing.assert_array_equal(result.plan.velocities, reference.plan.velocities[:, ::-1])
    np.testing.assert_array_equal(result.plan.positions, reference.plan.positions[:, ::-1])


def test_frame_trajectory_rejects_unsupported_planners_and_malformed_knots():
    limits = LinearModel.limits
    for p in (JointMPC(limits), ReorderedPlanner(JointMPC(limits), JointOrder(("a", "b"), ("b", "a")))):
        manager = MPCReferenceManager(p, limits)
        path = FrameTrajectory(lambda _: pytest.fail("unexpected sampler call"))
        reply = manager.update(RobotState([0., 0.], [0., 0.]), path, .02)
        assert not reply.success and reply.solver.status == "error" and manager.plan is None
    with pytest.raises(TypeError):
        FrameTrajectory(np.zeros((1, 3)))
    for value in (np.zeros((0, 3)), [.1, .2, .3], [[.1, .2]], [[.1, .2, np.nan]], [[1j]*3]):
        with pytest.raises(ValueError):
            FrameTrajectory(lambda _: value).sample(.05)
    for stamp in (-.02, np.nan, np.inf):
        with pytest.raises(ValueError):
            FrameTrajectory(lambda _: pytest.fail("invalid time")).sample(stamp)
