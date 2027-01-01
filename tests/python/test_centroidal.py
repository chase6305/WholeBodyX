"""Analytic model, continuous support and closed-loop checks for CoM preview."""
import numpy as np
import pytest

from wholebodyx.centroidal import CoMPlan, CoMPreviewMPC

SUPPORT = [[-.10, -.20], [.10, -.20], [.10, .20], [-.10, .20]]


def test_stationary_equilibrium_and_immutable_plan():
    mpc = CoMPreviewMPC(SUPPORT, .95)
    plan = mpc.plan([.01, .02], [0, 0], [0, 0], np.tile([.01, .02], (20, 1)))
    np.testing.assert_allclose(plan.jerks, 0, atol=1e-7)
    np.testing.assert_allclose(plan.zmp, np.tile([.01, .02], (21, 1)), atol=1e-8)
    with pytest.raises(ValueError):
        plan.states[0, 0, 0] = 3
    for stamp in (-.1, 2., float("nan")):
        with pytest.raises(ValueError):
            plan.sample(stamp)


def test_numpy_single_precision_plan_clock_and_sampling():
    stamp, dt = np.float32(1e8), np.float32(.1)
    states = np.zeros((4, 3, 2))
    states[:, 0] = np.arange(4)[:, None] * float(dt)
    states[:, 1] = 1.
    plan = CoMPlan(states, np.zeros((3, 2)), stamp, dt, np.float32(.95), np.float32(9.81))
    for name in ("stamp", "dt", "height", "gravity"):
        assert type(getattr(plan, name)) is float
    np.testing.assert_array_equal(plan.sample(stamp)[0], [0., 0.])
    sample_stamp = float(stamp) + 1.5 * float(dt)
    np.testing.assert_allclose(plan.sample(sample_stamp)[0], sample_stamp - float(stamp), atol=1e-12)
    with pytest.raises(ValueError):
        plan.sample(float(stamp) + 3 * float(dt))
    mpc = CoMPreviewMPC(SUPPORT, .95, horizon=2, dt=dt)
    planned = mpc.plan([0, 0], [0, 0], [0, 0], np.zeros((2, 2)), stamp=stamp)
    np.testing.assert_allclose(planned.sample(stamp)[0], 0., atol=1e-9)


def test_continuous_zmp_support_and_jerk_dynamics():
    mpc = CoMPreviewMPC(SUPPORT, .95)
    plan = mpc.plan([0., 0.], [0., 0.], [0., 0.], np.tile([.07, .15], (20, 1)))
    for stamp in np.linspace(0., 2., 401, endpoint=False):
        p, v, a = plan.sample(stamp)
        zmp = p - .95 / 9.81 * a
        assert np.max(mpc.normals @ zmp - mpc.offsets) < 1e-6
        h = 1e-6
        if stamp > h:
            before, after = plan.sample(stamp - h), plan.sample(stamp + h)
            np.testing.assert_allclose((after[0] - before[0]) / (2 * h), v, atol=1e-7)
            np.testing.assert_allclose((after[1] - before[1]) / (2 * h), a, atol=1e-7)
    assert np.max(np.abs(plan.jerks)) <= mpc.jerk_limit + 1e-6
    capture = plan.states[-1, 0] + np.sqrt(.95 / 9.81) * plan.states[-1, 1]
    assert np.max(mpc.normals @ capture - mpc.offsets) < 1e-6


def test_unreachable_target_remains_within_support():
    mpc = CoMPreviewMPC(SUPPORT, .95)
    plan = mpc.plan([0, 0], [0, 0], [0, 0], np.tile([1., 1.], (20, 1)))
    assert np.max(mpc.normals @ plan.zmp.T - mpc.offsets[:, None]) < 1e-6
    assert np.linalg.norm(plan.states[-1, 0] - [1, 1]) > .5


def test_infeasible_measured_state_clears_plan():
    mpc = CoMPreviewMPC(SUPPORT, .95)
    mpc.plan([0, 0], [0, 0], [0, 0], np.zeros((20, 2)))
    with pytest.raises(RuntimeError, match="CoM MPC failed"):
        mpc.plan([2, 2], [0, 0], [0, 0], np.zeros((20, 2)))
    assert mpc.last_plan is None
    mpc.reset()
    assert mpc.replans == 0
    mpc.plan([0, 0], [0, 0], [0, 0], np.zeros((20, 2)))


def test_invalid_parameters_and_inconsistent_plan():
    for kwargs in ({"height": -1}, {"height": .9, "dt": 0}, {"height": .9, "horizon": True}):
        with pytest.raises(ValueError):
            CoMPreviewMPC(SUPPORT, **kwargs)
    with pytest.raises(ValueError):
        CoMPreviewMPC([[0, 0], [1, 0], [2, 0]], .95)
    with pytest.raises(ValueError, match="jerk integration"):
        CoMPlan(np.ones((3, 3, 2)), np.zeros((2, 2)), 0., .1, .95, 9.81)



def test_cached_model_settings_and_plan_cannot_be_mutated():
    mpc = CoMPreviewMPC(SUPPORT, .95)
    for key in ("height", "dt", "horizon", "velocity_limit", "gravity"):
        with pytest.raises(AttributeError):
            setattr(mpc, key, 2)
    for value in (mpc.normals, mpc.offsets, mpc.support_vertices):
        with pytest.raises(ValueError):
            value.setflags(write=True)
    plan = mpc.plan([0, 0], [0, 0], [0, 0], np.zeros((20, 2)))
    with pytest.raises(ValueError):
        plan.states.setflags(write=True)
    with pytest.raises(ValueError):
        plan.jerks.setflags(write=True)


@pytest.mark.parametrize("horizon, edges", [(2, 3), (20, 5), (100, 8)])
def test_preview_bound_blocks_and_retained_problems(monkeypatch, horizon, edges):
    angles = .31 + np.arange(edges) * (2 * np.pi / edges)
    support = np.column_stack((.18 * np.cos(angles), .12 * np.sin(angles)))
    mpc = CoMPreviewMPC(support, .83, horizon=horizon, dt=.045,
                        velocity_limit=.27, acceleration_limit=.71, jerk_limit=2.6)
    retained = []
    build = mpc.problem.problem

    def record(gradient, lower, upper):
        retained.append((lower, upper))
        return build(gradient, lower, upper)

    monkeypatch.setattr(mpc.problem, "problem", record)
    initial = np.array([[.004, -.003], [.002, .001], [-.001, .002]])
    targets = np.zeros((horizon, 2))
    mpc.plan(*initial, targets)
    mpc.plan(*-initial, targets)
    for (lower, upper), state in zip(retained, (initial, -initial), strict=True):
        v = (mpc.v_start @ state).ravel()
        a = (mpc.state_start @ state)[:, 2].ravel()
        z = (mpc.z_start @ state) @ mpc.normals.T
        capture = mpc.normals @ (mpc.capture_start @ state)
        np.testing.assert_array_equal(lower, np.r_[
            np.full(2 * horizon, -2.6), -.27 - v, -.71 - a, np.full(z.size + edges, -np.inf)
        ])
        np.testing.assert_array_equal(upper, np.r_[
            np.full(2 * horizon, 2.6), .27 - v, .71 - a,
            (mpc.offsets - z).ravel(), mpc.offsets - capture
        ])


@pytest.mark.parametrize("component", [0, 1, 2])
def test_integration_tolerance_uses_the_observed_state(component):
    states = np.zeros((2, 3, 2))
    states[1, component, 1] = 1e-9
    CoMPlan(states, np.zeros((1, 2)), 0., .1, .8, 9.81)
    states[1, component, 1] = 1.01e-9
    with pytest.raises(ValueError, match="jerk integration"):
        CoMPlan(states, np.zeros((1, 2)), 0., .1, .8, 9.81)


def test_validation_keeps_interior_controls_when_endpoints_are_feasible():
    # Acceleration reverses over a single interval. Both endpoint velocities
    # are zero, but the middle Bernstein control reaches 0.25.
    states = np.zeros((2, 3, 2))
    states[:, 2, 0] = [.5, -.5]
    states[1, 0, 0] = 1 / 12
    plan = CoMPlan(states, np.array([[-1., 0.]]), 0., 1., .8, 9.81)
    wide = np.array(SUPPORT) * 10
    mpc = CoMPreviewMPC(wide, .8, velocity_limit=.2)
    assert mpc.validate_plan(plan) == pytest.approx(.05)


def test_validation_keeps_interior_zmp_controls():
    # Both ZMP knots and terminal capture lie in the support. The two
    # interior cubic controls extend beyond the positive x face.
    states = np.zeros((2, 3, 2))
    states[:, 1, 0] = [.2, -.2]
    states[:, 2, 0] = -.4
    plan = CoMPlan(states, np.zeros((1, 2)), 0., 1., .8, 9.81)
    mpc = CoMPreviewMPC(np.array(SUPPORT) * .8, .8, margin=0.)
    assert mpc.validate_plan(plan) == pytest.approx(.4 * .8 / 9.81 + .2 / 3 - .08)


def test_zmp_map_materializes_an_independent_writable_copy():
    planner = CoMPreviewMPC(SUPPORT, .83, horizon=23)
    assert "zmp_map" not in vars(planner)
    n = planner.horizon
    fixed = planner.problem._constraint[10*n:-len(planner.normals)]
    expected = np.kron(planner.z_control, planner.normals)
    np.testing.assert_array_equal(fixed, expected)
    np.testing.assert_array_equal(planner.zmp_map, expected)
    assert planner.zmp_map is planner.zmp_map
    planner.zmp_map.fill(0.)
    np.testing.assert_array_equal(fixed, expected)


@pytest.mark.parametrize("state", [
    ([0., 0.], [0.], [0., 0.]),
    ([0., 0.], [np.nan, 0.], [0., 0.]),
    (np.zeros((1, 2)),) * 3,
])
def test_state_snapshot_rejects_malformed_input(state):
    planner = CoMPreviewMPC(SUPPORT, .8)
    with pytest.raises(ValueError):
        planner.plan(*state, np.zeros((20, 2)))
    assert planner.replans == 0 and planner.last_plan is None


def test_missing_target_velocity_matches_explicit_zero():
    planner = CoMPreviewMPC(SUPPORT, .8)
    state = ([.01, -.01], np.array([.01, -.02]), (.005, .01))
    targets = np.tile([.02, .005], (20, 1))
    implicit = planner.plan(*state, targets)
    planner.reset()
    explicit = planner.plan(*state, targets, target_velocities=np.zeros_like(targets))
    np.testing.assert_array_equal(implicit.jerks, explicit.jerks)
    np.testing.assert_array_equal(implicit.states, explicit.states)


def test_interval_jerk_preview_recovers_feasible_trajectory_and_keeps_constraints():
    mpc = CoMPreviewMPC(SUPPORT, .95, horizon=6, jerk_limit=.3)
    jerk = np.array([[.12, -.16], [-.1, .2], [-.17, .08], [.03, -.2], [.14, -.1], [0., .18]])
    # Independently integrate a nonstationary sequence. All three cost terms
    # should vanish together at these feasible targets.
    p, v, a = initial = np.array([[.01, -.01], [.004, .003], [-.01, .01]])
    positions, velocities = [], []
    h = mpc.dt
    for j in jerk:
        p = p + v*h + .5*a*h**2 + j*h**3/6
        v = v + a*h + .5*j*h**2
        a = a + h*j
        positions.append(p)
        velocities.append(v)
    plan = mpc.plan(*initial, positions, target_velocities=velocities, target_jerks=jerk)
    np.testing.assert_allclose(plan.jerks, jerk, atol=1.e-10, rtol=0.)
    base = mpc.plan(*initial, positions, target_velocities=velocities)
    zero = mpc.plan(*initial, positions, target_velocities=velocities, target_jerks=jerk*0.)
    np.testing.assert_array_equal(base.jerks, zero.jerks)
    assert np.max(abs(base.jerks-jerk)) > .01
    saturated = mpc.plan(*initial, positions, target_velocities=velocities, target_jerks=jerk*50.)
    assert np.max(abs(saturated.jerks)) == pytest.approx(mpc.jerk_limit, abs=1.e-6)
    assert mpc.validate_plan(saturated) <= 1.e-6
    for bad in (jerk[:-1], jerk[:, 0], jerk.T, jerk.astype(complex), jerk*np.nan, jerk > 0):
        with pytest.raises(ValueError, match="target jerks"):
            mpc.plan(*initial, positions, target_jerks=bad)
