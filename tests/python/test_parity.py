import numpy as np
import os
import pytest

from wholebodyx import JointLimits, JointMPC, KinematicWBC, LinearTask, RobotState


def test_native_python_formulations_and_solutions(backend):
    if backend[0] is KinematicWBC:
        return
    from wholebodyx.native import NativeMPC, NativeWBC
    rng = np.random.default_rng(17)
    bounds = JointLimits(np.full(3, -2), np.full(3, 2), np.ones(3), np.full(3, 3))
    for _ in range(8):
        state = RobotState(rng.uniform(-1, 1, 3), rng.uniform(-0.2, 0.2, 3))
        task = LinearTask(rng.normal(size=(4, 3)), rng.normal(size=4), [1, 2, 3, 4])
        cpp, python = NativeWBC(bounds, smoothing=0.2), KinematicWBC(bounds, smoothing=0.2)
        a, b = cpp.formulate(state, [task], 0.02), python.formulate(state, [task], 0.02)
        for field in ("hessian", "gradient", "constraint", "lower", "upper"):
            np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=1e-12)
        np.testing.assert_allclose(cpp.step(state, [task], 0.02).command.velocity,
                                   python.step(state, [task], 0.02).command.velocity, atol=2e-6)
        goal = rng.uniform(-1, 1, 3)
        cpp_m, py_m = NativeMPC(bounds, horizon=5), JointMPC(bounds, horizon=5)
        a, b = cpp_m.formulate(state, goal), py_m.formulate(state, goal)
        for field in ("hessian", "gradient", "constraint", "lower", "upper"):
            np.testing.assert_allclose(getattr(a, field), getattr(b, field), atol=1e-12)
        np.testing.assert_allclose(cpp_m.solve(state, goal).plan.positions,
                                   py_m.solve(state, goal).plan.positions, atol=2e-6)


@pytest.mark.parametrize("scale", [1., 2.**28])
def test_native_wbc_diagnostics_are_independent_snapshots(scale):
    pytest.importorskip("wholebodyx_native")
    from wholebodyx.native import NativeWBC

    bounds = JointLimits([-2., -2.], [2., 2.], [1., 1.])
    controller = NativeWBC(bounds, regularization=1.)
    state = RobotState([0., 0.], [0., 0.])
    task = LinearTask([[1., 1.], [1., 0.], [0., 1.]], [0., 4., .1 / scale], [scale] * 3)
    result = controller.step(state, [task], .1)
    assert result.solver.success and result.command is not None
    velocity, solution = result.command.velocity, result.solver.x
    expected = velocity.copy()
    np.testing.assert_array_equal(solution, expected)
    assert not np.shares_memory(velocity, solution)
    assert not velocity.flags.writeable and not solution.flags.writeable
    solution.shape = (2, 1)
    solution.setflags(write=True)
    solution[:] = np.nan
    np.testing.assert_array_equal(velocity, expected)
    controller.reset()
    repeated = controller.step(state, [task], .1)
    np.testing.assert_allclose(repeated.solver.x, expected, rtol=0., atol=1e-6)

    bad_state = RobotState([3., 0.], [0., 0.])
    rejected = controller.step(bad_state, [task], .1)
    assert rejected.command is None and rejected.solver.x is None


def test_braking_boundary_formulations_and_commands_match(backend):
    if backend[0] is KinematicWBC:
        return
    from wholebodyx.native import NativeWBC

    bounds = JointLimits([-1] * 3, [1] * 3, [1, 1, .4], [1, 1, 2])
    state = RobotState([-.96, .96, .99], [-.3, .3, 0])
    tasks = [LinearTask([[1, 1, 0], [0, 1, 1], [1, 0, 1]], [0, .6, -.2])]
    cpp, python = NativeWBC(bounds), KinematicWBC(bounds)
    for _ in range(30):
        a, b = cpp.formulate(state, tasks, .1), python.formulate(state, tasks, .1)
        np.testing.assert_allclose(a.lower, b.lower, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a.upper, b.upper, atol=1e-12, rtol=0)
        actual, expected = cpp.step(state, tasks, .1), python.step(state, tasks, .1)
        assert actual.command is not None and expected.command is not None
        np.testing.assert_allclose(actual.command.velocity, expected.command.velocity, atol=2e-6, rtol=0)
        state = RobotState(state.q + .1 * expected.command.velocity, expected.command.velocity, state.stamp + .1)


def test_native_condensed_storage_is_linear_in_joints_without_changing_dense_diagnostics(backend):
    if backend[0] is KinematicWBC:
        return
    from wholebodyx.native import NativeMPC
    sizes = []
    for joints in (6, 12):
        bounds = JointLimits([-2] * joints, [2] * joints, [1] * joints, [4] * joints)
        planner = NativeMPC(bounds, horizon=30)
        if planner.fixed_matrix_bytes is None:
            if os.environ.get("WBX_REQUIRE_NATIVE") == "1":
                pytest.fail("native storage diagnostics require a rebuilt extension")
            pytest.skip("installed native wheel predates compressed MPC storage")
        sizes.append(planner.fixed_matrix_bytes)
        problem = planner.formulate(RobotState(np.zeros(joints), np.zeros(joints)), np.full(joints, .3))
        assert isinstance(problem.hessian, np.ndarray) and isinstance(problem.constraint, np.ndarray)
        # CSC stores row/column indices too; at six joints their overhead is
        # material even though zero matrix values have been eliminated.
        assert planner.fixed_matrix_bytes < .15 * (problem.hessian.nbytes + problem.constraint.nbytes)
    assert sizes[1] < 2.001 * sizes[0]
