"""Adapters from the optional extension to the pure Python data contracts."""

import numpy as np

from .corridor import JointCorridor, _Viability
from .minimax_mpc import MinimaxJointMPC
from .mpc import JointPlan, PlanResult, _JointGrid, _MPCSettings
from .qp import QPResult, QuadraticProgram, _immutable, _real_qp_array
from .types import VelocityCommand, array
from .wbc import ControlResult, _validate_cost_weights
from ._solver_execution import OSQP_EXECUTION_LOCK


def _extension():
    try:
        import wholebodyx_native
    except (ImportError, OSError) as exc:
        raise ImportError(
            f"Cannot load wholebodyx-native: {exc}. Build/install the matching native wheel; see README.md"
        ) from exc
    required = ("JointLimits", "RobotState", "LinearTask", "JointPlan", "KinematicWBC", "JointMPC")
    missing = [name for name in required if not hasattr(wholebodyx_native, name)]
    if missing:
        raise ImportError(
            f"Incompatible wholebodyx-native: missing {', '.join(missing)}; rebuild the native wheel"
        )
    return wholebodyx_native


def _limits(module, limits):
    acceleration = limits.acceleration if limits.acceleration is not None else np.empty(0)
    return module.JointLimits(limits.lower, limits.upper, limits.velocity, acceleration)


def _sparse_extension():
    module = _extension()
    if not hasattr(module, "SparseJointMPC"):
        raise ImportError(
            "Incompatible wholebodyx-native: missing SparseJointMPC; rebuild the native wheel"
        )
    return module


def _minimax_extension():
    module = _extension()
    if not all(hasattr(module, name) for name in ("JointCorridor", "MinimaxJointMPC")):
        raise ImportError("Incompatible wholebodyx-native: missing minimax support; rebuild the native wheel")
    return module


def _state(module, state):
    return module.RobotState(state.q, state.v, state.stamp)


def _result(result, command=None):
    if not result.success:
        solution = None
    elif command is None:
        solution = array(result.x, 1, "solution")
    else:
        # KinematicWBC copies the accepted, bound-corrected solution into
        # the command. VelocityCommand already validated that vector. Keep
        # the diagnostic snapshot independent, including its array metadata.
        solution = command.velocity.copy()
        solution.setflags(write=False)
    return QPResult(
        result.status,
        solution,
        result.iterations,
        result.violation,
        result.detail,
    )


def _problem(native_problem):
    return QuadraticProgram(
        native_problem.hessian,
        native_problem.gradient,
        native_problem.constraint,
        native_problem.lower,
        native_problem.upper,
    )


class NativeWBC:
    def __init__(self, limits, regularization=1e-6, smoothing=0.0):
        regularization, smoothing = _validate_cost_weights(regularization, smoothing)
        self._module = _extension()
        self._impl = self._module.KinematicWBC(
            _limits(self._module, limits), regularization, smoothing
        )

    def reset(self):
        self._impl.reset()

    def _tasks(self, tasks):
        return [
            self._module.LinearTask(task.jacobian, task.target_velocity, task.weight)
            for task in tasks
        ]

    def formulate(self, state, tasks, dt):
        return _problem(self._impl.formulate(_state(self._module, state), self._tasks(tasks), dt))

    def step(self, state, tasks, dt):
        native_state = _state(self._module, state)
        native_tasks = self._tasks(tasks)
        with OSQP_EXECUTION_LOCK:
            native_result = self._impl.step(native_state, native_tasks, dt)
        native_command = native_result.command
        command = (
            VelocityCommand(
                native_command.velocity, native_command.stamp, native_command.valid_until
            )
            if native_command is not None
            else None
        )
        return ControlResult(_result(native_result.solver, command), command)


def _plan_result(native_result):
    plan = native_result.plan
    if plan is not None:
        plan = JointPlan(plan.positions, plan.velocities, plan.stamp, plan.dt)
    return PlanResult(_result(native_result.solver), plan)


class _NativeMPC:
    """Share reset, result conversion and storage diagnostics."""

    @property
    def fixed_matrix_bytes(self):
        """Return fixed native model storage. Older wheels return None."""
        return getattr(self._impl, "fixed_matrix_bytes", None)

    def reset(self):
        self._impl.reset()

    def solve(self, state, goal):
        native_state = _state(self._module, state)
        with OSQP_EXECUTION_LOCK:
            native_result = self._impl.solve(native_state, goal)
        return _plan_result(native_result)


class NativeMPC(_NativeMPC):
    def __init__(
        self,
        limits,
        horizon=15,
        dt=0.1,
        tracking_weight=10.0,
        control_weight=0.1,
        terminal_weight=30.0,
    ):
        _MPCSettings(limits, horizon, dt, tracking_weight, control_weight, terminal_weight)
        self._module = _extension()
        self._impl = self._module.JointMPC(
            _limits(self._module, limits),
            horizon,
            dt,
            tracking_weight,
            control_weight,
            terminal_weight,
        )

    def formulate(self, state, goal):
        return _problem(self._impl.formulate(_state(self._module, state), goal))


class NativeSparseMPC(_NativeMPC):
    """C++ uncondensed MPC; matrix storage and parameter updates stay sparse.

    This optional feature requires a native wheel exposing SparseJointMPC.
    Older wheels can still provide NativeMPC and NativeWBC independently.
    """

    def __init__(
        self,
        limits,
        horizon=15,
        dt=0.1,
        tracking_weight=10.0,
        control_weight=0.1,
        terminal_weight=30.0,
    ):
        self._settings = _MPCSettings(
            limits, horizon, dt, tracking_weight, control_weight, terminal_weight
        )
        self._module = _sparse_extension()
        self._impl = self._module.SparseJointMPC(
            _limits(self._module, self.limits),
            self.horizon,
            self.dt,
            self.tracking_weight,
            self.control_weight,
            self.terminal_weight,
        )

    limits = property(lambda self: self._settings.limits)
    horizon = property(lambda self: self._settings.horizon)
    dt = property(lambda self: self._settings.dt)
    tracking_weight = property(lambda self: self._settings.tracking_weight)
    control_weight = property(lambda self: self._settings.control_weight)
    terminal_weight = property(lambda self: self._settings.terminal_weight)

    def formulate(self, state, goal):
        from .sparse_qp import SparseQuadraticProgram

        native_problem = self._impl.formulate(_state(self._module, state), goal)
        return SparseQuadraticProgram(
            native_problem.hessian,
            native_problem.gradient,
            native_problem.constraint,
            native_problem.lower,
            native_problem.upper,
        )


class NativeJointCorridor(JointCorridor):
    """Read-only native feedback windows with the same CorridorWBC contract."""

    def __init__(self, limits, lower, upper, dt, *, stamp=0., disturbance=0.):
        lower = _real_qp_array(lower, 2, "corridor lower")
        upper = _real_qp_array(upper, 2, "corridor upper")
        grid = _Viability(_JointGrid(limits, len(lower), dt), disturbance)
        module = _minimax_extension()
        impl = module.JointCorridor(_limits(module, grid.settings.limits), lower, upper,
                                    grid.settings.dt, stamp, grid.disturbance)
        self._attach(grid, module, impl)

    @classmethod
    def _from_impl(cls, grid, module, impl):
        result = cls.__new__(cls)
        result._attach(grid, module, impl)
        return result

    def _attach(self, grid, module, impl):
        self._grid, self._module, self._impl = grid, module, impl
        self._stamp = impl.stamp
        self._lower, self._upper = _immutable(impl.lower), _immutable(impl.upper)

    def velocity_bounds(self, state):
        return self._impl.velocity_bounds(_state(self._module, state))


class NativeMinimaxJointMPC(MinimaxJointMPC):
    """C++ minimax projection with a snapshot of the solved feedback corridor."""

    def __init__(self, limits, horizon=15, dt=.1, *, disturbance=0., error_profile=None,
                 error_limit=None):
        self._impl = None
        super().__init__(limits, horizon, dt, disturbance=disturbance, error_profile=error_profile,
                         error_limit=error_limit)
        self._module = _minimax_extension()
        self._impl = self._module.MinimaxJointMPC(
            _limits(self._module, self.limits), self.horizon, self.dt,
            self.disturbance, self.error_profile,
            np.empty((0, 0)) if self.error_limit is None else self.error_limit
        )

    def reset(self):
        super().reset()
        if self._impl is not None:
            self._impl.reset()

    def _solve(self, state, targets):
        result = _plan_result(self._impl.solve_trajectory(_state(self._module, state), targets))
        if result.plan is not None:
            self._radii = _immutable(self._impl.error_bounds)
            self._corridor = NativeJointCorridor._from_impl(
                self._grid, self._module, self._impl.corridor
            )
        return result

    def command(self, state):
        out = self._impl.command(_state(self._module, state))
        return VelocityCommand(out.velocity, out.stamp, out.valid_until)
