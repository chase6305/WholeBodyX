"""Named joint permutations at a fixed-base controller/planner boundary.

Only joint order changes: units, signs, task rows and coordinate frames do not.
QPResult.x remains in the wrapped solver's decision-variable order.
"""

from dataclasses import dataclass, field

import numpy as np

from .mpc import JointPlan, JointTrajectory, PlanResult
from .qp import QPResult, _real_qp_array
from .types import JointLimits, LinearTask, RobotState, VelocityCommand, array
from .wbc import ControlResult


def _names(values, label):
    if isinstance(values, str):
        raise ValueError(f"{label} must be a sequence of joint names")
    values = tuple(values)
    if not values or any(
        not isinstance(name, str) or not name or name.strip() != name for name in values
    ):
        raise ValueError(
            f"{label} must contain nonempty joint names without surrounding whitespace"
        )
    if len(set(values)) != len(values):
        raise ValueError(f"{label} contains duplicate joint names")
    return values


@dataclass(frozen=True)
class JointOrder:
    model_names: tuple[str, ...]
    backend_names: tuple[str, ...]
    _forward: tuple[int, ...] = field(init=False, repr=False)
    _inverse: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        model = _names(self.model_names, "model_names")
        backend = _names(self.backend_names, "backend_names")
        if set(model) != set(backend):
            missing, extra = sorted(set(model) - set(backend)), sorted(set(backend) - set(model))
            raise ValueError(f"joint name sets differ: missing={missing}, extra={extra}")
        indices = {name: i for i, name in enumerate(model)}
        forward = tuple(indices[name] for name in backend)
        inverse = tuple(int(i) for i in np.argsort(forward))
        for name, value in (
            ("model_names", model),
            ("backend_names", backend),
            ("_forward", forward),
            ("_inverse", inverse),
        ):
            object.__setattr__(self, name, value)

    def _map(self, values, indices):
        values = np.asarray(values, dtype=float)
        if values.ndim not in (1, 2) or values.shape[-1] != len(indices):
            raise ValueError("expected a joint vector or matrix with joints along its last axis")
        # np.take already gives the mapped values an independent buffer.
        mapped = np.take(values, indices, axis=-1)
        if not np.isfinite(mapped).all():
            raise ValueError(f"joint values must be a finite {values.ndim}-D array")
        mapped.setflags(write=False)
        return mapped

    def to_backend(self, values):
        """Map a model-order vector or joint columns to backend order; returns a copy."""
        return self._map(values, self._forward)

    def to_model(self, values):
        return self._map(values, self._inverse)

    def state_to_backend(self, state):
        return RobotState(self.to_backend(state.q), self.to_backend(state.v), state.stamp)

    def state_to_model(self, state):
        return RobotState(self.to_model(state.q), self.to_model(state.v), state.stamp)

    def limits_to_backend(self, limits):
        acceleration = (
            self.to_backend(limits.acceleration) if limits.acceleration is not None else None
        )
        return JointLimits(
            self.to_backend(limits.lower),
            self.to_backend(limits.upper),
            self.to_backend(limits.velocity),
            acceleration,
        )

    def task_to_backend(self, task):
        if not isinstance(task, LinearTask):
            from .interval_task import IntervalTask
            if isinstance(task, IntervalTask):
                return IntervalTask(self.to_backend(task.jacobian), task.lower, task.upper, task.weight)
        return LinearTask(self.to_backend(task.jacobian), task.target_velocity, task.weight)

    def constraint_to_backend(self, constraint):
        from .constrained_wbc import VelocityConstraint
        if not isinstance(constraint, VelocityConstraint):
            raise TypeError("expected a VelocityConstraint")
        return VelocityConstraint(self.to_backend(constraint.jacobian), constraint.lower, constraint.upper)

    def constraint_to_model(self, constraint):
        from .constrained_wbc import VelocityConstraint
        if not isinstance(constraint, VelocityConstraint):
            raise TypeError("expected a VelocityConstraint")
        return VelocityConstraint(self.to_model(constraint.jacobian), constraint.lower, constraint.upper)

    def command_to_model(self, command):
        return VelocityCommand(self.to_model(command.velocity), command.stamp, command.valid_until)

    def plan_to_model(self, plan):
        return JointPlan(
            self.to_model(plan.positions), self.to_model(plan.velocities), plan.stamp, plan.dt
        )


def _solver_snapshot(result):
    if not isinstance(result, QPResult):
        raise ValueError("joint-order adapter requires a QPResult")
    x = array(result.x, 1, "solver decision vector") if result.x is not None else None
    if result.status == "solved" and (x is None or not x.size):
        raise ValueError("solved result must contain a decision vector")
    return QPResult(result.status, x, result.iterations, result.violation, result.detail)


class ReorderedController:
    """Wrap a Controller already constructed with backend-order limits/settings."""

    def __init__(self, controller, order):
        if not isinstance(order, JointOrder):
            raise TypeError("order must be a JointOrder")
        if not all(callable(getattr(controller, name, None)) for name in ("reset", "step")):
            raise TypeError("controller must implement reset and step")
        self.controller, self.order = controller, order

    def reset(self):
        self.controller.reset()

    def _constraint_options(self, constraints):
        rows = [self.order.constraint_to_backend(item) for item in constraints]
        return {"constraints": rows} if rows else {}

    def step(self, state, tasks, dt, *, constraints=()):
        result = self.controller.step(
            self.order.state_to_backend(state),
            [self.order.task_to_backend(task) for task in tasks],
            dt, **self._constraint_options(constraints),
        )
        return self._control_result(result)

    def step_levels(self, state, levels, dt, *, constraints=()):
        """Preserve task priority groups when the controller supports them."""
        method = getattr(self.controller, "step_levels", None)
        if not callable(method):
            raise TypeError("wrapped controller does not support step_levels")
        tasks = [[self.order.task_to_backend(task) for task in level] for level in levels]
        return self._control_result(method(
            self.order.state_to_backend(state), tasks, dt, **self._constraint_options(constraints)
        ))

    def _control_result(self, result):
        if not isinstance(result, ControlResult):
            raise ValueError("wrapped controller must return ControlResult")
        solver = _solver_snapshot(result.solver)
        if not solver.success:
            if result.command is not None:
                raise ValueError("failed controller returned a command")
            return ControlResult(solver)
        if not isinstance(result.command, VelocityCommand):
            raise ValueError("solved controller must return VelocityCommand")
        return ControlResult(solver, self.order.command_to_model(result.command))


class ReorderedPlanner:
    """Wrap a Planner already constructed with backend-order limits/settings."""

    def __init__(self, planner, order):
        if not isinstance(order, JointOrder):
            raise TypeError("order must be a JointOrder")
        if not all(callable(getattr(planner, name, None)) for name in ("reset", "solve")):
            raise TypeError("planner must implement reset and solve")
        self.planner, self.order = planner, order

    def reset(self):
        self.planner.reset()

    def solve(self, state, goal):
        goal = array(goal, 1, "goal")
        result = self.planner.solve(self.order.state_to_backend(state), self.order.to_backend(goal))
        return self._plan_result(result)

    def solve_trajectory(self, state, targets):
        """Map joint columns at every knot of a supported preview planner."""
        method = getattr(self.planner, "solve_trajectory", None)
        if not callable(method):
            raise TypeError("wrapped planner does not support solve_trajectory")
        if isinstance(targets, JointTrajectory):
            mapped = JointTrajectory(lambda stamp: self.order.to_backend(targets.sample(stamp)))
        else:
            mapped = self.order.to_backend(_real_qp_array(targets, 2, "targets"))
        result = method(self.order.state_to_backend(state), mapped)
        return self._plan_result(result)

    def solve_positions(self, state, positions, *, posture=None):
        """Reorder only joint values, preserving point coordinates and order."""
        method = getattr(self.planner, "solve_positions", None)
        if not callable(method):
            raise ValueError("wrapped planner does not support solve_positions")
        settings = {}
        if posture is not None:
            settings["posture"] = self.order.to_backend(_real_qp_array(posture, 1, "posture"))
        result = method(self.order.state_to_backend(state), positions, **settings)
        return self._plan_result(result)

    def command(self, state):
        """Apply a planner's feedback in backend order and return model velocities."""
        method = getattr(self.planner, "command", None)
        if not callable(method):
            raise TypeError("wrapped planner does not provide feedback commands")
        return self.order.command_to_model(method(self.order.state_to_backend(state)))

    def velocity_constraint(self, state):
        """Preserve constraint rows while mapping joint columns to model order."""
        method = getattr(self.planner, "velocity_constraint", None)
        if not callable(method):
            raise TypeError("wrapped planner does not provide velocity constraints")
        return self.order.constraint_to_model(method(self.order.state_to_backend(state)))

    def _plan_result(self, result):
        if not isinstance(result, PlanResult):
            raise ValueError("wrapped planner must return PlanResult")
        solver = _solver_snapshot(result.solver)
        if not solver.success:
            if result.plan is not None:
                raise ValueError("failed planner returned a plan")
            return PlanResult(solver)
        if not isinstance(result.plan, JointPlan):
            raise ValueError("solved planner must return JointPlan")
        return PlanResult(solver, self.order.plan_to_model(result.plan))
