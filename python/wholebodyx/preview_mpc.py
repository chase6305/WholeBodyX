"""Joint-space preview objectives and velocity parameterizations."""

from dataclasses import replace

import numpy as np
from scipy import sparse

from .mpc import PlanResult, _JointMPC, _MPCSettings, _time_window
from .qp import OSQPSolver, QPResult, _real_qp_array
from .sparse_qp import _SparseFixedQP, _sparse_template_bytes
from .types import array, positive


def _default_blocks(horizon):
    """Keep the first three decisions independent, then hold three steps."""
    head = min(3, horizon)
    count, tail = divmod(horizon - head, 3)
    return (1,) * head + (3,) * count + ((tail,) if tail else ())


class _PreviewJointMPC(_JointMPC):
    """Condense q_1..q_N into a sequence of constant velocity blocks.

    The solver decision has one row per block, in time-major order. The
    JointPlan always contains every original interval, including held ones.
    """

    def __init__(self, settings, solver, *, blocks=None, slew_weight=0., stop=False):
        self._settings = settings
        self.solver = OSQPSolver() if solver is None else solver
        self._last_plan = None
        self._slew_weight = slew_weight
        self._stop = stop
        try:
            blocks = (1,) * self.horizon if blocks is None else tuple(blocks)
        except TypeError as exc:
            raise ValueError("block lengths must be a sequence") from exc
        if (not blocks or any(isinstance(b, bool) or not isinstance(b, (int, np.integer))
                              or b <= 0 for b in blocks)
                or sum(map(int, blocks)) != self.horizon):
            raise ValueError("block lengths must be positive integers summing to the horizon")
        self._blocks = tuple(map(int, blocks))
        self._starts = np.cumsum(self._blocks) - self._blocks
        self._prepare()

    @property
    def block_lengths(self):
        return self._blocks

    @property
    def fixed_matrix_bytes(self):
        """Storage for the fixed sparse QP matrices and reference map."""
        return _sparse_template_bytes(self._template) + self._reference_map.nbytes

    def _prepare(self):
        n, m = self.horizon, len(self._blocks)
        joints = self.limits.lower.size
        # B[t,b] is the duration of block b elapsed through knot t+1.
        steps = np.arange(1, n + 1)[:, None] - self._starts
        prediction = self.dt * np.clip(steps, 0, self._blocks)
        weights = np.full(n, self.tracking_weight)
        weights[-1] = self.terminal_weight
        self._reference_map = prediction.T * weights
        self._goal_weights = self._reference_map.sum(axis=1, keepdims=True)
        hessian = self._reference_map @ prediction
        # Copy one triangle to avoid asymmetric roundoff at long horizons.
        hessian = np.triu(hessian) + np.triu(hessian, 1).T
        hessian.flat[::m+1] += self.control_weight * np.asarray(self._blocks)
        difference = np.eye(m) - np.eye(m, k=-1)
        if self._slew_weight:
            hessian += self._slew_weight * (difference.T @ difference)
        # Position is monotone within a block. Check each block end and
        # also knot 1 in case the measured position started outside the box.
        knots = np.unique(np.r_[0, np.cumsum(self._blocks) - 1])
        rows = [np.eye(m), prediction[knots]]
        velocity = np.tile(self.limits.velocity, m)
        if self._stop:
            velocity[-joints:] = 0.
        lower = [-velocity, np.tile(self.limits.lower, len(knots))]
        upper = [velocity, np.tile(self.limits.upper, len(knots))]
        self._position_rows = slice(m*joints, (m + len(knots))*joints)
        if self.limits.acceleration is not None:
            # The first interval after a switch has only dt to change
            # velocity, even when the new command is held for many steps.
            rows.append(difference)
            bound = np.tile(self.dt * self.limits.acceleration, m)
            lower.append(-bound)
            upper.append(bound)
        constraint = sparse.kron(np.vstack(rows), sparse.eye(joints), format="csc")
        self._template = _SparseFixedQP.separable(hessian, joints, constraint)
        self._lower, self._upper = np.concatenate(lower), np.concatenate(upper)

    def formulate(self, state, goal):
        """Return the block-velocity QP for a constant joint position goal."""
        goal = _real_qp_array(goal, 1, "goal")
        if goal.shape != state.q.shape:
            raise ValueError("goal and state dimensions differ")
        return self._problem(state, goal)

    def formulate_trajectory(self, state, targets):
        """Track N joint positions at stamp + dt through stamp + N*dt."""
        targets = _real_qp_array(targets, 2, "targets")
        if targets.shape != (self.horizon, state.q.size):
            raise ValueError("targets must have one position per future knot")
        return self._problem(state, targets)

    def _problem(self, state, targets):
        self.limits.check_state(state)
        _time_window(state.stamp, self.dt, self.horizon)
        joints = state.q.size
        lower, upper = self._lower.copy(), self._upper.copy()
        try:
            with np.errstate(over="raise", invalid="raise"):
                error = state.q - targets
                if targets.ndim == 1:
                    gradient = self._goal_weights * error
                else:
                    gradient = self._reference_map @ error
                if self._slew_weight:
                    gradient[0] -= self._slew_weight * state.v
                lower[self._position_rows].reshape(-1, joints)[:] -= state.q
                upper[self._position_rows].reshape(-1, joints)[:] -= state.q
                if self.limits.acceleration is not None:
                    first = slice(self._position_rows.stop, self._position_rows.stop + joints)
                    lower[first] += state.v
                    upper[first] += state.v
        except FloatingPointError as exc:
            raise ValueError("nonfinite preview vectors") from exc
        return self._template.problem(gradient.ravel(), lower, upper)

    def solve(self, state, goal):
        return self._solve(state, self.formulate(state, goal))

    def solve_trajectory(self, state, targets):
        """Solve for the supplied future knots without modifying the targets."""
        return self._solve(state, self.formulate_trajectory(state, targets))

    def _solve(self, state, problem):
        warm = self._warm_velocities(state)
        if warm is not None:
            if len(self._blocks) < self.horizon:
                warm = warm[self._starts]
            warm = warm.ravel()
        result = self.solver.solve(problem, warm_start=warm)
        if not result.success:
            return PlanResult(result)
        decision = np.asarray(result.x)
        if (decision.shape != problem.gradient.shape or np.iscomplexobj(decision)
                or not np.isfinite(decision).all()):
            return PlanResult(QPResult("error", iterations=result.iterations,
                                       detail="invalid preview solution"))
        if self._stop:
            if np.max(np.abs(decision[-state.q.size:])) > 1e-6:
                return PlanResult(QPResult("error", iterations=result.iterations,
                                           detail="terminal velocity is not zero"))
            # Make rest exact before the physical checks, including slew.
            decision = decision.copy()
            decision[-state.q.size:] = 0.
            decision.setflags(write=False)
        else:
            decision = array(decision, 1, "block velocities")
        if len(self._blocks) == self.horizon:
            return self._plan_result(state, replace(result, x=decision))
        blocks = decision.reshape(-1, state.q.size)
        velocities = np.repeat(blocks, self._blocks, axis=0).ravel()
        checked = self._plan_result(state, replace(result, x=velocities))
        if checked.plan is None:
            return checked
        return PlanResult(replace(result, x=decision), checked.plan)


class SmoothJointMPC(_PreviewJointMPC):
    """Penalize velocity changes, starting at the measured velocity."""

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None, *, slew_weight=1.):
        settings = _MPCSettings(limits, horizon, dt, tracking_weight, control_weight, terminal_weight)
        super().__init__(settings, solver, slew_weight=positive(slew_weight, "slew weight"))

    @property
    def slew_weight(self):
        return self._slew_weight


class MoveBlockingMPC(_PreviewJointMPC):
    """Optimize one velocity per block while tracking every prediction knot."""

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None, *, block_lengths=None):
        settings = _MPCSettings(limits, horizon, dt, tracking_weight, control_weight, terminal_weight)
        blocks = _default_blocks(settings.horizon) if block_lengths is None else block_lengths
        super().__init__(settings, solver, blocks=blocks)


class StoppingJointMPC(_PreviewJointMPC):
    """Require a zero last command so the plan can be extended at rest."""

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None):
        settings = _MPCSettings(limits, horizon, dt, tracking_weight, control_weight, terminal_weight)
        super().__init__(settings, solver, stop=True)
