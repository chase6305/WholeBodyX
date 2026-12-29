"""Joint-space preview objectives and velocity parameterizations."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from scipy import sparse

from .mpc import PlanResult, _JointMPC, _MPCSettings, _preview_positions, _time_window
from .qp import (OSQPSolver, QPResult, _OSQP_SOLVE, _immutable_matrix_key,
                 _real_qp_array, _same_immutable_key)
from .sparse_qp import _SparseFixedQP, _sparse_template_bytes
from .types import array, positive


def _default_blocks(horizon):
    """Keep the first three decisions independent, then hold three steps."""
    head = min(3, horizon)
    count, tail = divmod(horizon - head, 3)
    return (1,) * head + (3,) * count + ((tail,) if tail else ())


def _block_lengths(horizon, values):
    if values is None:
        return _default_blocks(horizon)
    try:
        blocks = tuple(values)
    except TypeError as exc:
        raise ValueError("block lengths must be a sequence") from exc
    if (not blocks or any(isinstance(b, bool) or not isinstance(b, (int, np.integer))
                          or b <= 0 for b in blocks)
            or sum(map(int, blocks)) != horizon):
        raise ValueError("block lengths must be positive integers summing to the horizon")
    return tuple(map(int, blocks))


# Validate and freeze strategy options before allocating QP matrices or
# spawning a worker. Only immutable numeric settings cross the process boundary.
@dataclass(frozen=True)
class _SmoothSettings(_MPCSettings):
    slew_weight: float = 1.

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "slew_weight", positive(self.slew_weight, "slew weight"))


@dataclass(frozen=True)
class _BlockedSettings(_MPCSettings):
    block_lengths: tuple[int, ...] | None = None

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "block_lengths", _block_lengths(self.horizon, self.block_lengths))


@dataclass(frozen=True)
class _FeedforwardSettings(_MPCSettings):
    feedforward_gain: float = 1.
    slew_weight: float = 0.

    def __post_init__(self):
        super().__post_init__()
        gain = self.feedforward_gain
        if isinstance(gain, bool) or not isinstance(gain, Real) or not 0. <= gain <= 1.:
            raise ValueError("feedforward_gain must be a real scalar in [0, 1]")
        slew = self.slew_weight
        if (isinstance(slew, bool) or not isinstance(slew, Real)
                or not 0. <= slew < float("inf")):
            raise ValueError("slew weight must be finite and nonnegative")
        object.__setattr__(self, "feedforward_gain", float(gain))
        object.__setattr__(self, "slew_weight", float(slew))


class _PreviewJointMPC(_JointMPC):
    """Condense q_1..q_N into a sequence of constant velocity blocks.

    The solver decision has one row per block, in time-major order. The
    JointPlan always contains every original interval, including held ones.
    """

    def __init__(self, settings, solver, *, stop=False):
        self._settings = settings
        # Long holds can amplify a relative stationarity error into
        # substantial velocity error even in a small condensed problem.
        self.solver = (OSQPSolver(eps_abs=1e-9, eps_rel=1e-10, max_iter=4000,
                                  adaptive_rho_interval=100)
                       if solver is None else solver)
        self._default_solver_token = None
        self._banded = None
        if solver is None:
            self._default_solver_token = object()
            self.solver._preview_owner = self._default_solver_token
        self._last_plan = None
        self._stop = stop
        self._slew_weight = getattr(settings, "slew_weight", 0.)
        self._feedforward_gain = getattr(settings, "feedforward_gain", 0.)
        self._blocks = (settings.block_lengths if isinstance(settings, _BlockedSettings)
                        else (1,) * self.horizon)
        self._starts = np.cumsum(self._blocks) - self._blocks
        self._prepare()

    @property
    def block_lengths(self):
        return self._blocks

    @property
    def fixed_matrix_bytes(self):
        """Storage for the fixed sparse QP matrices and reference map."""
        total = _sparse_template_bytes(self._template) + self._reference_map.nbytes
        if self._banded is not None:
            total += self._banded.fixed_matrix_bytes
        return total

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
        """Track N future positions, optionally prefixed by the current target."""
        self.limits.check_state(state)
        knots = _preview_positions(
            state, targets, self.dt, self.horizon, include_current=bool(self._feedforward_gain)
        )
        if len(knots) == self.horizon + 1:
            return self._problem(state, knots[1:], knots[0])
        return self._problem(state, knots)

    def _problem(self, state, targets, initial=None):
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
                    if self._feedforward_gain:
                        # The Hessian for ||v - v_ref||² is unchanged.
                        delta = np.diff(targets, axis=0)
                        scale = self._feedforward_gain * self.control_weight / self.dt
                        gradient[1:] -= scale * delta
                        if initial is not None:
                            gradient[0] -= scale * (targets[0] - initial)
                        elif self.horizon > 1:
                            gradient[0] -= scale * delta[0]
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

    def _solve_banded(self, problem, warm):
        from ._preview_banded import _BandedPreview

        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                if self._banded is None:
                    self._banded = _BandedPreview(
                        problem, self._blocks, self._stop, self.limits.lower.size
                    )
                if self.limits.acceleration is not None:
                    # A nearly fixed velocity can make a zero or stale
                    # starting point very far from the feasible corridor.
                    joints = self.limits.lower.size
                    first = slice(self._position_rows.stop, self._position_rows.stop + joints)
                    lo, hi = problem.lower[first], problem.upper[first]
                    seed = np.zeros_like(problem.gradient) if warm is None else warm
                    invalid = (seed[:joints] < lo) | (seed[:joints] > hi)
                    if invalid.any():
                        warm = np.where(invalid, .5*lo + .5*hi, seed.reshape(-1, joints)).ravel()
                return self._banded.solve(problem, warm)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return QPResult("error", detail=str(exc))

    def _prefer_banded(self):
        # OSQP typically wins on small constrained problems. Its condensed
        # model grows quadratically with block count and tight slew bounds
        # can require many more iterations.
        acceleration = self.limits.acceleration
        tight = (acceleration is not None
                 and np.any(self.dt * acceleration <= .1 * self.limits.velocity))
        m = len(self._blocks)
        return (m >= 30 or m*m * self.limits.lower.size >= (384 if tight else 4096)
                or not 1e-4 <= self.control_weight <= 1e3)

    def _solve_qp(self, problem, warm):
        # Custom solvers and changed matrices always see the public model.
        builtin = (
            len(self._blocks) > int(self._stop)
            and self._default_solver_token is not None
            and type(self.solver) is OSQPSolver
            and getattr(self.solver, "_preview_owner", None) is self._default_solver_token
            and getattr(self.solver.solve, "__func__", None) is _OSQP_SOLVE
            and _same_immutable_key(self._template._hessian_key, _immutable_matrix_key(problem.hessian))
            and _same_immutable_key(self._template._constraint_key, _immutable_matrix_key(problem.constraint))
        )
        if not builtin:
            return self.solver.solve(problem, warm_start=warm)
        if self._prefer_banded():
            first = self._solve_banded(problem, warm)
            if first.success:
                return first
            second = self.solver.solve(problem, warm_start=warm)
        else:
            first = self.solver.solve(problem, warm_start=warm)
            if first.success:
                return first
            # Tight, nearly coincident bounds can be mistaken for
            # infeasibility. Only a verified solution can override it.
            second = self._solve_banded(problem, warm)
            if not second.success and first.status == "infeasible":
                return replace(first, iterations=first.iterations + second.iterations)
        return replace(second, iterations=first.iterations + second.iterations)

    def _solve(self, state, problem):
        warm = self._warm_velocities(state)
        if warm is not None:
            if len(self._blocks) < self.horizon:
                warm = warm[self._starts]
            warm = warm.ravel()
        result = self._solve_qp(problem, warm)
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
        settings = _SmoothSettings(limits, horizon, dt, tracking_weight, control_weight,
                                  terminal_weight, slew_weight)
        super().__init__(settings, solver)

    @property
    def slew_weight(self):
        return self._slew_weight


class MoveBlockingMPC(_PreviewJointMPC):
    """Optimize one velocity per block while tracking every prediction knot."""

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None, *, block_lengths=None):
        settings = _BlockedSettings(limits, horizon, dt, tracking_weight, control_weight,
                                    terminal_weight, block_lengths)
        super().__init__(settings, solver)


class StoppingJointMPC(_PreviewJointMPC):
    """Require a zero last command so the plan can be extended at rest."""

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None):
        settings = _MPCSettings(limits, horizon, dt, tracking_weight, control_weight, terminal_weight)
        super().__init__(settings, solver, stop=True)


class FeedforwardJointMPC(_PreviewJointMPC):
    """Penalize deviation from the average reference velocity on each interval.

    JointTrajectory supplies the current position and all future knots.
    For a future-only array, use the first available secant for interval 0,
    or zero if there is only one knot. Constant goals have zero feedforward.
    The gain in [0, 1] blends the velocity tracking cost with the original
    speed penalty. At zero the current target need not be sampled. A
    positive slew_weight also penalizes changes from the measured velocity
    and between commands, useful with noisy position differences.
    """

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., solver=None, *, feedforward_gain=1., slew_weight=0.):
        settings = _FeedforwardSettings(limits, horizon, dt, tracking_weight, control_weight,
                                        terminal_weight, feedforward_gain, slew_weight)
        super().__init__(settings, solver)

    @property
    def slew_weight(self):
        return self._slew_weight

    @property
    def feedforward_gain(self):
        return self._feedforward_gain
