"""Fixed-height CoM/ZMP preview MPC for a fixed, planar support polygon.

The decision is piecewise-constant planar CoM jerk. ZMP = CoM - h/g *
CoM acceleration is the linear inverted-pendulum approximation, not a full
centroidal momentum or contact-switching model.
"""

from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from typing import Protocol
from weakref import ref

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.spatial import ConvexHull

from .qp import (OSQPSolver, _FixedQP, _immutable, _immutable_matrix_key,
                 _same_immutable_key, _OSQP_SOLVE)
from ._preview_qp import _interior_decision
from .mpc import _time_window
from .types import _snapshot, array


@dataclass(frozen=True)
class CoMPlan:
    states: np.ndarray  # (N+1, 3, 2): position, velocity, acceleration
    jerks: np.ndarray
    stamp: float
    dt: float
    height: float
    gravity: float

    def __post_init__(self):
        for name in ("stamp", "dt", "height", "gravity"):
            object.__setattr__(self, name, float(getattr(self, name)))
        states = _snapshot(self.states, 3, "CoM states")
        jerks = _snapshot(self.jerks, 2, "CoM jerks")
        if jerks.shape[1:] != (2,) or not len(jerks) or states.shape != (len(jerks) + 1, 3, 2):
            raise ValueError("CoM plan dimensions must be (N+1, 3, 2) and (N, 2)")
        for value in (self.dt, self.height, self.gravity):
            if not isfinite(value) or value <= 0:
                raise ValueError("plan timing, height and gravity must be positive")
        _time_window(self.stamp, self.dt, len(jerks))
        p, v, a = states[:-1, 0], states[:-1, 1], states[:-1, 2]
        predicted = np.empty_like(states[1:])
        predicted[:, 0] = p + self.dt * v + 0.5 * self.dt**2 * a + self.dt**3 / 6 * jerks
        predicted[:, 1] = v + self.dt * a + 0.5 * self.dt**2 * jerks
        predicted[:, 2] = a + self.dt * jerks
        # The reference snapshot is finite. A nonfinite prediction also
        # fails this comparison, with the same asymmetric allclose tolerance.
        actual = states[1:]
        if not (np.abs(predicted - actual) <= 1e-9 + 1e-8 * np.abs(actual)).all():
            raise ValueError("CoM plan must satisfy jerk integration")
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "jerks", jerks)

    def sample(self, stamp):
        stamp = float(stamp)
        if (
            not np.isfinite(stamp)
            or stamp < self.stamp
            or stamp >= self.stamp + self.dt * len(self.jerks)
        ):
            raise ValueError("CoM plan is future-dated or expired")
        elapsed = stamp - self.stamp
        index = min(int(elapsed / self.dt), len(self.jerks) - 1)
        t = elapsed - index * self.dt
        p, v, a = self.states[index]
        jerk = self.jerks[index]
        return (
            p + t * v + 0.5 * t**2 * a + t**3 / 6 * jerk,
            v + t * a + 0.5 * t**2 * jerk,
            a + t * jerk,
        )

    @property
    def valid_until(self):
        return self.stamp + self.dt * len(self.jerks)

    @property
    def zmp(self):
        return self.states[:, 0] - self.height / self.gravity * self.states[:, 2]


class CoMPlanner(Protocol):
    horizon: int
    dt: float

    def reset(self) -> None: ...

    def plan(
        self, position, velocity, acceleration, targets, stamp=0.0, *, target_velocities=None
    ) -> CoMPlan: ...

    def validate_plan(self, plan: CoMPlan) -> float: ...


@dataclass(frozen=True)
class _PreviewSettings:
    horizon: int
    dt: float
    height: float
    gravity: float
    velocity_limit: float
    acceleration_limit: float
    jerk_limit: float
    capture_reserve: float
    unconstrained_fast_path: bool


class CoMPreviewMPC:
    """Plan planar CoM motion with continuous ZMP bounds.

    With capture_reserve=0, constrain the capture point at the terminal
    knot only. A positive reserve in metres additionally insets the capture
    polygon and applies it at every predicted knot, excluding the measured
    initial state. This can make an otherwise feasible preview infeasible.
    """

    capture_reserve = property(lambda self: self._settings.capture_reserve)
    _capture_count = property(lambda self: self.horizon if self.capture_reserve else 1)
    horizon = property(lambda self: self._settings.horizon)
    dt = property(lambda self: self._settings.dt)
    height = property(lambda self: self._settings.height)
    gravity = property(lambda self: self._settings.gravity)
    velocity_limit = property(lambda self: self._settings.velocity_limit)
    acceleration_limit = property(lambda self: self._settings.acceleration_limit)
    jerk_limit = property(lambda self: self._settings.jerk_limit)
    unconstrained_fast_path = property(lambda self: self._settings.unconstrained_fast_path)

    def __init__(
        self,
        support_points,
        height,
        horizon=20,
        dt=0.1,
        margin=0.005,
        velocity_limit=0.2,
        acceleration_limit=0.6,
        jerk_limit=3.0,
        gravity=9.81,
        *,
        unconstrained_fast_path=True,
        capture_reserve=0.0,
    ):
        points = array(support_points, 2, "support points")
        if (
            points.shape[1:] != (2,)
            or len(points) < 3
            or np.linalg.matrix_rank(points - points[0]) != 2
        ):
            raise ValueError("support points must form a planar polygon")
        if not isinstance(horizon, int) or isinstance(horizon, bool) or not 2 <= horizon <= 100:
            raise ValueError("horizon must be an integer in [2, 100]")
        for value in (height, dt, velocity_limit, acceleration_limit, jerk_limit, gravity):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("MPC height, timing and bounds must be finite and positive")
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("support margin must be nonnegative")
        if (isinstance(capture_reserve, (bool, np.bool_))
                or not isinstance(capture_reserve, (int, float, np.integer, np.floating))
                or not np.isfinite(float(capture_reserve)) or capture_reserve < 0):
            raise ValueError("capture reserve must be finite and nonnegative")
        if not isinstance(unconstrained_fast_path, bool):
            raise ValueError("unconstrained_fast_path must be boolean")
        hull = ConvexHull(points)
        self.support_vertices = _immutable(points[hull.vertices])
        self.normals = _immutable(hull.equations[:, :2])
        self.offsets = _immutable(-hull.equations[:, 2] - margin)
        self._settings = _PreviewSettings(
            horizon,
            float(dt),
            float(height),
            float(gravity),
            float(velocity_limit),
            float(acceleration_limit),
            float(jerk_limit),
            float(capture_reserve),
            unconstrained_fast_path,
        )
        self.solver = OSQPSolver(eps_abs=1e-7, eps_rel=1e-7, max_iter=50000)
        # Identifying the original instance must not retain its workspace after
        # an application replaces the solver.
        self._default_solver_ref = ref(self.solver)
        self.last_plan = None
        self.replans = 0
        self._direct_solves = self._interior_solves = self._qp_solves = 0
        self._prepare()

    @cached_property
    def zmp_map(self):
        # Preserve the writable diagnostic array without retaining a second
        # full copy of the support rows during normal planning.
        return self._zmp_rows.copy()

    def _prepare(self):
        n = self.horizon
        starts = np.empty((n + 1, 3, 3))
        controls = np.empty((n + 1, 3, n))
        starts[0] = np.eye(3)
        controls[0] = 0.
        dt = self.dt
        height_ratio = self.height / self.gravity
        transition = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        injection = np.array([dt**3 / 6, 0.5 * dt**2, dt])
        # Bernstein control points enclose the complete ZMP and velocity
        # curves, so these bounds also constrain the intervals between knots.
        zmp_coefficients = (
            (np.array([1.0, 0.0, -height_ratio]), 0.0),
            (np.array([1.0, dt / 3, -height_ratio]), -height_ratio * dt / 3),
            (np.array([1.0, 2 * dt / 3, -height_ratio + dt**2 / 6]), -2 * height_ratio * dt / 3),
            (np.array([1.0, dt, -height_ratio + dt**2 / 2]), -height_ratio * dt + dt**3 / 6),
        )
        velocity_coefficients = (
            (np.array([0.0, 1.0, 0.0]), 0.0),
            (np.array([0.0, 1.0, dt / 2]), 0.0),
            (np.array([0.0, 1.0, dt]), 0.5 * dt**2),
        )
        for k in range(n):
            starts[k + 1] = transition @ starts[k]
            controls[k + 1] = transition @ controls[k]
            controls[k + 1, :, k] += injection
        self.state_start, self.state_control = starts[1:], controls[1:]

        def bernstein_maps(points):
            # Batch over intervals while keeping each control point in
            # exactly the same order as the corresponding constraint rows.
            width = len(points)
            offset = np.empty((n * width, 3))
            response = np.empty((n * width, n))
            for i, (coefficients, jerk) in enumerate(points):
                offset[i::width] = coefficients @ starts[:-1]
                block = response[i::width]
                block[:] = coefficients @ controls[:-1]
                block.flat[::n + 1] += jerk
            return offset, response

        self.z_start, self.z_control = bernstein_maps(zmp_coefficients)
        self.v_start, self.v_control = bernstein_maps(velocity_coefficients)

        def planar_map(response):
            # Each jerk axis influences only its own state components.
            result = np.zeros((2 * len(response), 2 * n))
            result[::2, ::2] = response
            result[1::2, 1::2] = response
            return result

        self.position_map = planar_map(self.state_control[:, 0])
        self.velocity_map = planar_map(self.state_control[:, 1])
        self.acceleration_map = planar_map(self.state_control[:, 2])
        hessian = (
            1000 * self.position_map.T @ self.position_map
            + 10 * self.velocity_map.T @ self.velocity_map
            + 0.01 * np.eye(2 * n)
        )
        capture = np.array([1.0, np.sqrt(self.height / self.gravity), 0.0])
        self.capture_start = capture @ self.state_start[-1]
        self.capture_control = np.kron((capture @ self.state_control[-1])[None], self.normals)
        edges = len(self.normals)
        capture_row = (10 + 4 * edges) * n
        constraint = np.empty((capture_row + self._capture_count * edges, 2 * n))
        constraint[:2*n] = np.eye(2 * n)
        constraint[2*n:8*n] = planar_map(self.v_control)
        constraint[8*n:10*n] = self.acceleration_map
        # Write kron(z_control, normals) into the support block directly.
        support = constraint[10*n:capture_row].reshape(4*n, edges, n, 2)
        for axis in range(2):
            np.multiply(self.z_control[:, None, :], self.normals[None, :, axis, None],
                        out=support[..., axis])
        if self.capture_reserve:
            # Keep the original terminal rows at the end of the matrix.
            self._capture_starts = capture @ self.state_start
            constraint[capture_row:] = np.kron(capture @ self.state_control, self.normals)
        else:
            constraint[-edges:] = self.capture_control
        self.problem = _FixedQP(hessian / 1000.0, constraint)
        self._zmp_rows = self.problem._constraint[10*n:capture_row]
        self.__dict__.pop("zmp_map", None)
        self._unconstrained_factor = None
        self._coordinates = None
        self._unconstrained_keys = (self.problem._hessian_key, self.problem._constraint_key)
        if self.unconstrained_fast_path:
            try:
                # OSQP reads H's upper triangle. Use that same symmetric
                # operator, including any accepted roundoff asymmetry.
                factor = cholesky(self.problem._hessian, lower=False, check_finite=False)
            except np.linalg.LinAlgError:
                # A numerically singular cost retains the existing QP path.
                pass
            else:
                # Own immutable bytes in LAPACK's column-major order.
                if np.isfinite(factor).all():
                    self._unconstrained_factor = _immutable(factor.T).T

    def reset(self):
        self.solver.reset()
        if self._coordinates is not None:
            self._coordinates.dual = None
        self.last_plan = None
        self.replans = 0
        self._direct_solves = self._interior_solves = self._qp_solves = 0

    def validate_plan(self, plan):
        """Independent physical validation, including complete interval curves.

        Return the largest absolute bound violation; zero means feasible. This
        does not use the QP matrices or the solver workspace.
        """
        if not isinstance(plan, CoMPlan):
            raise ValueError("CoM planner must return a CoMPlan")
        if plan.height != self.height or plan.gravity != self.gravity:
            raise ValueError("CoM plan uses a different height or gravity")
        states = plan.states
        v, a = states[:-1, 1], states[:-1, 2]
        j, dt, h = plan.jerks, plan.dt, self.height / self.gravity
        # Consecutive Bernstein segments share an endpoint. Include each
        # knot once, then append the interior controls of every segment.
        zmp = states[:, 0] - h * states[:, 2]
        slope = v - h * j
        zmp_controls = np.concatenate((
            zmp,
            zmp[:-1] + dt / 3 * slope,
            zmp[:-1] + 2 * dt / 3 * slope + dt**2 / 6 * a,
        ))
        velocity_controls = np.concatenate((states[:, 1], v + dt / 2 * a))
        if self.capture_reserve:
            capture = states[1:, 0] + np.sqrt(h) * states[1:, 1]
            capture_error = capture @ self.normals.T - (self.offsets - self.capture_reserve)
        else:
            capture = states[-1, 0] + np.sqrt(h) * states[-1, 1]
            capture_error = self.normals @ capture - self.offsets
        values = (
            np.abs(j).max() - self.jerk_limit,
            np.abs(velocity_controls).max() - self.velocity_limit,
            np.abs(states[:, 2]).max() - self.acceleration_limit,
            (zmp_controls @ self.normals.T - self.offsets).max(),
            capture_error.max(),
        )
        if not np.isfinite(values).all():
            raise ValueError("nonfinite CoM plan constraint evaluation")
        return float(max(0.0, *values))

    def _plan_from_decision(self, initial, nominal, decision, stamp):
        jerks = decision.reshape(self.horizon, 2)
        states = np.concatenate((initial[None], nominal + self.state_control @ jerks))
        return CoMPlan(states, jerks, float(stamp), self.dt, self.height, self.gravity)

    def _fast_plan(self, problem, initial, nominal, stamp):
        """Try fast candidates only for the original certified model and solver."""
        factor = self._unconstrained_factor
        if (
            factor is None
            or self.solver is not self._default_solver_ref()
            or type(self.solver) is not OSQPSolver
            or getattr(self.solver.solve, "__func__", None) is not _OSQP_SOLVE
        ):
            return None
        for expected, matrix in zip(
            self._unconstrained_keys, (problem.hessian, problem.constraint)
        ):
            if not _same_immutable_key(expected, _immutable_matrix_key(matrix)):
                return None
        # Retain the adapter's public-buffer checks even when a custom problem
        # factory changed vectors after construction. LAPACK receives finite RHS.
        problem._check_vectors()
        # The negated gradient is owned; LAPACK may overwrite this RHS only.
        with np.errstate(over="ignore", invalid="ignore"):
            decision = cho_solve((factor, False), -problem.gradient,
                                 overwrite_b=True, check_finite=False)
        # The certified model starts with the jerk identity block. Avoid a
        # full matrix-vector product when this box already rejects the point.
        if not np.isfinite(decision).all():
            return None
        free = (decision >= problem.lower[:decision.size]).all() and (
            decision <= problem.upper[:decision.size]
        ).all()
        if free:
            with np.errstate(over="ignore", invalid="ignore"):
                values = problem.constraint @ decision
            free = (np.isfinite(values).all() and (values >= problem.lower).all()
                    and (values <= problem.upper).all())
        if not free:
            if self.horizon < 20:
                return None
            decision = _interior_decision(self, problem, initial, stamp)
            if decision is None:
                return None
        # Independently evaluate the returned physical trajectory, including
        # Bernstein interval bounds and terminal capture, before bypassing QP.
        try:
            plan = self._plan_from_decision(initial, nominal, decision, stamp)
            violation = self.validate_plan(plan)
        except ValueError:
            return None
        if not np.isfinite(violation) or not 0 <= violation <= 1e-6:
            return None
        if free:
            self._direct_solves += 1
            if self._coordinates is not None:
                self._coordinates.dual = None
        else:
            self._interior_solves += 1
        return plan

    def plan(self, position, velocity, acceleration, targets, stamp=0.0, *, target_velocities=None):
        initial = array((position, velocity, acceleration), 2, "CoM state")
        targets = array(targets, 2, "CoM targets")
        if initial.shape != (3, 2) or targets.shape != (self.horizon, 2):
            raise ValueError("CoM state must be 2-D and targets must match horizon")
        _time_window(stamp, self.dt, self.horizon)
        if target_velocities is not None:
            target_velocities = array(target_velocities, 2, "target velocities")
            if target_velocities.shape != targets.shape:
                raise ValueError("target velocities must match horizon")
        nominal = self.state_start @ initial
        # Apply scalar weights to vectors, avoiding scaled copies of both maps.
        gradient = 1000 * (self.position_map.T @ (nominal[:, 0] - targets).ravel())
        velocity_error = nominal[:, 1]
        if target_velocities is not None:
            velocity_error = velocity_error - target_velocities
        gradient += 10 * (self.velocity_map.T @ velocity_error.ravel())
        # Fill fresh vectors in the row order of _prepare. A custom solver
        # may retain the problem after this call, so never reuse its buffers.
        support = (self.z_start @ initial) @ self.normals.T
        velocity_offset = (self.v_start @ initial).ravel()
        acceleration_offset = nominal[:, 2].ravel()
        jerk_end = 2 * self.horizon
        velocity_end = jerk_end + velocity_offset.size
        support_start = velocity_end + acceleration_offset.size
        capture_start = support_start + support.size
        lower = np.empty(capture_start + self._capture_count * len(self.normals))
        upper = np.empty_like(lower)
        lower[:jerk_end] = -self.jerk_limit
        upper[:jerk_end] = self.jerk_limit
        lower[jerk_end:velocity_end] = -self.velocity_limit - velocity_offset
        upper[jerk_end:velocity_end] = self.velocity_limit - velocity_offset
        lower[velocity_end:support_start] = -self.acceleration_limit - acceleration_offset
        upper[velocity_end:support_start] = self.acceleration_limit - acceleration_offset
        lower[support_start:] = -np.inf
        np.subtract(self.offsets, support, out=upper[support_start:capture_start].reshape(support.shape))
        if self.capture_reserve:
            offsets = (self._capture_starts @ initial) @ self.normals.T
            np.subtract(self.offsets - self.capture_reserve, offsets,
                        out=upper[capture_start:].reshape(offsets.shape))
        else:
            upper[capture_start:] = self.offsets - self.normals @ (self.capture_start @ initial)
        problem = self.problem.problem(gradient / 1000.0, lower, upper)
        plan = self._fast_plan(problem, initial, nominal, stamp)
        if plan is None:
            if self._coordinates is not None:
                self._coordinates.dual = None
            self._qp_solves += 1
            result = self.solver.solve(problem)
            if not result.success:
                self.last_plan = None
                raise RuntimeError(f"CoM MPC failed: {result.status}: {result.detail}")
            plan = self._plan_from_decision(initial, nominal, result.x, stamp)
        self.last_plan = plan
        self.replans += 1
        return plan
