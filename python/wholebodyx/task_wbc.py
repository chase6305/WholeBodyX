"""Ordered and worst-case task tracking under hard joint velocity bounds."""

import numpy as np

from .interval_task import IntervalTask, _lift_intervals
from .qp import QPResult
from .types import VelocityCommand, array, positive
from .wbc import ControlResult


def _rows(tasks, joints, *, intervals=False):
    """Ignore zero-weight rows completely, including in subsequent locks."""
    active = []
    for task in tasks:
        if task.jacobian.shape[1] != joints:
            raise ValueError("task and state dimensions differ")
        mask = task.weight > 0.
        if intervals:
            # A constant loss cannot change a least-squares optimum. An
            # auxiliary target for a zero row would introduce an arbitrary
            # unit scale and can obscure the gradients of controllable rows.
            mask &= np.any(task.jacobian != 0., axis=1)
        if isinstance(task, IntervalTask):
            if not intervals:
                raise TypeError("interval tasks require a hierarchical task solver")
            mask &= np.isfinite(task.lower) | np.isfinite(task.upper)
            if mask.any():
                active.append((task.jacobian[mask], task.lower[mask], task.upper[mask],
                               task.weight[mask]))
        elif mask.any():
            target = task.target_velocity[mask]
            if intervals:
                active.append((task.jacobian[mask], target, target, task.weight[mask]))
            else:
                active.append((task.jacobian[mask], target, task.weight[mask]))
    if not active:
        return None
    *data, weight = map(np.concatenate, zip(*active))
    return (*data, np.sqrt(weight))


def _scaled(jacobian, target, scale):
    """Leave both losses invariant to a common change of task units."""
    scale /= scale.max()
    matrix = jacobian * scale[:, None]
    size = np.max(np.abs(matrix))
    if size == 0.:
        return None
    return matrix / size, (target * scale) / size


def _fit(a, b, c, d, *, resolution=0., initial_active=(), binding_atol=1.e-9):
    """Minimize ||a x - b|| with c x <= d, starting at feasible x = 0.

    Each iteration works on the face of the current blocking inequalities.
    A full least-squares step minimizes the objective on that face. A negative
    face multiplier then releases a constraint. Shorter steps add a blocker.
    Any initial active rows must be independent and tight at the origin.
    """
    n = a.shape[1]
    x = np.zeros(n)
    if n == 0:
        return x, 0, []
    active = list(initial_active)
    identity = np.eye(n)
    scale = max(1., np.max(np.abs(a)))
    tol = 64 * np.finfo(float).eps * max(a.shape) * scale
    for iteration in range(1, 10 * (n + len(d)) + 1):
        k = len(active)
        if k:
            q, r = np.linalg.qr(c[active].T, mode="complete")
            basis = q[:, k:]
        else:
            basis = identity
        if k < n:
            # Compare with the original objective scale. A row lying in
            # the active span can leave a tiny nonzero projected row.
            u, singular, vt = np.linalg.svd(a @ basis, full_matrices=False)
            rank = np.count_nonzero(singular > tol)
            step = basis @ (vt[:rank].T @ ((u[:, :rank].T @ (b - a @ x)) / singular[:rank]))
            rate = c @ step
            rate[active] = 0.
            fraction = np.full_like(d, np.inf)
            # Ignore only roundoff along a face parallel to this step.
            parallel = 1e-12 * np.linalg.norm(step)
            room = d - c @ x
            blocking = rate > parallel
            if resolution:
                # A numerically projected direction can graze two opposing
                # faces. Block only resolvable crossings. The caller clips
                # and checks the physical command after solving.
                blocking &= rate > room + resolution
            np.divide(np.maximum(room, 0.), rate, out=fraction, where=blocking)
            if (fraction < 1.).any():
                blocker = np.argmin(fraction)
                x += fraction[blocker] * step
                active.append(blocker)
                continue
            x += step
        gradient = a.T @ (a @ x - b)
        if k:
            multipliers = np.linalg.solve(r[:k], -q[:, :k].T @ gradient)
            worst = np.argmin(multipliers)
            if multipliers[worst] < -1e-11 * max(1., np.max(np.abs(gradient))):
                active.pop(worst)
                continue
            # Check stationarity in the remaining directions. Recombining
            # large opposing multipliers loses precision on thin faces.
            gradient = basis.T @ gradient
        if (np.max(np.abs(gradient), initial=0.) > 1e-8 * scale * max(1., np.max(np.abs(b)))
                or (c @ x - d).max(initial=0.) > 1e-7 or not np.isfinite(x).all()):
            raise ArithmeticError("working-set residual exceeded tolerance")
        binding = []
        if k:
            threshold = max(binding_atol, 1.e-9*np.max(np.abs(multipliers)))
            binding = [row for row, value in zip(active, multipliers) if value > threshold]
        return x, iteration, binding
    raise ArithmeticError("working-set iteration limit")


def _nullspace(jacobian, basis, fixed):
    """Free joint directions after preserving all achieved task outputs."""
    # All optima preserve a tight bound with positive multiplier.
    # Removing those directions also avoids degenerate pivots at a
    # saturated vertex when minimizing a lower-priority objective.
    if fixed:
        jacobian = np.vstack((jacobian, np.eye(len(basis))[fixed]))
    projected = jacobian @ basis
    _, singular, vt = np.linalg.svd(projected, full_matrices=len(projected) < basis.shape[1])
    tol = 64 * np.finfo(float).eps * max(jacobian.shape) * np.max(np.abs(jacobian))
    return basis @ vt[np.count_nonzero(singular > tol):].T


def _minimum_norm(velocity, basis, lo, hi, *, joints=None):
    if not basis.shape[1]:
        return 0
    step, count, _ = _fit(basis[:joints], -velocity[:joints], np.vstack((basis, -basis)),
                          np.r_[hi - velocity, velocity - lo])
    velocity += basis @ step
    return count


class _TaskController:
    def __init__(self, limits):
        self.limits = limits

    def reset(self):
        """Working sets belong to a single call."""

    def _velocity_bounds(self, state, dt):
        return self.limits.velocity_bounds(state, dt)

    def _step(self, state, tasks, dt):
        dt = positive(dt, "dt")
        lo, hi = self._velocity_bounds(state, dt)
        if np.any(lo > hi):
            return ControlResult(QPResult("infeasible", detail="inconsistent WBC velocity bounds"))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                velocity, iterations, violation = self._velocity(tasks, lo, hi)
        except (np.linalg.LinAlgError, ArithmeticError) as exc:
            return ControlResult(QPResult("error", detail=str(exc)))
        if not (np.isfinite(velocity).all() and 0 <= violation <= 1e-6):
            return ControlResult(QPResult("error", detail="WBC acceptance failed"))
        decision = array(velocity, 1, "velocity")
        return ControlResult(QPResult("solved", decision, iterations, float(violation)),
                             VelocityCommand(decision, state.stamp, state.stamp + dt))


class HierarchicalWBC(_TaskController):
    """Lexicographic least squares with one priority level per input task.

    Use step_levels to group several tasks at the same priority. After each
    level, preserve its achieved residuals, including when targets conflict.
    IntervalTask rows can still move within an achieved zero-error band.
    Break any remaining ties by minimizing the joint velocity norm.
    """

    def step(self, state, tasks, dt):
        return self.step_levels(state, ((task,) for task in tasks), dt)

    def step_levels(self, state, levels, dt):
        return self._step(state, levels, dt)

    def _velocity(self, levels, lo, hi):
        velocity = np.clip(np.zeros_like(lo), lo, hi)
        basis = np.eye(len(lo))[:, lo != hi]
        return _priority_velocity(levels, lo, hi, velocity, basis)


def _priority_velocity(levels, lo, hi, velocity, basis, *, faces=None, bounds=None):
    """Solve successive levels from a feasible velocity and its free directions.

    With coupled bounds, faces @ velocity <= bounds includes all joint boxes.
    Otherwise the joint boxes alone admit a simpler projection.
    """
    joints = len(lo)
    rows = [_rows(tasks, joints, intervals=True) for tasks in levels]
    groups, extra = _lift_intervals([row for row in rows if row is not None], velocity)
    if extra is not None:
        lower, upper, initial = extra
        m = len(initial)
        lo, hi = np.r_[lo, lower], np.r_[hi, upper]
        velocity = np.r_[velocity, initial]
        basis = np.pad(basis, ((0, m), (0, m)))
        basis[-m:, -m:] = np.eye(m)
        if faces is not None:
            box = np.eye(m, joints+m, k=joints)
            above, below = np.isfinite(upper), np.isfinite(lower)
            faces = np.vstack((np.pad(faces, ((0, 0), (0, m))), box[above], -box[below]))
            bounds = np.r_[bounds, upper[above], -lower[below]]
    iterations = 0
    locks = []
    for jacobian, target, scale in groups:
        if not basis.shape[1]:
            break
        # A positive-weight posture target can be projected joint by
        # joint. It fixes every output, including saturated ones.
        if faces is None and not locks and np.array_equal(jacobian, np.eye(len(lo))):
            velocity = np.clip(target, lo, hi)
            basis = basis[:, :0]
            continue
        weighted = _scaled(jacobian, target, scale)
        if weighted is None:
            continue
        matrix, rhs = weighted
        if faces is None:
            projected, room = np.vstack((basis, -basis)), np.r_[hi - velocity, velocity - lo]
        else:
            projected, room = faces @ basis, bounds - faces @ velocity
        step, count, binding = _fit(matrix @ basis, rhs - matrix @ velocity, projected, room)
        velocity += basis @ step
        iterations += count
        # The objective is strictly convex in the achieved outputs of
        # positive-weight rows, even if joint velocities are nonunique.
        # Check preservation in joint-velocity units, independent of
        # the common units of a task or the weights of other rows.
        magnitude = np.max(np.abs(jacobian), axis=1, keepdims=True)
        jacobian /= np.where(magnitude > 0., magnitude, 1.)
        locks.append((jacobian, jacobian @ velocity))
        if faces is None:
            basis = _nullspace(jacobian, basis, [row % len(lo) for row in binding])
        else:
            # A face with a positive multiplier binds at every optimum.
            fixed = np.vstack((jacobian, faces[binding])) if binding else jacobian
            basis = _nullspace(fixed, basis, [])
    # Auxiliary interval targets have no cost in the final tie break.
    if faces is None:
        iterations += _minimum_norm(velocity, basis, lo, hi, joints=joints)
    elif basis.shape[1]:
        step, count, _ = _fit(basis[:joints], -velocity[:joints],
                              faces @ basis, bounds - faces @ velocity)
        velocity += basis @ step
        iterations += count
    command = np.clip(velocity, lo, hi)
    violation = np.max(np.abs(command - velocity))
    for jacobian, achieved in locks:
        violation = max(violation, np.max(np.abs(jacobian @ command - achieved)))
    return command[:joints], iterations, violation


class MinimaxWBC(_TaskController):
    """Minimize the largest sqrt(weight)-scaled absolute row error.

    Break ties by minimizing the sum of squared scaled errors, then the
    velocity norm. One unreachable row cannot mask every other objective.
    """

    def step(self, state, tasks, dt):
        return self._step(state, tasks, dt)

    def _velocity(self, tasks, lo, hi):
        velocity = np.clip(np.zeros_like(lo), lo, hi)
        free = lo != hi
        rows = _rows(tasks, len(lo))
        if rows is None or not free.any():
            return velocity, 0, 0.
        jacobian, target, scale = rows
        if np.array_equal(jacobian, np.eye(len(lo))):
            return np.clip(target, lo, hi), 0, 0.
        weighted = _scaled(jacobian, target, scale)
        if weighted is None:
            return velocity, 0, 0.
        jacobian, target = weighted
        error = jacobian @ velocity - target
        radius = np.max(np.abs(error))
        if radius == 0.:
            # Already exact and closest to zero in the entire box.
            return velocity, 0, 0.
        # Start from a box-feasible command and its actual maximum error.
        # Two inequalities per row imply a nonnegative epigraph variable.
        eye = np.eye(free.sum())
        box = np.vstack((eye, -eye))
        faces = np.vstack((jacobian[:, free], -jacobian[:, free]))
        matrix = np.vstack((box, faces))
        t = np.r_[np.zeros(len(box)), -np.ones(len(faces))]
        rhs = np.r_[hi[free] - velocity[free], velocity[free] - lo[free], radius - error, radius + error]
        objective = np.zeros((1, eye.shape[1] + 1))
        objective[0, -1] = 1.
        # A shifted square is strictly increasing in t >= 0 and keeps
        # the dual sign test well scaled as the optimal radius tends to 0.
        first, count, tight = _fit(
            objective, np.array([-radius - 1.]), np.column_stack((matrix, t)), rhs,
        )
        velocity[free] += first[:-1]
        error = jacobian @ velocity - target
        best = np.max(np.abs(error))
        rhs = np.r_[hi[free] - velocity[free], velocity[free] - lo[free], best - error, best + error]
        # Fix the optimal radius while improving the other rows.
        second, extra, binding = _fit(jacobian[:, free], -error, matrix, rhs)
        velocity[free] += second
        achieved = jacobian @ velocity
        joints = np.flatnonzero(free)
        fixed = [joints[row % len(joints)] for row in tight + binding if row < len(box)]
        basis = _nullspace(jacobian, np.eye(len(lo))[:, free], fixed)
        extra += _minimum_norm(velocity, basis, lo, hi)
        command = np.clip(velocity, lo, hi)
        output = jacobian @ command
        violation = max(np.max(np.abs(command - velocity)), np.max(np.abs(output - achieved)),
                        np.max(np.abs(output - target)) - best)
        return command, count + extra, violation
