"""Direction-preserving task scaling within joint velocity boxes."""

import numpy as np

from .task_wbc import _TaskController, _fit, _minimum_norm, _rows, _scaled
from .types import positive


def _project(matrix, rhs, rcond):
    """Minimum-norm least-squares increment and its free directions."""
    u, singular, vt = np.linalg.svd(matrix, full_matrices=len(matrix) < matrix.shape[1])
    rank = np.count_nonzero(singular > rcond * singular[0])
    step = vt[:rank].T @ ((u[:, :rank].T @ rhs) / singular[:rank])
    # A tiny component of an ill-conditioned solve can have an uncertain
    # sign. At an active bound, a spurious outward component would force
    # *all* tasks to stop. Bound the allowance in joint velocity units.
    noise = 64 * np.finfo(float).eps * max(matrix.shape) * (
        np.linalg.norm(rhs) + singular[0] * np.linalg.norm(step)
    ) / singular[rank-1]
    return step, vt[rank:].T, min(1e-9, noise)


def _advance(origin, move, null, lo, hi, noise):
    """Maximize the distance along move, allowing offsets in null."""
    length = np.hypot.reduce(move)
    if length == 0.:
        return origin, 1., 0
    direction = move / length
    up, down = hi - origin, origin - lo
    # The move and nullspace are orthogonal, so the farthest corner also
    # bounds the achievable distance along the unit direction.
    goal = min(length, np.hypot.reduce(np.maximum(up, down)))
    if not null.shape[1]:
        room = np.where(move >= 0., up, down)
        travel = np.full_like(move, goal)
        np.divide(room, abs(direction), out=travel, where=goal * abs(direction) > room + noise)
        distance = travel.min()
        return origin + distance * direction, distance / length, 0

    # The shortest full-scale solution can already lie inside the box.
    direct = origin + move - null @ (null.T @ origin)
    if (direct >= lo - noise).all() and (direct <= hi + noise).all():
        return direct, 1., 0
    if len(lo) - null.shape[1] == 1:
        # One retained output. Its maximum is attained at a box corner.
        # Keep joints with no influence at their minimum feasible speed.
        extreme = np.where(abs(direction) > 1e-14, np.where(direction > 0., hi, lo), origin)
        progress = direction @ (extreme - origin)
        if progress <= length:
            return extreme, progress / length, 0
    basis = np.column_stack((null, direction))
    objective = np.zeros((1, basis.shape[1]))
    objective[0, -1] = 1.
    # Feasible distances form an interval containing zero. Minimizing the
    # distance to goal therefore selects the greatest permitted progress.
    delta, count, tight = _fit(
        objective, np.array([goal]), np.vstack((basis, -basis)), np.r_[up, down], resolution=noise
    )
    if abs(delta[-1]) <= 64 * np.finfo(float).eps * goal:
        return origin, 0., count
    velocity = origin + basis @ delta
    # A positive face multiplier fixes that joint at every optimum. Skip
    # the tie break only if the locked rows span all remaining directions
    # with ample separation from rank loss.
    if len(tight) >= null.shape[1]:
        locked = [i % len(lo) for i in tight]
        singular = np.linalg.svd(null[locked], compute_uv=False)
        if singular[-1] > 1e-7:
            return velocity, delta[-1] / length, count
    count += _minimum_norm(velocity, null, lo, hi)
    return velocity, delta[-1] / length, count


class TaskScalingWBC(_TaskController):
    """Scale the achievable task increment uniformly, then minimize speed.

    Start at the feasible joint velocity nearest zero. Resolve inconsistent
    targets by weighted least squares on the free joints, discarding singular
    values at or below rcond times the largest one. Preserve the direction
    of that projected change under the joint limits. Nullspace motion may
    increase the common scale beyond simple scaling of the pseudoinverse.
    """

    def __init__(self, limits, *, rcond=1e-8):
        super().__init__(limits)
        self._rcond = positive(rcond, "rcond")
        if self._rcond >= 1.:
            raise ValueError("rcond must be less than one")
        self.reset()

    rcond = property(lambda self: self._rcond)

    @property
    def last_scale(self):
        """Fraction of the projected task change, or None after reset/failure."""
        return self._last_scale

    def reset(self):
        self._last_scale = None

    def step(self, state, tasks, dt):
        self._last_scale = None
        self._candidate_scale = 1.
        result = self._step(state, tasks, dt)
        if result.command is not None:
            self._last_scale = self._candidate_scale
        return result

    def _velocity(self, tasks, lo, hi):
        velocity = np.clip(0., lo, hi)
        rows = _rows(tasks, len(lo))
        # At an exact braking boundary subtracting positions may leave a
        # few ULPs of width. Treat that joint as fixed on either side of
        # the rounding error so it cannot throttle every other task.
        width_tol = 64 * np.finfo(float).eps * np.maximum(abs(lo), abs(hi))
        free = hi > lo + width_tol
        if rows is None or not free.any():
            return velocity, 0, 0.
        jacobian, target, scale = rows
        origin = velocity[free]
        if np.array_equal(jacobian, np.eye(len(lo))) and scale.min() > self.rcond * scale.max():
            move = target[free] - origin
            null = np.empty((len(origin), 0))
            # Even a direct joint target can differ from an active braking
            # bound by a few ULPs. Use each joint's own resolution when
            # selecting the common scale, then clip to the exact box below.
            noise = np.minimum(1e-9, width_tol[free])
        else:
            weighted = _scaled(jacobian[:, free], target - jacobian @ velocity, scale)
            if weighted is None:
                return velocity, 0, 0.
            move, null, noise = _project(*weighted, self.rcond)
        solution, fraction, iterations = _advance(origin, move, null, lo[free], hi[free], noise)
        velocity[free] = np.clip(solution, lo[free], hi[free])
        self._candidate_scale = float(np.clip(fraction, 0., 1.))
        # Check the retained task components after clipping, in joint units.
        error = velocity[free] - origin - self._candidate_scale * move
        error -= null @ (null.T @ error)
        violation = max(abs(solution - velocity[free]).max(), abs(error).max())
        return velocity, iterations, violation
