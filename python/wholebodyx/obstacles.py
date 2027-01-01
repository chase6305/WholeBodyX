"""Static balls in joint coordinates or a fixed linear projection of them."""

from dataclasses import dataclass, field, replace
from numbers import Real

import numpy as np

from .qp import _immutable, _real_qp_array


def _distance(value, name, *, zero=True):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be real")
    value = float(value)
    if not np.isfinite(value) or value < 0. or (not zero and value == 0.):
        raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True, eq=False)
class BallObstacle:
    """Exclude ||projection @ q - center|| < radius + padding.

    With no projection, use the joint positions directly. The projection
    must be fixed and linear over the entire motion.
    """

    center: np.ndarray
    radius: float
    projection: np.ndarray | None = None
    padding: float = 0.

    def __post_init__(self):
        center = _real_qp_array(self.center, 1, "obstacle center")
        if not center.size:
            raise ValueError("obstacle center must be nonempty")
        radius = _distance(self.radius, "radius", zero=False)
        padding = _distance(self.padding, "padding")
        if not np.isfinite(radius + padding):
            raise ValueError("nonfinite padded radius")
        object.__setattr__(self, "center", _immutable(center))
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "padding", padding)
        if self.projection is not None:
            matrix = _real_qp_array(self.projection, 2, "obstacle projection")
            if matrix.shape[0] != len(center) or not matrix.shape[1]:
                raise ValueError("projection and obstacle dimensions differ")
            object.__setattr__(self, "projection", _immutable(matrix))

    @property
    def joints(self):
        return len(self.center) if self.projection is None else self.projection.shape[1]

    def _relative(self, q):
        q = np.asarray(q)
        if not q.ndim or q.shape[-1] != self.joints or q.dtype.kind not in "iuf":
            raise ValueError("expected real positions with matching joint dimension")
        p = q if self.projection is None else q @ self.projection.T
        relative = p - self.center
        if not np.isfinite(relative).all():
            raise ValueError("nonfinite obstacle coordinates")
        return relative

    def clearance(self, q):
        return np.hypot.reduce(self._relative(q), axis=-1) - (self.radius + self.padding)

    def segment_clearance(self, positions):
        """Minimum clearance on each straight interval of (..., N+1, joints)."""
        p = self._relative(positions)
        if p.ndim < 2 or p.shape[-2] < 2:
            raise ValueError("expected at least two trajectory positions")
        start = p[..., :-1, :]
        delta = p[..., 1:, :] - start
        length = np.hypot.reduce(delta, axis=-1)
        if not np.isfinite(length).all():
            raise ValueError("nonfinite segment length")
        unit = np.divide(delta, length[..., None], where=length[..., None] > 0.,
                         out=np.zeros_like(delta))
        travel = np.clip(-np.sum(start*unit, axis=-1), 0., length)
        closest = start + travel[..., None]*unit
        if not np.isfinite(closest).all():
            raise ValueError("nonfinite closest point")
        return np.hypot.reduce(closest, axis=-1) - (self.radius + self.padding)

    def _tangent(self, q):
        p = self._relative(q)
        distance = np.hypot.reduce(p)
        normal = p / distance if distance > 0. else np.zeros_like(p)
        row = normal if self.projection is None else normal @ self.projection
        return row, distance - (self.radius + self.padding)


def _obstacles(obstacles):
    items = tuple(obstacles)
    if not all(isinstance(o, BallObstacle) for o in items):
        raise TypeError("expected BallObstacle instances")
    return items


@dataclass(frozen=True, eq=False)
class ClearanceCost:
    """Reject intersecting rollouts and penalize near misses in a soft buffer.

    The optional joint goal caps each soft buffer at the clearance actually
    available at that goal. The obstacle radius and padding never shrink.
    """

    obstacles: tuple[BallObstacle, ...]
    buffer: float = field(default=0., kw_only=True)
    weight: float = field(default=1., kw_only=True)
    goal: np.ndarray | None = field(default=None, kw_only=True)
    buffers: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        items = _obstacles(self.obstacles)
        if not items:
            raise ValueError("expected at least one obstacle")
        if any(o.joints != items[0].joints for o in items):
            raise ValueError("inconsistent obstacle dimensions")
        object.__setattr__(self, "obstacles", items)
        object.__setattr__(self, "buffer", _distance(self.buffer, "buffer"))
        object.__setattr__(self, "weight", _distance(self.weight, "weight", zero=False))
        if self.goal is None:
            buffers = (self.buffer,) * len(items)
        else:
            goal = _immutable(_real_qp_array(self.goal, 1, "clearance goal"))
            object.__setattr__(self, "goal", goal)
            buffers = tuple(min(self.buffer, max(0., float(o.clearance(goal)))) for o in items)
        object.__setattr__(self, "buffers", buffers)

    def _snapshot(self):
        """Send only normalized built-in geometry to a spawned planner."""
        if not all(type(o) is BallObstacle for o in self.obstacles):
            raise TypeError("process planner requires built-in BallObstacle geometry")
        return replace(self, obstacles=tuple(replace(o) for o in self.obstacles))

    def __call__(self, times, positions, velocities):
        cost = np.zeros(len(positions))
        for obstacle, buffer in zip(self.obstacles, self.buffers):
            gaps = obstacle.segment_clearance(positions)
            if buffer:
                cost += self.weight * np.sum(np.maximum(buffer - gaps, 0.)**2, axis=1)
            cost[(gaps < 0.).any(axis=1)] = np.inf
        return cost
