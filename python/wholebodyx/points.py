"""Positions and linear velocities of fixed points in moving frames."""

from dataclasses import dataclass

import numpy as np

from .qp import _real_qp_array


@dataclass(frozen=True)
class FramePoint:
    """A local offset (metres) on a named frame, observed from another frame.

    With relative_to=None the observer is the fixed world. An observer
    attached to the robot contributes both linear and angular velocity.
    """

    frame: str
    offset: tuple[float, float, float] = (0., 0., 0.)
    relative_to: str | None = None

    def __post_init__(self):
        if not isinstance(self.frame, str) or not self.frame:
            raise ValueError("frame must be a nonempty name")
        if self.relative_to is not None and (
            not isinstance(self.relative_to, str) or not self.relative_to
        ):
            raise ValueError("relative_to must name a frame or be None")
        offset = _real_qp_array(self.offset, 1, "point offset")
        if offset.shape != (3,):
            raise ValueError("a point offset needs three coordinates")
        object.__setattr__(self, "offset", tuple(map(float, offset)))

    def kinematics(self, model, q):
        """Return a position and its 3 by joints velocity Jacobian."""
        q = _real_qp_array(q, 1, "configuration")
        if len(q) != len(model.joint_names):
            raise ValueError("configuration dimensions differ")
        p, j = _PointPath(model, (self,)).evaluate(q[None], jacobians=True)
        return p[0, 0], j[0, 0]


def _skew(v):
    """Matrix for v cross u, vectorized over knots and points."""
    x, y, z = np.moveaxis(v, -1, 0)
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1).reshape(*v.shape, 3)


class _PointPath:
    """Resolve unique frames once, including all moving observers."""

    def __init__(self, model, frames):
        self.model = model
        self.frames = (frames,) if isinstance(frames, (str, FramePoint)) else tuple(frames)
        points = tuple(f if isinstance(f, FramePoint) else FramePoint(f) for f in self.frames)
        if not points or len(set(points)) != len(points):
            raise ValueError("supply one or more distinct frame points")
        names = (name for p in points for name in (p.frame, p.relative_to) if name is not None)
        self.names = tuple(dict.fromkeys(names))
        self.index = np.array([self.names.index(p.frame) for p in points])
        self.offsets = np.array([p.offset for p in points])
        self.relative = np.flatnonzero([p.relative_to is not None for p in points])
        self.observers = [self.names.index(points[k].relative_to) for k in self.relative]
        self.origins = not self.relative.size and not self.offsets.any()

    def _frames(self, q, jacobians):
        batch = getattr(self.model, "frame_kinematics", None)
        if callable(batch):
            return batch(q, self.names, jacobians=jacobians)
        # Snapshot each result before a model can reuse its buffers.
        p, r, j = [], [], []
        for qi in q:
            positions, rotations, derivatives = [], [], []
            for name in self.names:
                pose = self.model.pose(qi, name)
                positions.append(np.copy(pose.translation))
                if not self.origins:
                    rotations.append(np.copy(pose.rotation))
                if jacobians:
                    derivatives.append(np.copy(self.model.jacobian(qi, name)))
            p.append(positions)
            r.append(rotations)
            j.append(derivatives)
        return p, r, j

    def evaluate(self, q, *, jacobians=False):
        p, r, j = self._frames(q, jacobians)
        shape = (len(q), len(self.names))
        p = _real_qp_array(p, 3, "frame positions")
        if p.shape != shape + (3,):
            raise ValueError("invalid frame position dimensions")
        if jacobians:
            j = _real_qp_array(j, 4, "frame Jacobians")
            if j.shape != shape + (6, q.shape[1]):
                raise ValueError("frame Jacobian must be 6 by joints")
        if self.origins:
            return p, j[:, :, :3] if jacobians else None

        r = _real_qp_array(r, 4, "frame rotations")
        if r.shape != shape + (3, 3):
            raise ValueError("invalid frame rotation dimensions")
        # World displacement from the origin of each observer to its point.
        rel, ref = self.relative, self.observers
        arm = np.einsum("nfij,fj->nfi", r[:, self.index], self.offsets)
        d = p[:, self.index] + arm
        d[:, rel] -= p[:, ref]
        local = r[:, ref].swapaxes(-1, -2)
        out = None
        if jacobians:
            # Point speed adds omega x arm. Differentiating the observer's
            # inverse rotation contributes -omega_ref x d before rotation.
            out = j[:, self.index, :3] - _skew(arm) @ j[:, self.index, 3:]
            out[:, rel] = local @ (out[:, rel] - j[:, ref, :3] + _skew(d[:, rel]) @ j[:, ref, 3:])
        d[:, rel] = np.einsum("nfij,nfj->nfi", local, d[:, rel])
        if not np.isfinite(d).all() or (out is not None and not np.isfinite(out).all()):
            raise ValueError("nonfinite point kinematics")
        return d, out
