"""World-aligned [linear; angular] Jacobians and fixed-base model adapters."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Protocol

import numpy as np

from .types import JointLimits, array


@dataclass(frozen=True)
class Pose:
    translation: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        translation = array(self.translation, 1, "translation")
        rotation = array(self.rotation, 2, "rotation")
        if translation.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("pose requires 3-D translation and 3x3 rotation")
        # Negated <= checks also reject nonfinite products of finite inputs.
        if (
            not np.max(np.abs(rotation.T @ rotation - np.eye(3))) <= 1e-8
            or not abs(np.linalg.det(rotation) - 1.0) <= 1e-8 + 1e-5
        ):
            raise ValueError("rotation must belong to SO(3)")
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "rotation", rotation)

    @classmethod
    def _from_planar(cls, translation, cosine, sine):
        """Build a pose from an owned translation and a single angle's trig values."""
        if not np.isfinite(translation).all():
            raise ValueError("translation must be a finite 1-D array")
        if not isfinite(cosine) or not isfinite(sine):
            raise ValueError("rotation must be a finite 2-D array")
        rotation = np.array(
            [[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]]
        )
        translation.setflags(write=False)
        rotation.setflags(write=False)
        pose = object.__new__(cls)
        object.__setattr__(pose, "translation", translation)
        object.__setattr__(pose, "rotation", rotation)
        return pose


class RobotModel(Protocol):
    joint_names: tuple[str, ...]
    limits: JointLimits

    def pose(self, q, frame: str) -> Pose: ...

    def jacobian(self, q, frame: str) -> np.ndarray: ...


def _configuration_path(configurations, joints):
    if np.iscomplexobj(configurations):
        raise ValueError("configurations must be real")
    q = array(configurations, 2, "configurations")
    if q.shape[1] != joints:
        raise ValueError("configuration dimensions differ")
    return q


class PlanarDualArm:
    """Analytic 2 x 3R test fixture, not a humanoid or a dynamics simulator."""

    joint_names = tuple(f"{side}_{j}" for side in ("left", "right") for j in range(3))

    def __init__(self):
        self.lengths = np.array([0.4, 0.3, 0.2])
        self.limits = JointLimits(np.full(6, -2.8), np.full(6, 2.8), np.ones(6), np.full(6, 4.0))

    def _chain(self, q, frame):
        q = array(q, 1, "q")
        if q.size != 6:
            raise ValueError("planar dual arm needs six joints")
        if frame not in ("left_ee", "right_ee"):
            raise ValueError(f"unknown frame: {frame}")
        offset = 0 if frame == "left_ee" else 3
        return np.cumsum(q[offset : offset + 3]), offset

    def pose(self, q, frame):
        theta, offset = self._chain(q, frame)
        cosine, sine = np.cos(theta), np.sin(theta)
        translation = np.array(
            [self.lengths @ cosine, self.lengths @ sine + (0.4 if offset == 0 else -0.4), 0.0],
            dtype=float,
        )
        # All joints rotate around world Z. Reuse the terminal sine/cosine
        # already evaluated for translation instead of a general rotvec conversion.
        return Pose._from_planar(translation, cosine[-1], sine[-1])

    @staticmethod
    def _batch_angles(q, frame):
        if frame not in ("left_ee", "right_ee"):
            raise ValueError(f"unknown frame: {frame}")
        offset = 0 if frame == "left_ee" else 3
        return np.cumsum(q[:, offset:offset + 3], axis=1), offset

    def translations(self, configurations, frame):
        """Batch end-effector positions for an (N, 6) trajectory, including N=0.

        Avoid constructing and validating rotations when only positions are
        needed. The returned (N, 3) array owns its storage.
        """
        return self._translations(_configuration_path(configurations, 6), frame)

    def _translations(self, q, frame):
        theta, offset = self._batch_angles(q, frame)
        positions = np.zeros((len(q), 3))
        positions[:, 0] = np.cos(theta) @ self.lengths
        positions[:, 1] = np.sin(theta) @ self.lengths + (0.4 if offset == 0 else -0.4)
        return positions

    def frame_translations(self, configurations, frames):
        """Return world positions in (knot, frame, xyz) order."""
        q = _configuration_path(configurations, 6)
        frames = tuple(frames)
        out = np.empty((len(q), len(frames), 3))
        for i, frame in enumerate(frames):
            out[:, i] = self._translations(q, frame)
        return out

    def translation_jacobians(self, configurations, frames):
        """Return world linear Jacobians in (knot, frame, xyz, joint) order."""
        q = _configuration_path(configurations, 6)
        frames = tuple(frames)
        out = np.zeros((len(q), len(frames), 3, 6))
        for i, frame in enumerate(frames):
            theta, start = self._batch_angles(q, frame)
            x, y = self.lengths*np.cos(theta), self.lengths*np.sin(theta)
            out[:, i, 0, start:start+3] = -np.cumsum(y[:, ::-1], axis=1)[:, ::-1]
            out[:, i, 1, start:start+3] = np.cumsum(x[:, ::-1], axis=1)[:, ::-1]
        return out

    def jacobian(self, q, frame):
        theta, offset = self._chain(q, frame)
        jacobian = np.zeros((6, 6))
        jacobian[0, offset : offset + 3] = -np.cumsum((self.lengths * np.sin(theta))[::-1])[::-1]
        jacobian[1, offset : offset + 3] = np.cumsum((self.lengths * np.cos(theta))[::-1])[::-1]
        jacobian[5, offset : offset + 3] = 1
        return jacobian


class PinocchioModel:
    """Optional URDF adapter. Each instance owns its Pinocchio Data workspace."""

    def __init__(self, urdf):
        import pinocchio as pin

        self._pin = pin
        self._model = pin.buildModelFromUrdf(str(Path(urdf).resolve(strict=True)))
        if self._model.nq != self._model.nv or any(
            j.nq != 1 or j.nv != 1 for j in self._model.joints[1:]
        ):
            raise ValueError(
                "initial URDF adapter supports fixed-base scalar Euclidean joints only"
            )
        self._data = self._model.createData()
        # The URDF topology is fixed for this adapter's lifetime. Cache only
        # successful name resolutions; invalid user input must not grow it.
        self._frame_ids = {}
        self.joint_names = tuple(self._model.names[1:])
        self.limits = JointLimits(
            self._model.lowerPositionLimit,
            self._model.upperPositionLimit,
            self._model.velocityLimit,
        )

    def _configuration(self, q):
        q = array(q, 1, "q")
        if q.size != self._model.nq:
            raise ValueError("configuration dimensions differ")
        return q

    def _frame_id(self, frame):
        frame_id = self._frame_ids.get(frame)
        if frame_id is None:
            if not self._model.existFrame(frame):
                raise ValueError(f"unknown frame: {frame}")
            frame_id = self._model.getFrameId(frame)
            self._frame_ids[frame] = frame_id
        return frame_id

    def _pose_from_fk(self, frame_id):
        placement = self._pin.updateFramePlacement(self._model, self._data, frame_id)
        return Pose(placement.translation, placement.rotation)

    def pose(self, q, frame):
        q, frame_id = self._configuration(q), self._frame_id(frame)
        self._pin.forwardKinematics(self._model, self._data, q)
        return self._pose_from_fk(frame_id)

    def poses(self, q, frames):
        """Snapshot the requested frames in order after one joint FK pass."""
        q = self._configuration(q)
        frame_ids = tuple(map(self._frame_id, frames))
        if frame_ids:
            self._pin.forwardKinematics(self._model, self._data, q)
        return tuple(map(self._pose_from_fk, frame_ids))

    def frame_translations(self, configurations, frames):
        """Return (knot, frame, xyz) positions with one FK pass per knot."""
        q = _configuration_path(configurations, self._model.nq)
        ids = tuple(map(self._frame_id, frames))
        out = np.empty((len(q), len(ids), 3))
        if not ids:
            return out
        for i, qi in enumerate(q):
            self._pin.forwardKinematics(self._model, self._data, qi)
            for f, frame_id in enumerate(ids):
                pose = self._pin.updateFramePlacement(self._model, self._data, frame_id)
                out[i, f] = pose.translation
        return out

    def translation_jacobians(self, configurations, frames):
        """Return (knot, frame, xyz, joint) Jacobians sharing each joint pass."""
        q = _configuration_path(configurations, self._model.nq)
        ids = tuple(map(self._frame_id, frames))
        world = self._pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        out = np.empty((len(q), len(ids), 3, self._model.nv))
        if not ids:
            return out
        for i, qi in enumerate(q):
            self._pin.computeJointJacobians(self._model, self._data, qi)
            for f, frame_id in enumerate(ids):
                jac = self._pin.getFrameJacobian(self._model, self._data, frame_id, world)
                out[i, f] = jac.reshape(6, self._model.nv)[:3]
        return out

    def jacobian(self, q, frame):
        q, frame_id = self._configuration(q), self._frame_id(frame)
        return np.array(
            self._pin.computeFrameJacobian(
                self._model, self._data, q, frame_id, self._pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            ),
            copy=True,
        ).reshape(6, self._model.nv)
