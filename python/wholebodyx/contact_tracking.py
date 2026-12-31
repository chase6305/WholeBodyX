"""Causal kinematic tracking for stationary contacts and intermittent encoders."""

from dataclasses import replace

import numpy as np

from .contact_wbc import _joint_correction, _rate, _validate_anchors
from .dynamics_types import DynamicsState


class FixedContactTracker:
    """Fit actuator states with trusted base pose and twist and fixed sole poses.

    Each input is a DynamicsState, typically after joint encoder fusion.
    Set propagate=True during an angle outage to substitute a trapezoidal
    prediction using contact-corrected rates for all measured joint angles.
    Always supply current rates. Reset after a rate gap. Construct a new
    tracker if the active contacts or their anchors change.

    With stabilization_rate=None, fit stationary anchors and zero contact
    twist. A positive rate additionally models local integration error from
    a trapezoidal plant with critically damped contact stabilization. Use
    only when that integration scheme and rate are known. This is not a
    slip detector or a bound on encoder error.
    """

    def __init__(self, dynamics, anchors, *, position_damping, velocity_damping,
                 stabilization_rate=None):
        try:
            anchors = tuple(anchors)
        except TypeError as exc:
            raise ValueError("expected an iterable of contact anchors") from exc
        _validate_anchors(dynamics, anchors, len(dynamics.contacts))
        self._anchors = tuple(a.copy() for a in anchors)
        self._robot = dynamics
        self._position = _rate(position_damping, "position_damping")
        self._velocity = _rate(velocity_damping, "velocity_damping")
        self._rate = None if stabilization_rate is None else _rate(
            stabilization_rate, "stabilization_rate"
        )
        self.reset()

    def reset(self):
        """Forget the joint state and modeled integration error, retaining anchors."""
        self._last = None
        self._offset = np.zeros(6*len(self._anchors))
        self._twist = np.zeros_like(self._offset)

    def _kinematics(self, q, *, poses=True):
        # Internal configurations have the shape and orientation of a
        # validated state or a free-flyer integration. Guard arithmetic
        # overflow before passing the intermediate array to Pinocchio.
        if not np.isfinite(q).all():
            raise ArithmeticError("nonfinite contact prediction")
        return self._robot._contact_kinematics_at(q, poses=poses)

    def _predict(self, state, dt):
        robot, last = self._robot, self._last
        integrate = robot.pin.integrate
        # Fit the new rate at a provisional pose before using it in the
        # midpoint update. No current joint angle enters the prediction.
        q = integrate(robot.model, last.q, dt*last.v)
        j, _ = self._kinematics(q, poses=False)
        v = state.v.copy()
        v[6:] += _joint_correction(j[:, 6:], self._twist-j@v, self._velocity)
        q = integrate(robot.model, last.q, .5*dt*(last.v+v))
        if self._rate is None:
            return q, self._offset, self._twist

        old, j0, drift = robot._contact_motion(last.q, last.v)
        j1, poses = self._kinematics(q)
        motion = np.concatenate([
            robot.pin.log6(a.inverse()*b).vector for a, b in zip(old, poses)
        ])
        # Keep only the numerical defects between the local motion and
        # its discrete approximations. Do not integrate the measured
        # foot speed directly, which would accumulate sensor errors.
        pose_defect = motion - .5*dt*(j0@last.v+j1@v)
        twist_defect = (j1-j0)@v - dt*drift
        k = self._rate
        twist = self._twist - dt*(k*k*self._offset+2*k*self._twist) + twist_defect
        offset = self._offset + .5*dt*(self._twist+twist) + pose_defect
        return q, offset, twist

    def update(self, state, *, propagate=False):
        """Return a new estimate. Commit history only after both fits succeed."""
        if not isinstance(state, DynamicsState) or not isinstance(propagate, (bool, np.bool_)):
            raise ValueError("expected a DynamicsState and a boolean propagate flag")
        robot = self._robot
        robot.validate_state(state)
        offset, twist = self._offset, self._twist
        q = state.q.copy()
        if self._last is None:
            if propagate:
                raise ValueError("the first update requires joint positions")
        else:
            dt = state.stamp-self._last.stamp
            if not 0. < dt <= .02+1.e-12:
                raise ValueError("expected increasing timestamps at most 20 ms apart")
            if self._rate is not None and self._rate*dt >= 1.:
                raise ValueError("stabilization_rate times the step must be below one")
            if propagate or self._rate is not None:
                predicted, offset, twist = self._predict(state, dt)
                if propagate:
                    q[7:] = predicted[7:]

        j, poses = self._kinematics(q)
        # The anchors are private, validated snapshots. Only the new
        # residuals change from one control tick to the next.
        error = np.concatenate([
            robot.pin.log6(a.inverse()*b).vector for a, b in zip(poses, self._anchors)
        ])
        q[7:] += _joint_correction(j[:, 6:], error+offset, self._position)
        j, _ = self._kinematics(q, poses=False)
        v = state.v.copy()
        v[6:] += _joint_correction(j[:, 6:], twist-j@v, self._velocity)
        result = replace(state, q=q, v=v)
        self._last, self._offset, self._twist = result, offset, twist
        return result
