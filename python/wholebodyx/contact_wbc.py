"""Fixed-contact inverse dynamics with force uncertainty and CoM priorities."""

from dataclasses import dataclass, replace
from math import sqrt, ulp

import numpy as np
from scipy.linalg import qr
from scipy.linalg.lapack import dgelsy

from ._contact_qp import ACTIVE_TOLERANCE, constraint_violation
from .constrained_wbc import _find_feasible, _Infeasible
from .dynamics import (ContactWBC, _forward_full_rank_solution,
                       _forward_system, _FORWARD_RANK_CUTOFF)
from .qp import QPResult, _immutable, _real_qp_array
from .task_wbc import _fit
from .types import _braking_speed, positive


def estimate_fixed_contact_velocity(dynamics, state, *, damping):
    """Return a state with joint velocities fitted to stationary contacts.

    Assume a reliable base twist and fixed, non-slipping contacts. Keep the
    pose, timestamp and base velocity. Penalize the measured contact twist
    (numerical SI units, one metre per radian) and the joint correction
    weighted by positive damping. Unobservable directions retain their
    measured velocity. This estimate supplies no uncertainty bound.
    """
    damping = _rate(damping, "damping")
    jacobian, _ = dynamics.contact_kinematics(state, poses=False)
    correction = _joint_correction(jacobian[:, 6:], -jacobian @ state.v, damping)
    velocity = state.v.copy()
    velocity[6:] += correction
    return replace(state, v=velocity)


def _joint_correction(joints, error, damping):
    # Solve the augmented problem directly, without squaring its condition
    # number. The regularizer also covers redundant contact constraints.
    rows, count = joints.shape
    matrix = np.zeros((rows+count, count), order="F")
    matrix[:rows] = joints
    matrix[rows:].flat[::count+1] = damping
    rhs = np.zeros(rows+count)
    rhs[:rows] = error
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        raise ArithmeticError("nonfinite fixed-contact measurement system")

    # The smallest singular value is at least damping. Use pivoted QR
    # when this lower bound is well clear of the SVD rank cutoff, even
    # using the Frobenius upper bound on the largest singular value.
    cutoff = np.finfo(float).eps*(rows+count)
    if count and damping > max(1.e-8, 8*cutoff)*np.linalg.norm(matrix):
        # One RHS, rows+count >= count. DGELSY needs at least 4*n+1
        # work entries here. Allow room for a blocked factorization.
        _, solution, _, rank, status = dgelsy(
            matrix, rhs[:, None], np.zeros(count, dtype=np.int32),
            cutoff, 64*(count+1), overwrite_a=True, overwrite_b=True,
        )
        if status:
            raise ArithmeticError("fixed-contact QR solve failed")
        correction = solution[:count, 0]
    else:
        correction, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    if rank != joints.shape[1] or not np.isfinite(correction).all():
        raise ArithmeticError("unreliable fixed-contact measurement correction")
    return correction


def estimate_fixed_contact_position(dynamics, state, anchors, *, damping):
    """Fit small joint encoder errors to known, stationary contact poses.

    Take one damped Gauss-Newton step with local contact twists. The
    base pose, all velocities and the timestamp remain unchanged. Supply
    anchors in model contact order, e.g. the controller's initial poses.
    A trusted base pose and non-slipping contacts are required. Apply any
    velocity fit afterwards so it uses the updated contact Jacobian.
    """
    damping = _rate(damping, "damping")
    jacobian, poses = dynamics.contact_kinematics(state)
    _validate_anchors(dynamics, anchors, len(poses))
    error = np.concatenate([
        dynamics.pin.log6(pose.inverse()*anchor).vector.copy() for pose, anchor in zip(poses, anchors)
    ])
    if not np.isfinite(error).all():
        raise ValueError("invalid contact pose residual")
    q = state.q.copy()
    q[7:] += _joint_correction(jacobian[:, 6:], error, damping)
    return replace(state, q=q)


def _validate_anchors(dynamics, anchors, count):
    if len(anchors) != count:
        raise ValueError("expected one anchor per contact")
    for anchor in anchors:
        if (not isinstance(anchor, dynamics.pin.SE3) or not np.isfinite(anchor.translation).all()
                or not np.isfinite(anchor.rotation).all()
                or np.linalg.norm(anchor.rotation.T @ anchor.rotation - np.eye(3)) > 1.e-8
                or np.linalg.det(anchor.rotation) <= 0.):
            raise ValueError("expected finite rigid contact anchors")


def _force_basis(value, nv):
    matrix = _real_qp_array(value, 2, "force basis")
    if matrix.shape[0] != nv or not matrix.shape[1]:
        raise ValueError("force basis must have nv rows and at least one column")
    return _immutable(matrix)


def _radius(value, count, name):
    radius = np.asarray(value)
    if radius.dtype.kind not in "iuf" or radius.shape not in ((), (count,)):
        raise ValueError(f"{name} must be a scalar or a vector of length {count}")
    radius = _immutable(np.broadcast_to(radius, (count,)))
    if not (radius >= 0.).all():
        raise ValueError(f"{name} must be nonnegative")
    return radius


def _response_residual(system, response, rhs):
    # The columns can contribute simultaneously anywhere in the force box.
    return np.max(np.abs(system @ response-rhs).sum(axis=1))


def _response(terms, basis):
    """Change of acceleration and wrench at fixed torque and contact acceleration."""
    system = _forward_system(terms.mass, terms.contact_jacobian)
    rhs = np.zeros((len(system), basis.shape[1]))
    rhs[:len(basis)] = basis
    response = _forward_full_rank_solution(system, rhs)
    if response is not None and _response_residual(system, response, rhs) <= ACTIVE_TOLERANCE:
        return response
    response, _, rank, _ = np.linalg.lstsq(system, rhs, rcond=_FORWARD_RANK_CUTOFF)
    if rank != len(system):
        # Even the nominal QP can choose an internal force different from
        # the minimum-norm reaction of the forward simulator in this case.
        raise RuntimeError("force bounds require unique fixed-contact reactions")
    if not _response_residual(system, response, rhs) <= ACTIVE_TOLERANCE:
        raise RuntimeError("unreliable fixed-contact force response")
    return response


def _braking_acceleration(distance, speed, dt):
    """Upper bound on acceleration towards one limit using trapezoidal travel."""
    # After this tick the velocity is u. Stopping with deceleration 20
    # uses dt*(speed+u)/2 now, then dt*u/2 and the remaining positive
    # samples of u - k*20*dt. A negative budget requires reversing now.
    budget = distance - .5*dt*speed
    u = np.where(budget < 0., 2.*budget/dt, _braking_speed(budget, 20., dt))
    return (u-speed)/dt


def _rate(value, name, count=None):
    values = np.asarray(value)
    if count is not None and values.ndim:
        if values.shape != (count,) or values.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a scalar or a vector of length {count}")
        rates = _immutable(values)
        if not np.isfinite(rates).all() or (rates <= 0.).any():
            raise ValueError(f"{name} must be positive and finite")
        return rates
    if values.ndim or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real scalar")
    return positive(value, name)


def _contraction_gains(rate, dt, name, decay=None):
    """Acceleration gains for a trapezoidal position and filtered error band."""
    if np.any(rate*dt > 2.):
        raise ValueError(f"{name} * dt must not exceed 2")
    # With z = e + e_dot/rate and rho(r) = (1-r*dt/2)/(1+r*dt/2),
    # a = -kp*e - kd*e_dot + kp*w gives two convex updates:
    # z_next = rho(decay)*z + (1-rho(decay))*w
    # e_next = rho(rate)*e + (1-rho(rate))*(z + z_next)/2.
    b = 1. + .5*rate*dt
    if decay is None:
        kp = (rate/b)*(rate/b)
        kd = (rate/b)*(1. + 1./b)
    else:
        decay_name = name.removesuffix("_rate") + "_decay_rate"
        if decay*dt > 2.:
            raise ValueError(f"{decay_name} * dt must not exceed 2")
        divisor = 1. + .5*decay*dt
        if divisor == 1.:
            raise ValueError(f"{decay_name} cannot be represented at the control interval")
        pole = decay/divisor
        kp = (rate/b)*pole
        kd = rate/b + pole/b
    if not np.all(np.isfinite(kp) & np.isfinite(kd) & (kp > 0.) & (b > 1.)):
        raise ValueError(f"{name} gains cannot be represented at the control interval")
    return kp, kd


class _GainCache:
    """Keep one validated gain pair per task, independent of solver history."""

    def __init__(self, name):
        self.name = name
        self._entry = None

    def __call__(self, rate, dt, decay=None):
        if type(dt) is not float:
            return _contraction_gains(rate, dt, self.name, decay)
        # A read-only array can still change shape or strides. Compare the
        # small vector by value, without retaining external array metadata.
        vector = isinstance(rate, np.ndarray)
        rate_key = (rate.shape, rate.dtype, rate.tobytes()) if vector else rate
        key = rate_key, dt, decay
        if self._entry is not None and self._entry[0] == key:
            return self._entry[1]
        gains = _contraction_gains(rate, dt, self.name, decay)
        if vector:
            gains = tuple(_immutable(x) for x in gains)
        self._entry = key, gains
        return gains


def _affine_space(matrix, rhs):
    """Particular solution and orthonormal free directions, including dependent rows."""
    u, singular, vt = np.linalg.svd(matrix, full_matrices=True)
    tol = 64*np.finfo(float).eps*max(matrix.shape)*max(1., singular.max(initial=0.))
    rank = np.count_nonzero(singular > tol)
    point = vt[:rank].T @ ((u[:, :rank].T @ rhs)/singular[:rank])
    if np.max(abs(matrix @ point-rhs), initial=0.) > ACTIVE_TOLERANCE:
        raise _Infeasible("inconsistent inverse-dynamics equalities")
    return point, vt[rank:].T


def _warm_position(faces, room, guess, active):
    """Project a previous decision onto the current candidate faces."""
    if active.any():
        rows = faces[active]
        step = np.linalg.lstsq(rows, room[active]-rows @ guess, rcond=1.e-9)[0]
        trial = guess + step
        if np.max(faces @ trial-room, initial=0.) <= 1.e-12:
            return trial
    # When the active set changed, prefer the less violated starting point
    # for phase I. The old decision is never assumed to be feasible.
    if np.max(faces @ guess-room, initial=0.) < np.max(-room, initial=0.):
        return guess
    return np.zeros_like(guess)


def _crossed_start(faces, room, guess):
    """Repair the previous decision using only bounds crossed in the current QP."""
    best = np.zeros_like(guess)
    score = (-room).max(initial=0.)
    error = (faces @ guess - room).max(initial=0.)
    if error < score:
        score, best = error, guess
    if score <= 1.e-12:
        return best
    proposed = np.zeros(len(room), dtype=bool)
    x = best
    # Bound the initializer cost. Conflicting faces may make an exact
    # correction impossible. The caller still runs phase I when needed.
    for _ in range(6):
        proposed |= faces @ x - room > 1.e-12
        rows = faces[proposed]
        x = guess + np.linalg.lstsq(rows, room[proposed] - rows @ guess, rcond=1.e-9)[0]
        residual = faces @ x - room
        high = residual.max(initial=0.)
        if high < score:
            score, best = high, x
            if high <= 1.e-12:
                break
        if residual[proposed].max(initial=0.) > 1.e-10:
            break
    return best


def _tight_faces(matrix, room):
    """Independent tight inequalities in the current task's free space."""
    tight = np.flatnonzero(np.abs(room) <= 1.e-12)
    if not len(tight) or not matrix.shape[1]:
        return ()
    _, r, pivots = qr(matrix[tight].T, mode="economic", pivoting=True)
    rank = np.count_nonzero(np.abs(np.diag(r)) > 1.e-9)
    return tight[pivots[:rank]]


def _projection_fit(solver):
    if not isinstance(solver, str) or solver not in ("python", "native"):
        raise ValueError("projection_solver must be python or native")
    if solver == "python":
        return _fit
    from .native import _extension

    module = _extension()
    kernel = getattr(module, "_contact_fit", None)
    if not callable(kernel):
        raise ImportError("Rebuild wholebodyx-native with contact projection support")

    def fit(a, b, c, d, *, initial_active=(), binding_atol=1.e-9):
        result = kernel(a, b, c, d, initial_active, binding_atol)
        if result is None:
            # Ambiguous rank or residual. Repeat with the original SVD path.
            return _fit(a, b, c, d, initial_active=initial_active, binding_atol=binding_atol)
        return result

    return fit


def _project_contact(scaled, task, target, warm=None, *, fit=_fit):
    """Optionally project and lock the CoM request before solving the weighted QP."""
    hessian, gradient, matrix, lower, upper = scaled
    fixed = (lower == upper) & np.isfinite(lower)
    origin, basis = _affine_space(matrix[fixed], lower[fixed])
    above = ~fixed & np.isfinite(upper)
    below = ~fixed & np.isfinite(lower)
    faces = np.vstack((matrix[above], -matrix[below]))
    room = np.r_[upper[above], -lower[below]] - faces @ origin
    faces = faces @ basis
    size = np.linalg.norm(faces, axis=1)
    free = size > 1.e-12
    if np.min(room[~free], initial=0.) < -ACTIVE_TOLERANCE:
        raise _Infeasible("a fixed inverse-dynamics row exceeds its bound")
    faces, room = faces[free]/size[free, None], room[free]/size[free]

    if warm is None:
        position = np.zeros(basis.shape[1])
    else:
        previous, seed = warm
        guess = basis.T @ (previous-origin)
        if seed is None:
            position = _crossed_start(faces, room, guess)
        else:
            active = np.r_[seed[above] > 0., seed[below] < 0.][free]
            position = _warm_position(faces, room, guess, active)
    iterations = 0
    if warm is None or np.max(faces @ position-room, initial=0.) > 1.e-12:
        iterations = _find_feasible(position, faces, room, fit=fit)
    if task is None:
        remaining = np.eye(basis.shape[1])
    else:
        primary = task @ basis
        slack = room-faces @ position
        step, count, binding = fit(
            primary, target-task @ (origin+basis @ position), faces, slack,
            initial_active=() if warm is None else _tight_faces(faces, slack),
            # Small positive duals can be significant at the CoM task
            # scale. Preserve them down to the absolute release tolerance
            # so their normals do not reappear as roundoff-sized blockers.
            binding_atol=1.e-11,
        )
        position += step
        iterations += count

        # Every optimum has the same CoM acceleration. Faces with positive
        # multipliers must also stay tight. Removing their normal directions
        # avoids repeated degenerate pivots at a saturated solution.
        locks = np.vstack((primary, faces[binding]))
        _, remaining = _affine_space(locks, np.zeros(len(locks)))
    decision = origin + basis @ position
    if task is not None:
        achieved = task @ decision
    if remaining.shape[1]:
        directions = basis @ remaining
        factor = np.linalg.cholesky(directions.T @ hessian @ directions)
        rhs = np.linalg.solve(factor, -directions.T @ (hessian @ decision + gradient))
        secondary = faces @ remaining
        slack = room-faces @ position
        step, count, _ = fit(
            factor.T, rhs, secondary, slack,
            initial_active=() if warm is None else _tight_faces(secondary, slack)
        )
        iterations += count
        decision += directions @ step
    if task is not None and not np.max(np.abs(task @ decision-achieved)) <= ACTIVE_TOLERANCE:
        raise ArithmeticError("secondary optimization changed the CoM acceleration")
    return decision, iterations


@dataclass(frozen=True)
class _CoMPrediction:
    end: float
    dt: float
    position: np.ndarray
    velocity: np.ndarray
    bias: np.ndarray

    def correct(self, measured_position, gains, limit):
        alpha, beta, gamma = gains
        error = measured_position - self.position
        position = self.position + alpha*error
        velocity = self.velocity + beta*error/self.dt
        bias = self.bias + gamma*error/self.dt/self.dt
        return position, velocity, np.clip(bias, -limit, limit)


def _observer_gains(gain, kalman_alpha):
    if kalman_alpha is not None:
        if gain is not None:
            raise ValueError("choose only one of com_observer_gain and com_kalman_alpha")
        if isinstance(kalman_alpha, np.ndarray):
            # Independent scalar filters in X, Y, Z. Preserve the scalar
            # formula (including its small-gain checks) on each axis.
            axes = [_observer_gains(None, float(a)) for a in kalman_alpha]
            return tuple(_immutable(row) for row in zip(*axes))
        if kalman_alpha >= 1.:
            raise ValueError("com_kalman_alpha must be in (0, 1)")
        # Steady-state discrete Kalman gain for [p, h*v, h²*b] and a
        # random walk on b. Evaluate 1-sqrt(1-alpha) without cancellation.
        root = sqrt(1. - kalman_alpha)
        d = kalman_alpha/(1. + root)
        gains = kalman_alpha, 2.*d*d, 2.*d**3/(1. + root)
    elif gain is not None:
        if gain > 1.:
            raise ValueError("com_observer_gain must be in (0, 1]")
        # Triple observer pole at 1 - gain for a fixed interval, constant
        # acceleration bias and no clipping.
        k = gain
        gains = 1. - (1. - k)**3, 1.5*k*k*(2. - k), k**3
    else:
        return None
    if min(gains) <= 0.:
        raise ValueError("CoM observer gains are too small to represent")
    return gains


def _build_step_metric(weights, pairs):
    """Disjoint 2x2 blocks keep the incremental torque cost convex."""
    entries = []
    used = set()
    try:
        pairs = tuple(pairs)
    except TypeError as exc:
        raise ValueError("torque_step_pairs must contain (i, j, coefficient) triples") from exc
    if not pairs:
        return (), None
    metric = np.diag(weights)
    for pair in pairs:
        try:
            i, j, rho = pair
        except (TypeError, ValueError) as exc:
            raise ValueError("torque_step_pairs must contain (i, j, coefficient) triples") from exc
        for index in (i, j):
            if (not isinstance(index, (int, np.integer)) or isinstance(index, bool)
                    or not 0 <= index < len(weights) or index in used):
                raise ValueError("torque_step_pairs require distinct, disjoint actuator indices")
            if weights[index] == 0.:
                raise ValueError("torque_step_pairs require positive weights for paired actuators")
            used.add(index)
        coefficient = np.asarray(rho)
        if coefficient.ndim or coefficient.dtype.kind not in "iuf" or not -1. <= float(rho) <= 1.:
            raise ValueError("torque_step_pairs coefficients must be real scalars in [-1, 1]")
        # Avoid overflow in the product of two otherwise representable weights.
        scale = weights[i] if weights[i] == weights[j] else sqrt(weights[i])*sqrt(weights[j])
        metric[i, j] = metric[j, i] = float(rho)*scale
        entries.append((int(i), int(j), float(rho)))
    return tuple(entries), _immutable(metric)


class RobustContactWBC(ContactWBC):
    """Weighted inverse dynamics with discrete braking and bounded external forces.

    force_basis is an (nv, k) matrix or a callback of the measured state.
    At the current tick any generalized force force_basis @ w, |w_i| <= 1,
    can act in addition to the nominal model. The same actuator torque must
    respect acceleration and wrench limits throughout this box. The default
    None only tightens the braking bounds. The optional posture_radius
    limits excursions around the initial joint positions. Set posture_rate
    in 1/s to damp motion as joints approach these or the physical limits.
    Optional joint_limit_margin is a nonnegative scalar or actuator vector
    in joint position units. It shrinks the model position interval before
    intersecting with the nominal posture band. The initial pose must fit.
    A scalar applies to all actuators. A vector uses model actuator order.
    posture_decay_rate optionally sets a common contraction rate for the
    filtered joint errors without changing their velocity envelopes. It
    defaults to each joint's posture_rate. Both rates require rate*dt <= 2.
    joint_velocity_error bounds the absolute velocity measurement error
    per actuator in rad/s for joint motion constraints only. Dynamics,
    contact reactions and task feedback still use the measured state.
    joint_speed_damping optionally specifies (threshold in rad/s, gain
    in 1/s). Add damping to the soft posture task only for the part of
    each measured joint velocity outside [-threshold, threshold].
    This does not tighten the velocity bounds or guarantee a peak speed.
    torque_step_limit bounds each actuator's change in N m per command.
    torque_step_weight penalizes squared changes in the weighted objective.
    Optional torque_step_pairs contains disjoint (i, j, rho) triples in
    zero-based actuator order. For weighted increments u_i = sqrt(w_i)
    times the torque change, a pair adds rho*u_i*u_j to the half-squared
    cost, with -1 <= rho <= 1. Negative rho favors same-sign changes.
    Both the limit and the cost use the last successful solve. The first command after reset
    uses initial_torque if supplied and omits both terms otherwise.
    torque_curvature_weight penalizes squared second differences in
    command order, starting with two available torques (initial_torque
    counts as one). It does not rescale with dt. Use a fixed cadence and
    reset after gaps or rejected commands. Neither cost relaxes limits.
    projection_solver="native" opts into the optional C++ contact fit
    kernel. The default "python" needs no extension. Both retain the
    original physical checks and level locks.
    projection_start="active" reuses previous active faces in the fallback
    solver. "crossed" instead repairs currently violated bounds. Both modes
    recheck feasibility and retry cold if the warm projection fails.
    com_tracking_rate sets a repeated discrete pole for the nominal CoM
    tracking error in 1/s, with rate * dt <= 2. A length-3 vector sets
    separate rates in world X, Y, Z order. Omitting it preserves the
    original position and velocity gains of 60 and 16.
    com_bias_limit enables one-step CoM acceleration bias compensation,
    clipped per world axis in m/s². com_bias_alpha sets the fraction of
    the latest residual used in each update. Alternatively, com_observer_gain
    in (0, 1] places three equal observer poles, or com_kalman_alpha in
    (0, 1) specifies the steady-state Kalman position gain for random-walk
    acceleration bias and white position noise at a fixed period. A length-3
    com_kalman_alpha selects independent gains for world X, Y and Z. The same
    limit caps the combined velocity and bias correction to the task.
    All modes require synchronized samples
    and the previous torque to have been applied for its full interval.
    Contacts must remain fixed.
    """

    def __init__(self, dynamics, initial, friction=.6, *, force_basis=None,
                 posture_radius=None, posture_rate=None,
                 posture_decay_rate=None, joint_velocity_error=None, joint_limit_margin=None,
                 torque_step_limit=None, torque_step_weight=0., torque_curvature_weight=0., initial_torque=None,
                 torque_step_pairs=(), joint_speed_damping=None,
                 com_bias_limit=None, com_bias_alpha=1., com_observer_gain=None,
                 com_tracking_rate=None, com_kalman_alpha=None, projection_start="active",
                 projection_solver="python"):
        super().__init__(dynamics, initial, friction)
        if force_basis is not None and not callable(force_basis):
            force_basis = _force_basis(force_basis, dynamics.nv)
        if not isinstance(projection_start, str) or projection_start not in ("active", "crossed"):
            raise ValueError("projection_start must be active or crossed")
        self._projection_start = projection_start
        self._fit = _projection_fit(projection_solver)
        self._projection_solver = projection_solver
        self._force_basis = force_basis
        self._posture_radius = (None if posture_radius is None else
                                _radius(posture_radius, dynamics.na, "posture_radius"))
        self._joint_limit_margin = None
        if joint_limit_margin is not None:
            margin = _radius(joint_limit_margin, dynamics.na, "joint_limit_margin")
            model = dynamics.model
            if (not np.isfinite(margin).all()
                    or np.any(initial.q[7:] < model.lowerPositionLimit[7:]+margin)
                    or np.any(initial.q[7:] > model.upperPositionLimit[7:]-margin)):
                raise ValueError("joint_limit_margin must be finite and leave room for the initial pose")
            self._joint_limit_margin = margin
        self._joint_speed_damping = None
        if joint_speed_damping is not None:
            values = np.asarray(joint_speed_damping)
            if (values.shape != (2,) or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all() or values[0] < 0. or values[1] <= 0.):
                raise ValueError("joint_speed_damping requires a nonnegative threshold and positive gain")
            self._joint_speed_damping = tuple(map(float, values))
        self._posture_gains = _GainCache("posture_rate")
        self._tracking_gains = _GainCache("com_tracking_rate")
        self._posture_rate = (None if posture_rate is None else
                              _rate(posture_rate, "posture_rate", dynamics.na))
        if posture_decay_rate is not None and posture_rate is None:
            raise ValueError("posture_decay_rate requires posture_rate")
        self._posture_decay_rate = (None if posture_decay_rate is None else
                                    _rate(posture_decay_rate, "posture_decay_rate"))
        self._joint_velocity_error = None
        if joint_velocity_error is not None:
            error = _radius(joint_velocity_error, dynamics.na, "joint_velocity_error")
            if not np.isfinite(error).all():
                raise ValueError("joint_velocity_error must be finite")
            self._joint_velocity_error = error
        self._torque_step_limit = (None if torque_step_limit is None else
                                   _radius(torque_step_limit, dynamics.na, "torque_step_limit"))
        weights = _radius(torque_step_weight, dynamics.na, "torque_step_weight")
        if not np.isfinite(weights).all():
            raise ValueError("torque_step_weight must be finite")
        self._torque_step_weight = weights
        curvature = _radius(torque_curvature_weight, dynamics.na, "torque_curvature_weight")
        if not np.isfinite(curvature).all():
            raise ValueError("torque_curvature_weight must be finite")
        self._torque_curvature_weight = curvature
        self._use_curvature = bool(curvature.any())
        self._previous_torque = None
        enabled = weights.any() or self._use_curvature
        self._step_indices = np.arange(dynamics.nv, dynamics.nv+dynamics.na) if enabled else None
        if self._step_indices is not None and np.any(
                weights > np.finfo(float).max/self._scale[self._step_indices]**2-curvature):
            raise ValueError("torque_step_weight plus torque_curvature_weight overflows the scaled QP")
        self._torque_step_pairs, self._step_metric = _build_step_metric(weights, torque_step_pairs)
        self._torque_slice = slice(dynamics.nv, dynamics.nv+dynamics.na)
        if initial_torque is not None:
            if np.asarray(initial_torque).dtype.kind not in "iuf":
                raise ValueError("initial_torque must be a real vector")
            initial_torque = _real_qp_array(initial_torque, 1, "initial_torque")
            if initial_torque.size != dynamics.na:
                raise ValueError("initial_torque must have one entry per actuator")
            initial_torque = _immutable(initial_torque)
        self._com_bias_alpha = _rate(com_bias_alpha, "com_bias_alpha")
        if self._com_bias_alpha > 1.:
            raise ValueError("com_bias_alpha must be in (0, 1]")
        if self._com_bias_alpha != 1. and com_bias_limit is None:
            raise ValueError("com_bias_alpha requires com_bias_limit")
        self._com_bias_limit = None
        if com_bias_limit is not None:
            self._com_bias_limit = _radius(com_bias_limit, 3, "com_bias_limit")
            if not np.isfinite(self._com_bias_limit).all():
                raise ValueError("com_bias_limit must be finite")
        self.com_tracking_rate = com_tracking_rate
        self._com_observer_gain = (None if com_observer_gain is None
                                   else _rate(com_observer_gain, "com_observer_gain"))
        self._com_kalman_alpha = (None if com_kalman_alpha is None
                                  else _rate(com_kalman_alpha, "com_kalman_alpha", 3))
        self._observer_gains = _observer_gains(self._com_observer_gain, self._com_kalman_alpha)
        if self._observer_gains is not None:
            if self._com_bias_limit is None or self._com_bias_alpha != 1.:
                raise ValueError("CoM observer requires com_bias_limit and com_bias_alpha=1")
        self._com_prediction = None
        self._motion_sample = None
        self._initial_torque = self._last_torque = initial_torque
        self._last_gradient = None

    projection_solver = property(lambda self: self._projection_solver)
    projection_start = property(lambda self: self._projection_start)
    com_kalman_alpha = property(lambda self: self._com_kalman_alpha)
    com_observer_gain = property(lambda self: self._com_observer_gain)
    com_bias_alpha = property(lambda self: self._com_bias_alpha)
    com_bias_limit = property(lambda self: self._com_bias_limit)
    initial_torque = property(lambda self: self._initial_torque)
    torque_step_limit = property(lambda self: self._torque_step_limit)
    torque_step_pairs = property(lambda self: self._torque_step_pairs)
    torque_step_weight = property(lambda self: self._torque_step_weight)
    torque_curvature_weight = property(lambda self: self._torque_curvature_weight)
    force_basis = property(lambda self: self._force_basis)
    joint_speed_damping = property(lambda self: self._joint_speed_damping)
    joint_limit_margin = property(lambda self: self._joint_limit_margin)
    posture_radius = property(lambda self: self._posture_radius)
    joint_velocity_error = property(lambda self: self._joint_velocity_error)
    posture_rate = property(lambda self: self._posture_rate)
    posture_decay_rate = property(lambda self: self._posture_decay_rate)

    def reset(self):
        super().reset()
        self._com_prediction = None
        self._motion_sample = None
        self._previous_torque = None
        self._last_torque = self.initial_torque
        self._last_gradient = None

    def _observer_state(self, state, terms):
        prior = self._com_prediction
        if prior is None or abs(state.stamp-prior.end) > min(4*ulp(prior.end), 1.e-6*prior.dt):
            return terms.com, terms.com_velocity, np.zeros(3)
        return prior.correct(terms.com, self._observer_gains, self.com_bias_limit)

    def _predict_com(self, state, terms, dt, acceleration):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            position, velocity, bias = self._observer_state(state, terms)
            actual = terms.com_jacobian @ acceleration + terms.com_drift + bias
            return _CoMPrediction(
                float(state.stamp) + float(dt), float(dt),
                position + dt*(velocity + .5*dt*actual), velocity + dt*actual, bias
            )

    @property
    def com_tracking_rate(self):
        """Soft CoM tracking rate (scalar or XYZ) in 1/s, or None for default gains.

        Assign between steps to schedule the soft response without clearing
        the observer or command history. As at construction, rate * dt must
        not exceed two at formulation time. Hard bounds are unchanged.
        """
        return self._com_tracking_rate

    @com_tracking_rate.setter
    def com_tracking_rate(self, value):
        self._com_tracking_rate = None if value is None else _rate(value, "com_tracking_rate", 3)

    def _com_task_gains(self, dt):
        if self.com_tracking_rate is None:
            return super()._com_task_gains(dt)
        return self._tracking_gains(self.com_tracking_rate, dt)

    def _com_task_target(self, state, terms, target, kd):
        if self._observer_gains is not None:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                _, velocity, bias = self._observer_state(state, terms)
                correction = bias + kd*(velocity-terms.com_velocity)
                return target - np.clip(correction, -self.com_bias_limit, self.com_bias_limit)
        if self._motion_sample is None:
            return target
        return target - self._estimate_com_bias(state, terms)

    def _estimate_com_bias(self, state, terms):
        if self._motion_sample is None:
            return np.zeros(3)
        end, dt, velocity, acceleration, previous = self._motion_sample
        if abs(state.stamp-end) > min(4*ulp(end), 1.e-6*dt):
            return np.zeros(3)
        # The previous command was optimized for nominal dynamics. Estimate
        # the unmodeled acceleration from the next measured velocity. Only
        # the nominal task is corrected, never the original robust bounds.
        with np.errstate(over="raise", invalid="raise"):
            residual = (state.v-velocity)/dt-acceleration
            alpha = self.com_bias_alpha
            bias = (1.-alpha)*previous + alpha*(terms.com_jacobian @ residual)
            return np.clip(bias, -self.com_bias_limit, self.com_bias_limit)

    def _joint_velocity_bounds(self, state):
        v = state.v[6:]
        error = self._joint_velocity_error
        return (v, v) if error is None else (v-error, v+error)

    def _contact_objective(self, state, hessian, gradient):
        if self.joint_speed_damping is not None:
            threshold, gain = self.joint_speed_damping
            velocity = state.v[6:]
            with np.errstate(over="raise", invalid="raise"):
                gradient[6:self.robot.nv] += gain*(velocity-np.clip(velocity, -threshold, threshold))
        indices = self._step_indices
        if self._last_torque is not None and indices is not None:
            with np.errstate(over="raise", invalid="raise"):
                if self._step_metric is None:
                    hessian[indices, indices] += self.torque_step_weight
                    gradient[indices] -= self.torque_step_weight*self._last_torque
                else:
                    block = self._torque_slice
                    hessian[block, block] += self._step_metric
                    gradient[block] -= self._step_metric @ self._last_torque
                if self._previous_torque is not None:
                    predicted = 2.*self._last_torque-self._previous_torque
                    hessian[indices, indices] += self.torque_curvature_weight
                    gradient[indices] -= self.torque_curvature_weight*predicted

    def _contact_constraints(self, state, dt, terms, constraint, lower, upper, reference, velocity_bounds):
        robot = self.robot
        model, nv = robot.model, robot.nv
        q = state.q[7:]
        v_min, v_max = velocity_bounds
        low, high = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
        if self.joint_limit_margin is not None:
            low = low+self.joint_limit_margin
            high = high-self.joint_limit_margin
        if self.posture_radius is not None:
            low = np.maximum(low, self.nominal[7:]-self.posture_radius)
            high = np.minimum(high, self.nominal[7:]+self.posture_radius)
        joints = slice(self._bounds_start+6, self._bounds_start+nv)
        # Both directions use the same discrete stopping calculation.
        distance = np.stack((q-low, high-q))
        speed = np.stack((-v_min, v_max))
        brake_low, brake_high = _braking_acceleration(distance, speed, dt)
        lower[joints] = np.maximum(lower[joints], -brake_low)
        upper[joints] = np.minimum(upper[joints], brake_high)
        if self.posture_rate is not None:
            kp, kd = self._posture_gains(self.posture_rate, dt, self.posture_decay_rate)
            lower[joints] = np.maximum(lower[joints], kp*(low-q)-kd*v_min)
            upper[joints] = np.minimum(upper[joints], kp*(high-q)-kd*v_max)
        if self._last_torque is not None and self.torque_step_limit is not None:
            torque = slice(self._bounds_start+nv, self._cone_start)
            lower[torque] = np.maximum(lower[torque], self._last_torque-self.torque_step_limit)
            upper[torque] = np.minimum(upper[torque], self._last_torque+self.torque_step_limit)
        basis = self.force_basis
        if callable(basis):
            basis = _force_basis(basis(state), nv)
        if basis is None or not basis.any():
            return constraint, lower, upper
        response = _response(terms, basis)
        change = np.zeros((constraint.shape[1], basis.shape[1]))
        change[:nv] = response[:nv]
        change[nv+robot.na:] = response[nv:]
        # The disturbance enters the dynamics RHS, so the nominal equality
        # rows stay unchanged. Each remaining row has an exact box support.
        rows = slice(self._bounds_start, None)
        radius = np.abs(constraint[rows] @ change).sum(axis=1)
        if not np.isfinite(radius).all():
            raise RuntimeError("nonfinite fixed-contact force margin")
        lower[rows] += radius
        upper[rows] -= radius
        return constraint, lower, upper

    def solve(self, state, target_com, dt=.005, *, target_velocity=None, target_acceleration=None):
        formulation = self.formulate(
            state, target_com, dt, target_velocity=target_velocity,
            target_acceleration=target_acceleration
        )
        return self._solve_formulation(state, dt, formulation)

    def _solve_formulation(self, state, dt, formulation, target=None):
        problem, terms, contact_rhs = formulation
        with np.errstate(over="raise", invalid="raise"):
            exact = scaled = self._scaled_problem(problem)
        task = None
        if target is not None:
            # A checked equality-constrained optimum solves both levels
            # when the requested CoM acceleration can be reached exactly.
            task = np.zeros((3, len(self._scale)))
            task[:, :self.robot.nv] = terms.com_jacobian
            task *= self._scale
            exact = scaled._replace(
                constraint=np.vstack((scaled.constraint, task)),
                lower=np.r_[scaled.lower, target], upper=np.r_[scaled.upper, target]
            )
        # A large target reversal can require dropping every old constraint.
        # Reuse only if the change in the scaled linear objective is smaller
        # than both the previous and current objectives' linear terms.
        old, new = self._last_gradient, scaled.gradient
        reuse = old is not None and np.linalg.norm(old-new) <= min(
            np.linalg.norm(old), np.linalg.norm(new)
        )
        seed = self._last_dual if reuse else np.zeros_like(exact.lower)
        candidate = self._try_working_set(problem, exact, seed)
        if candidate is not None:
            result, dual = candidate
            if task is not None:
                result = replace(result, detail="exact CoM working set")
        else:
            rows = len(scaled.lower)
            starts = [None]
            if reuse:
                faces = seed[:rows] if self.projection_start == "active" else None
                starts.insert(0, (self.previous/self._scale, faces))
            for start in starts:
                try:
                    with np.errstate(invalid="raise", over="raise", divide="raise"):
                        decision, count = _project_contact(scaled, task, target, start, fit=self._fit)
                        physical = decision*self._scale
                        violation = constraint_violation(
                            problem.constraint, problem.lower, problem.upper, physical
                        )
                        if not violation <= ACTIVE_TOLERANCE:
                            raise ArithmeticError(f"contact constraint violation: {violation}")
                    break
                except (_Infeasible, ArithmeticError, np.linalg.LinAlgError) as exc:
                    # A stale guess cannot establish infeasibility. Retry cold.
                    if start is None:
                        raise RuntimeError(f"contact projection failed: {exc}") from exc
            detail = "projected CoM" if task is not None else "projected contact QP"
            result = QPResult("solved", physical, count, violation, detail)
            # The next working set only uses the signs of the seed. Recover
            # those from the checked solution after a projection as well.
            values = scaled.constraint @ decision
            dual = np.zeros_like(exact.lower)
            dual[:rows] = np.where(abs(values-scaled.lower) < 1.e-9, -1.,
                                   np.where(abs(values-scaled.upper) < 1.e-9, 1., 0.))
        # Keep formulation side-effect free. Commit the filter only alongside
        # a command that passed all solution checks.
        if self._observer_gains is not None:
            prediction = self._predict_com(state, terms, dt, result.x[:self.robot.nv])
        elif self.com_bias_limit is not None:
            bias = self._estimate_com_bias(state, terms)
        outcome = self._control_result(state, dt, terms, contact_rhs, result, dual)
        if self._observer_gains is not None:
            self._com_prediction = prediction
        elif self.com_bias_limit is not None:
            self._motion_sample = (outcome.command.valid_until, float(dt), _immutable(state.v),
                                   outcome.acceleration, bias)
        if self._use_curvature:
            self._previous_torque = self._last_torque
        self._last_torque = outcome.command.torque
        self._last_gradient = scaled.gradient
        return outcome


class PriorityContactWBC(RobustContactWBC):
    """Track CoM acceleration first, then optimize posture, effort and load sharing.

    The primary objective minimizes the Euclidean norm of the nominal
    acceleration error. All levels respect the same physical constraints,
    including any external force box. formulate() exposes the secondary
    QP and its constraints. formulate_levels() also returns the primary RHS.
    """

    def formulate_levels(self, state, target_com, dt=.005, *, target_velocity=None,
                         target_acceleration=None):
        """Return (ContactFormulation, desired CoM acceleration minus drift)."""
        return self._formulate(state, target_com, dt, target_velocity, target_acceleration)

    def solve(self, state, target_com, dt=.005, *, target_velocity=None, target_acceleration=None):
        formulation, target = self.formulate_levels(
            state, target_com, dt, target_velocity=target_velocity,
            target_acceleration=target_acceleration
        )
        return self._solve_formulation(state, dt, formulation, target)


class TubeContactWBC(RobustContactWBC):
    """Keep CoM tracking errors in a per-axis tube under bounded forces.

    com_radius is a scalar or three world-axis radii in metres. com_rate
    defines the velocity envelope. com_decay_rate controls how fast the
    filtered error z may move within the tube and defaults to com_rate.
    Both are in 1/s with rate*dt <= 2. Under constant relative acceleration,
    if both e and z = e + e_dot/com_rate are inside, the next e and z remain
    inside. For initial errors outside, the constraints drive them back.
    This is a one-step local model, re-evaluated at each measurement.

    With com_reference_alpha in (0, 1], blend only the position used by
    the soft CoM acceleration task with its extrapolated previous target.
    Alternatively supply com_reference_kernel, a nonnegative vector of
    two or more weights summing to one. Each change from the unfiltered
    one-step prediction is applied over that many accepted commands, in
    order. A gap, a jump beyond the radius, or an accumulated offset beyond
    the radius discards pending corrections. Leave alpha at 1 in this mode.
    The default tracks immediately. Hard tube bounds, load sharing and
    velocity/acceleration feedforward always use the supplied reference.
    """

    _extra_constraint_rows = 3

    def __init__(self, dynamics, initial, friction=.6, *, com_radius, com_rate=8., com_decay_rate=None,
                 force_basis=None, posture_radius=None, posture_rate=None,
                 posture_decay_rate=None, joint_velocity_error=None, joint_limit_margin=None,
                 torque_step_limit=None, torque_step_weight=0., torque_curvature_weight=0., initial_torque=None,
                 torque_step_pairs=(), joint_speed_damping=None,
                 com_bias_limit=None, com_bias_alpha=1., com_observer_gain=None,
                 com_tracking_rate=None, com_kalman_alpha=None, projection_start="active",
                 projection_solver="python", com_reference_alpha=1., com_reference_kernel=None):
        super().__init__(dynamics, initial, friction, force_basis=force_basis,
                         posture_radius=posture_radius, posture_rate=posture_rate,
                         joint_limit_margin=joint_limit_margin, joint_speed_damping=joint_speed_damping,
                         posture_decay_rate=posture_decay_rate, joint_velocity_error=joint_velocity_error,
                         torque_step_limit=torque_step_limit, torque_step_weight=torque_step_weight,
                         torque_curvature_weight=torque_curvature_weight, torque_step_pairs=torque_step_pairs,
                         initial_torque=initial_torque, com_bias_limit=com_bias_limit,
                         com_bias_alpha=com_bias_alpha, com_observer_gain=com_observer_gain,
                         com_tracking_rate=com_tracking_rate, com_kalman_alpha=com_kalman_alpha,
                         projection_start=projection_start, projection_solver=projection_solver)
        self._com_radius = _radius(com_radius, 3, "com_radius")
        self._tube_gains = _GainCache("com_rate")
        self._com_rate = _rate(com_rate, "com_rate")
        self._com_decay_rate = (None if com_decay_rate is None else
                                _rate(com_decay_rate, "com_decay_rate"))

        self._com_reference_alpha = _rate(com_reference_alpha, "com_reference_alpha")
        if self._com_reference_alpha > 1.:
            raise ValueError("com_reference_alpha must be in (0, 1]")
        self._com_reference_kernel = self._tail = None
        if com_reference_kernel is not None:
            if self._com_reference_alpha != 1.:
                raise ValueError("com_reference_kernel requires com_reference_alpha=1")
            if np.asarray(com_reference_kernel).dtype.kind not in "iuf":
                raise ValueError("com_reference_kernel must be a real vector")
            taps = _real_qp_array(com_reference_kernel, 1, "com_reference_kernel")
            if (len(taps) < 2 or np.any(taps < 0.) or np.any(taps > 1.)
                    or abs(taps.sum()-1.) > 1.e-12):
                raise ValueError("com_reference_kernel must have at least two nonnegative weights summing to one")
            self._com_reference_kernel = _immutable(taps)
            self._tail = np.cumsum(taps[:0:-1])[::-1, None]
        self._next_reference = None

    com_reference_kernel = property(lambda self: self._com_reference_kernel)
    com_reference_alpha = property(lambda self: self._com_reference_alpha)
    com_radius = property(lambda self: self._com_radius)
    com_rate = property(lambda self: self._com_rate)
    com_decay_rate = property(lambda self: self._com_decay_rate)

    def reset(self):
        super().reset()
        self._next_reference = None

    def _soft_reference(self, state, position):
        if self._next_reference is None:
            return position, None
        end, dt, predicted, pending = self._next_reference
        if abs(state.stamp-end) > min(4*ulp(end), 1.e-6*dt):
            return position, None
        delta = predicted-position
        if np.any(np.abs(delta) > self.com_radius):
            return position, None
        if self._tail is None:
            return position + (1.-self.com_reference_alpha)*delta, None
        # Each row contains the part of this jump still unapplied after
        # one more tick. Superpose prior jumps without feeding back an
        # already smoothed position into the next raw prediction.
        offsets = self._tail*delta
        if pending is not None:
            offsets[:-1] += pending
        if np.any(np.abs(offsets[0]) > self.com_radius):
            return position, None
        return position+offsets[0], offsets[1:]

    def _com_task_position(self, state, position):
        return self._soft_reference(state, position)[0]

    def solve(self, state, target_com, dt=.005, *, target_velocity=None, target_acceleration=None):
        if self.com_reference_alpha == 1. and self._tail is None:
            return super().solve(state, target_com, dt, target_velocity=target_velocity,
                                 target_acceleration=target_acceleration)
        raw, velocity, acceleration = self._validated_targets(
            state, dt, target_com, target_velocity, target_acceleration
        )
        # Form the task and its pending corrections together. Only a
        # successful solve may commit them to the next control interval.
        position, pending = self._soft_reference(state, raw)
        formulation, _ = self._assemble_contact_qp(state, dt, raw, velocity, acceleration, position)
        with np.errstate(over="raise", invalid="raise"):
            origin = position if self._tail is None else raw
            predicted = origin + dt*(velocity + .5*dt*acceleration)
        result = self._solve_formulation(state, dt, formulation)
        self._next_reference = (result.command.valid_until, float(dt), predicted, pending)
        return result

    def _contact_constraints(self, state, dt, terms, constraint, lower, upper, reference, velocity_bounds):
        position, velocity, acceleration = reference
        kp, kd = self._tube_gains(self.com_rate, dt, self.com_decay_rate)
        with np.errstate(over="raise", invalid="raise"):
            try:
                target = (acceleration - terms.com_drift + kp*(position-terms.com)
                          + kd*(velocity-terms.com_velocity))
                width = kp*self.com_radius
                low, high = target-width, target+width
            except FloatingPointError as exc:
                raise ValueError("unrepresentable com_radius or tracking target") from exc
        # The template already has three zero rows after the wrench cone.
        # Populate them before applying the support of the force box.
        constraint[-3:, :self.robot.nv] = terms.com_jacobian
        lower[-3:], upper[-3:] = low, high
        matrix, lo, hi = super()._contact_constraints(
            state, dt, terms, constraint, lower, upper, reference, velocity_bounds
        )
        if (lo[-3:] > hi[-3:]).any():
            raise RuntimeError("CoM tube is too narrow for the force bounds")
        return matrix, lo, hi
