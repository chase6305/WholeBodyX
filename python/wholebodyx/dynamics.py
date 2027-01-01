"""Experimental floating-base inverse-dynamics WBC with prescribed rigid contacts.

Requires the optional Pinocchio dependency. Contact switches and impacts are not
implemented; the forward plant enforces the same persistent bilateral contacts.
"""

from pathlib import Path

import numpy as np
import osqp
from scipy import sparse
from scipy.linalg.lapack import dgesv

from ._contact_qp import (
    ACTIVE_TOLERANCE,
    ScaledContactQP,
    constraint_violation,
    solve_contact_working_set,
)
from ._solver_execution import OSQP_EXECUTION_LOCK
from .contact import ContactSpec
from .qp import QPResult, QuadraticProgram
from .dynamics_types import (
    CoMReference,
    CoMState,
    ContactFormulation,
    DynamicsControlResult,
    DynamicsState,
    DynamicsTerms,
    TorqueCommand,
)
from .types import positive


_PHYSICAL_TOLERANCE = 1e-5
_OSQP_MAX_ITERATIONS = 30000
_OSQP_WORKING_SET_ITERATIONS = 600
_FORWARD_RANK_CUTOFF = 1e-10


def _forward_system(mass, contact_jacobian):
    """Map accelerations and local wrenches to generalized force and contact acceleration."""
    nv, nc = len(mass), len(contact_jacobian)
    system = np.empty((nv + nc, nv + nc), dtype=np.result_type(mass, contact_jacobian, float))
    system[:nv, :nv] = mass
    system[:nv, nv:] = -contact_jacobian.T
    system[nv:, :nv] = contact_jacobian
    system[nv:, nv:] = 0.0
    return system


def _forward_full_rank_solution(system, rhs):
    """Solve one or several force columns with a shared rank and error check."""
    if (
        system.dtype != np.dtype(float) or rhs.dtype != np.dtype(float)
        or not np.isfinite(system).all() or not np.isfinite(rhs).all()
    ):
        return None
    dimension = len(rhs)
    count = 1 if rhs.ndim == 1 else rhs.shape[1]
    # Solve the physical columns and the identity with one LU factorization.
    inputs = np.eye(dimension, dimension + count, k=count, order="F")
    inputs[:, :count] = rhs.reshape(dimension, count)
    _, _, answer, status = dgesv(system, inputs, overwrite_b=True)
    if status or not np.isfinite(answer).all():
        return None
    solution, inverse = answer[:, :count].reshape(rhs.shape), answer[:, count:]
    with np.errstate(over="ignore", invalid="ignore"):
        defect = system @ inverse
        defect.flat[::dimension + 1] -= 1.0
        defect_norm = np.linalg.norm(defect)
        if not defect_norm <= 0.25:
            return None
        # For ||I - A X|| < 1, ||X|| / (1 - ||I - A X||) bounds
        # ||A^-1||. Frobenius norms bound the corresponding spectral norms.
        inverse_bound = np.linalg.norm(inverse) / (1.0 - defect_norm)
        if not (
            100 * _FORWARD_RANK_CUTOFF * np.linalg.norm(system) * inverse_bound < 1.0
        ):
            return None
        residual = system @ solution - rhs
        if not (
            np.max(np.abs(residual)) <= _PHYSICAL_TOLERANCE
            and inverse_bound * np.linalg.norm(residual) <= 1e-8
        ):
            return None
    return solution.copy()


class FloatingBaseDynamics:
    def __init__(self, urdf, feet=("left_ankle_link", "right_ankle_link"), *, contact_specs=None):
        import pinocchio as pin

        self.pin = pin
        self.model = pin.buildModelFromUrdf(str(Path(urdf)), pin.JointModelFreeFlyer())
        if self.model.nq != self.model.nv + 1:
            raise ValueError("requires scalar actuated joints after the free-flyer")
        if contact_specs is None:
            contact_specs = tuple(ContactSpec(name) for name in feet)
        else:
            contact_specs = tuple(contact_specs)
            if not all(isinstance(spec, ContactSpec) for spec in contact_specs):
                raise TypeError("contact_specs must contain ContactSpec values")
        names = tuple(spec.frame for spec in contact_specs)
        if not names or len(set(names)) != len(names):
            raise ValueError("at least one distinct contact frame is required")
        self.contact_specs = contact_specs
        self.contacts = []
        for spec in self.contact_specs:
            name = spec.frame
            parent = self.model.getFrameId(name)
            if parent >= self.model.nframes:
                raise ValueError(f"unknown contact frame: {name}")
            frame = self.model.frames[parent]
            placement = frame.placement * pin.SE3(spec.rotation, spec.translation)
            self.contacts.append(
                self.model.addFrame(
                    pin.Frame(name + "_sole", frame.parentJoint, parent, placement, pin.OP_FRAME)
                )
            )
        self.data = self.model.createData()
        self.nv, self.na = self.model.nv, self.model.nv - 6
        self.selection = np.eye(self.nv)[:, 6:]
        self._mass_lower_rows, self._mass_lower_columns = np.tril_indices(self.nv, -1)

    def validate_state(self, state):
        q, v = np.asarray(state.q, dtype=float), np.asarray(state.v, dtype=float)
        if (
            q.shape != (self.model.nq,)
            or v.shape != (self.nv,)
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
            or not np.isfinite(state.stamp)
            or state.stamp < 0
        ):
            raise ValueError("invalid floating-base state")
        if abs(np.linalg.norm(q[3:7]) - 1.0) > 1e-8:
            raise ValueError("floating-base quaternion must be normalized")
        return q, v

    def _contact_jacobian(self):
        return np.vstack([
            self.pin.getFrameJacobian(self.model, self.data, f, self.pin.LOCAL)
            for f in self.contacts
        ])

    def contact_kinematics(self, state, *, poses=True):
        """Return the local contact Jacobian and optional pose snapshots.

        Measurement correction only needs q. Avoid evaluating mass, bias,
        acceleration drift and CoM terms for each intermediate estimate.
        """
        q, _ = self.validate_state(state)
        return self._contact_kinematics_at(q, poses=poses)

    def _contact_kinematics_at(self, q, *, poses=True):
        """Kinematics at a validated configuration, without a velocity sample."""
        pin, model, data = self.pin, self.model, self.data
        pin.computeJointJacobians(model, data, q)
        frames = None
        if poses:
            frames = [pin.updateFramePlacement(model, data, f).copy() for f in self.contacts]
        return self._contact_jacobian(), frames

    def com_state(self, state, acceleration):
        """Evaluate world CoM position, velocity and acceleration for MPC.

        Supply generalized acceleration in model tangent order at this
        sample. No mass matrix or contact Jacobians are needed.
        """
        q, v = self.validate_state(state)
        a = np.asarray(acceleration, dtype=float)
        if a.shape != (self.nv,) or not np.isfinite(a).all():
            raise ValueError("invalid generalized acceleration")
        com = self.pin.centerOfMass(self.model, self.data, q, v, a)
        return CoMState(com, self.data.vcom[0], self.data.acom[0], state.stamp)

    def _contact_motion(self, q, v):
        """Contact poses, local Jacobian and acceleration drift at a validated state."""
        pin, model, data = self.pin, self.model, self.data
        pin.computeJointJacobiansTimeVariation(model, data, q, v)
        pin.updateFramePlacements(model, data)
        poses = [data.oMf[f].copy() for f in self.contacts]
        contact_jacobian = self._contact_jacobian()
        contact_drift = np.concatenate(
            [
                pin.getFrameJacobianTimeVariation(model, data, f, pin.LOCAL) @ v
                for f in self.contacts
            ]
        )
        return poses, contact_jacobian, contact_drift

    def terms(self, state):
        pin, model, data = self.pin, self.model, self.data
        q, v = self.validate_state(state)
        mass = pin.crba(model, data, q).copy()
        # CRBA writes the upper triangle; reflect it in this owned snapshot.
        rows, columns = self._mass_lower_rows, self._mass_lower_columns
        mass[rows, columns] = mass[columns, rows]
        bias = pin.nonLinearEffects(model, data, q, v).copy()
        poses, contact_jacobian, contact_drift = self._contact_motion(q, v)
        com = pin.centerOfMass(model, data, q, v, np.zeros(model.nv)).copy()
        com_velocity, com_drift = data.vcom[0].copy(), data.acom[0].copy()
        # The CoM evaluation has already computed kinematics at q.
        com_jacobian = pin.jacobianCenterOfMass(model, data).copy()
        return DynamicsTerms(
            mass,
            bias,
            contact_jacobian,
            contact_drift,
            poses,
            com,
            com_velocity,
            com_drift,
            com_jacobian,
        )

    def forward(self, state, torque, contact_acceleration, terms, *, external_force=None):
        """Solve constrained forward dynamics from actuator torque, not QP ddq."""
        self.validate_state(state)
        torque = np.asarray(torque, dtype=float)
        if torque.shape != (self.na,) or not np.isfinite(torque).all():
            raise ValueError("invalid actuator torque")
        mass, bias, contact_jacobian = terms[:3]
        contact_acceleration = np.asarray(contact_acceleration, dtype=float)
        nc = len(contact_jacobian)
        # Block assignment must not broadcast malformed model terms.
        if np.shape(mass) != (self.nv, self.nv) or np.shape(contact_jacobian) != (nc, self.nv):
            raise ValueError("dynamics term dimensions do not match the model")
        if contact_acceleration.shape != (nc,) or not np.isfinite(contact_acceleration).all():
            raise ValueError("invalid contact acceleration")
        external_force = (
            np.zeros(self.nv) if external_force is None else np.asarray(external_force, dtype=float)
        )
        if external_force.shape != (self.nv,) or not np.isfinite(external_force).all():
            raise ValueError("invalid generalized external force")
        system = _forward_system(mass, contact_jacobian)
        rhs = np.concatenate(
            (self.selection @ torque + external_force - bias, contact_acceleration)
        )
        solution = _forward_full_rank_solution(system, rhs)
        if solution is not None:
            return solution[: self.nv], solution[self.nv :]
        # H1 has five joints per leg; the two six-axis constraints contain
        # a redundant row at symmetric poses. Acceleration is unique, while
        # internal contact wrench can be indeterminate. Use a rank-aware solve.
        solution = np.linalg.lstsq(system, rhs, rcond=_FORWARD_RANK_CUTOFF)[0]
        if not np.isfinite(solution).all():
            raise RuntimeError("nonfinite constrained forward dynamics")
        residual = system @ solution - rhs
        if not np.isfinite(residual).all() or np.max(np.abs(residual)) > _PHYSICAL_TOLERANCE:
            raise RuntimeError("inconsistent constrained forward dynamics")
        return solution[: self.nv], solution[self.nv :]

    def integrate(self, state, acceleration, dt):
        dt = float(dt)
        if not np.isfinite(dt) or not 0 < dt <= 0.02:
            raise ValueError("dt must be in (0, 0.02]")
        q, v = self.validate_state(state)
        start = float(state.stamp)
        stamp = start + dt
        if not np.isfinite(stamp) or stamp <= start:
            raise ValueError("integration interval cannot be represented")
        acceleration = np.asarray(acceleration, dtype=float)
        if acceleration.shape != (self.nv,) or not np.isfinite(acceleration).all():
            raise ValueError("invalid generalized acceleration")
        with np.errstate(over="ignore", invalid="ignore"):
            velocity = v + dt * acceleration
            displacement = dt * (v + 0.5 * dt * acceleration)
        if not np.isfinite(velocity).all() or not np.isfinite(displacement).all():
            raise ValueError("dynamics integration overflow")
        q = self.pin.integrate(self.model, q, displacement)
        if not np.isfinite(q).all():
            raise ValueError("dynamics integration produced a nonfinite configuration")
        return DynamicsState(q, velocity, stamp)


class ContactWBC:
    """QP for prescribed contacts in physical coordinates.

    The decision order is generalized acceleration, actuator torque, then local
    sole wrenches. Each contact contributes six [force; moment] coordinates.
    """

    # Subclasses can reserve trailing task rows in the single QP copy.
    _extra_constraint_rows = 0

    def __init__(self, dynamics, initial, friction=0.6):
        if not np.isfinite(friction) or friction <= 0:
            raise ValueError("friction must be positive")
        self.robot, self._friction = dynamics, float(friction)
        self.nominal = initial.q.copy()
        self.anchors = dynamics.terms(initial)[4]
        self._contact_reserve = 0.0
        nv, na, nc = dynamics.nv, dynamics.na, 6 * len(self.anchors)
        decision_count = nv + na + nc
        self._hessian_template = np.diag(
            np.r_[np.full(nv, 1e-3), np.full(na, 1e-5), np.full(nc, 1e-6)]
        )
        self._posture_indices = np.arange(6, nv)
        self._orientation_indices = np.arange(3, 6)
        self._bounds_start = nv + nc
        self._cone_start = self._bounds_start + nv + na
        cones = [spec.wrench_cone(self._friction) for spec in dynamics.contact_specs]
        self._physical_wrench_constraint = np.zeros((sum(map(len, cones)), nc))
        row = 0
        for foot, cone in enumerate(cones):
            self._physical_wrench_constraint[row : row + len(cone), 6 * foot : 6 * foot + 6] = cone
            row += len(cone)
        self._planning_wrench_constraint = self._physical_wrench_constraint.copy()
        self._cone_rows = slice(self._cone_start, self._cone_start + row)
        rows = self._cone_rows.stop + self._extra_constraint_rows
        self._constraint_template = np.zeros((rows, decision_count))
        self._constraint_template[self._bounds_start : self._cone_start, : nv + na] = np.eye(
            nv + na
        )
        self._lower_template, self._upper_template = np.zeros(rows), np.zeros(rows)
        self._acceleration_rows = slice(self._bounds_start, self._bounds_start + nv)
        self._lower_template[self._acceleration_rows] = -40.
        self._upper_template[self._acceleration_rows] = 40.
        self._lower_template[self._cone_rows] = -np.inf
        self._scale = np.r_[np.ones(nv), np.full(na, 50.0), np.full(nc, 300.0)]
        self._update_contact_cone()
        ContactWBC.reset(self)

    def reset(self):
        """Clear solver history and counters, retaining posture/contact anchors."""
        self.previous = None
        self._last_dual = None
        self._solver = None
        self.solver_setups = 0
        self.solver_recoveries = 0
        self._p_pattern = self._a_pattern = None
        self._p_columns = self._a_columns = None

    @property
    def friction(self):
        return self._friction

    @property
    def contact_reserve(self):
        return self._contact_reserve

    @contact_reserve.setter
    def contact_reserve(self, value):
        if not np.isfinite(value) or not 0 <= value <= 0.75:
            raise ValueError("contact reserve must be in [0, 0.75]")
        self._contact_reserve = float(value)
        self._planning_wrench_constraint = self._physical_wrench_constraint.copy()
        self._planning_wrench_constraint[:, 2::6] *= 1 - self._contact_reserve
        self._update_contact_cone()

    def _update_contact_cone(self):
        start = self.robot.nv + self.robot.na
        self._constraint_template[self._cone_rows, start:] = self._planning_wrench_constraint

    def contact_violation(self, wrench):
        """Check actual local sole wrenches using the controller's contact bounds."""
        force = np.asarray(wrench, dtype=float)
        if force.shape != (6 * len(self.anchors),) or not np.isfinite(force).all():
            raise ValueError("invalid contact wrench")
        return float(max(0.0, np.max(self._physical_wrench_constraint @ force)))

    def step(self, state, reference, dt=0.005):
        """Consume a typed, current CoM reference with full interval coverage."""
        dt = positive(dt, "control dt")
        if not isinstance(reference, CoMReference):
            raise ValueError("dynamics controller requires a CoMReference")
        if not reference.covers(state.stamp, dt):
            raise ValueError("CoM reference must cover the current control interval")
        return self.solve(
            state,
            reference.position,
            dt,
            target_velocity=reference.velocity,
            target_acceleration=reference.acceleration,
        )

    def formulate(
        self, state, target_com, dt=0.005, *, target_velocity=None, target_acceleration=None
    ):
        """Build the physical-units QP without advancing solver history."""
        formulation, _ = self._formulate(state, target_com, dt, target_velocity, target_acceleration)
        return formulation

    def _formulate(self, state, target_com, dt, target_velocity, target_acceleration):
        raw, velocity, acceleration = self._validated_targets(
            state, dt, target_com, target_velocity, target_acceleration
        )
        task = self._com_task_position(state, raw)
        return self._assemble_contact_qp(state, dt, raw, velocity, acceleration, task)

    @staticmethod
    def _validated_targets(state, dt, target_com, target_velocity, target_acceleration):
        if not np.isfinite(dt) or not 0 < dt <= 0.02:
            raise ValueError("dt must be in (0, 0.02]")
        end = float(state.stamp) + float(dt)
        if not np.isfinite(end) or end <= state.stamp:
            raise ValueError("dynamics control interval cannot be represented")
        target_com = np.asarray(target_com, dtype=float)
        if target_com.shape != (3,) or not np.isfinite(target_com).all():
            raise ValueError("target_com must be a finite 3-vector")
        references = []
        for value in (target_velocity, target_acceleration):
            value = np.zeros(3) if value is None else np.asarray(value, dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("CoM feedforward must be a finite 3-vector")
            references.append(value)
        return target_com, references[0], references[1]

    def _assemble_contact_qp(self, state, dt, target_com, target_velocity, target_acceleration, task_position):
        """Keep the raw target for constraints and the soft position for the objective."""
        robot = self.robot
        terms = robot.terms(state)
        (
            mass,
            bias,
            contact_jacobian,
            contact_drift,
            poses,
            com,
            com_velocity,
            com_drift,
            com_jacobian,
        ) = terms
        nv, na, nc = robot.nv, robot.na, len(contact_jacobian)
        decision_count = nv + na + nc
        error = np.concatenate(
            [
                robot.pin.log6(pose.inverse() * anchor).vector
                for pose, anchor in zip(poses, self.anchors)
            ]
        )
        contact_rhs = -contact_drift + 100 * error - 20 * (contact_jacobian @ state.v)
        hessian = self._hessian_template.copy()
        gradient = np.zeros(decision_count)

        kp, kd = self._com_task_gains(dt)
        desired_com_acceleration = (
            target_acceleration
            + kp * (task_position - com)
            + kd * (target_velocity - com_velocity)
            - com_drift
        )
        desired_com_acceleration = self._com_task_target(state, terms, desired_com_acceleration, kd)
        hessian[:nv, :nv] += 1000.0 * com_jacobian.T @ com_jacobian
        gradient[:nv] -= 1000.0 * com_jacobian.T @ desired_com_acceleration
        posture = robot.pin.difference(robot.model, state.q, self.nominal)
        # These task Jacobians select coordinates; their normal matrices are
        # diagonal. Preserve task order without multiplying dense identities.
        hessian[self._posture_indices, self._posture_indices] += 1.0
        gradient[6:nv] -= 20 * posture[6:] - 8 * state.v[6:]
        hessian[self._orientation_indices, self._orientation_indices] += 10.0
        gradient[3:6] -= 10.0 * (30 * posture[3:6] - 10 * state.v[3:6])
        # Soft load-sharing target for this two-foot support controller.
        if len(poses) == 2:
            spacing = poses[0].translation[1] - poses[1].translation[1]
            if abs(spacing) > 1e-6:
                fraction = np.clip((target_com[1] - poses[1].translation[1]) / spacing, 0.1, 0.9)
                weight = robot.pin.computeTotalMass(robot.model) * np.linalg.norm(
                    robot.model.gravity.linear
                )
                for foot, share in enumerate((fraction, 1 - fraction)):
                    index = nv + na + 6 * foot + 2
                    hessian[index, index] += 0.001
                    gradient[index] -= 0.001 * weight * share
        constraint = self._constraint_template.copy()
        constraint[:nv, :nv], constraint[:nv, nv : nv + na], constraint[:nv, nv + na :] = (
            mass,
            -robot.selection,
            -contact_jacobian.T,
        )
        constraint[nv : nv + nc, :nv] = contact_jacobian
        lower, upper = self._lower_template.copy(), self._upper_template.copy()
        lower[:nv] = upper[:nv] = -bias
        lower[nv : nv + nc] = upper[nv : nv + nc] = contact_rhs
        acceleration_lower, acceleration_upper = lower[self._acceleration_rows], upper[self._acceleration_rows]
        v_min, v_max = self._joint_velocity_bounds(state)
        velocity = np.minimum(robot.model.velocityLimit[6:], 2.0)
        acceleration_lower[6:] = np.maximum(acceleration_lower[6:], (-velocity - v_min) / dt)
        acceleration_upper[6:] = np.minimum(acceleration_upper[6:], (velocity - v_max) / dt)
        acceleration_lower[6:] = np.maximum(
            acceleration_lower[6:],
            2 * (robot.model.lowerPositionLimit[7:] - state.q[7:] - dt * v_min) / dt**2,
        )
        acceleration_upper[6:] = np.minimum(
            acceleration_upper[6:],
            2 * (robot.model.upperPositionLimit[7:] - state.q[7:] - dt * v_max) / dt**2,
        )
        # Reserve travel for braking with an assumed deceleration of 20.
        lower_speed = np.minimum(
            velocity,
            np.sqrt(2 * 20.0 * np.maximum(state.q[7:] - robot.model.lowerPositionLimit[7:], 0.0)),
        )
        upper_speed = np.minimum(
            velocity,
            np.sqrt(2 * 20.0 * np.maximum(robot.model.upperPositionLimit[7:] - state.q[7:], 0.0)),
        )
        acceleration_lower[6:] = np.maximum(
            acceleration_lower[6:], (-lower_speed - v_min) / dt
        )
        acceleration_upper[6:] = np.minimum(
            acceleration_upper[6:], (upper_speed - v_max) / dt
        )
        lower[self._bounds_start + nv : self._cone_start] = -robot.model.effortLimit[6:]
        upper[self._bounds_start + nv : self._cone_start] = robot.model.effortLimit[6:]
        constraint, lower, upper = self._contact_constraints(
            state, dt, terms, constraint, lower, upper,
            (target_com, target_velocity, target_acceleration), (v_min, v_max),
        )
        self._contact_objective(state, hessian, gradient)
        problem = QuadraticProgram(hessian, gradient, constraint, lower, upper)
        if np.any(problem.lower > problem.upper):
            raise RuntimeError("dynamics WBC has inconsistent state/limit bounds")
        return ContactFormulation(problem, terms, contact_rhs), desired_com_acceleration

    def _joint_velocity_bounds(self, state):
        v = state.v[6:]
        return v, v

    def _com_task_gains(self, dt):
        return 60., 16.

    def _com_task_position(self, state, position):
        """Return the soft task position without moving any physical constraints."""
        return position

    def _com_task_target(self, state, terms, target, kd):
        """Adjust the nominal task only, preserving the physical reference for hard bounds."""
        return target

    def _contact_objective(self, state, hessian, gradient):
        """Let specialized controllers add costs before freezing the QP."""

    def _contact_constraints(self, state, dt, terms, constraint, lower, upper, reference, velocity_bounds):
        """Let specialized controllers add tasks or tighten physical bounds."""
        return constraint, lower, upper

    def _prepare_osqp(self, problem, scaled, tolerance):
        if self._solver is not None:
            self._solver.update(
                Px=scaled.hessian[self._p_pattern.indices, self._p_columns],
                Ax=scaled.constraint[self._a_pattern.indices, self._a_columns],
                q=scaled.gradient,
                l=scaled.lower,
                u=scaled.upper,
            )
            return

        # Explicit zeros preserve the symbolic pattern as the robot moves.
        nv, na = self.robot.nv, self.robot.na
        decision_count = scaled.gradient.size
        hessian_mask = np.eye(decision_count, dtype=bool)
        hessian_mask[:nv, :nv] = np.triu(np.ones((nv, nv), dtype=bool))
        constraint_mask = problem.constraint != 0
        constraint_mask[:nv, :nv] = True
        constraint_mask[:nv, nv + na :] = True
        constraint_mask[nv : self._bounds_start, :nv] = True
        self._p_pattern = sparse.csc_matrix(hessian_mask, dtype=float)
        self._a_pattern = sparse.csc_matrix(constraint_mask, dtype=float)
        self._p_columns = np.repeat(np.arange(decision_count), np.diff(self._p_pattern.indptr))
        self._a_columns = np.repeat(np.arange(decision_count), np.diff(self._a_pattern.indptr))
        self._p_pattern.data[:] = scaled.hessian[self._p_pattern.indices, self._p_columns]
        self._a_pattern.data[:] = scaled.constraint[self._a_pattern.indices, self._a_columns]
        self._solver = osqp.OSQP()
        self._solver.setup(
            P=self._p_pattern,
            q=scaled.gradient,
            A=self._a_pattern,
            l=scaled.lower,
            u=scaled.upper,
            eps_abs=tolerance,
            eps_rel=tolerance,
            max_iter=_OSQP_MAX_ITERATIONS,
            polishing=True,
            verbose=False,
            adaptive_rho_interval=200,
            alpha=1.4,
        )
        self.solver_setups += 1

    def _try_working_set(self, problem, scaled, dual_seed, iterations=0):
        candidate = solve_contact_working_set(scaled, dual_seed)
        if candidate is None:
            return None
        x, dual = candidate
        physical = x * self._scale
        violation = constraint_violation(problem.constraint, problem.lower, problem.upper, physical)
        if not violation <= ACTIVE_TOLERANCE:
            return None
        return QPResult("solved", physical, iterations, violation, "working set"), dual

    def _solve_osqp(self, problem, scaled):
        for attempt in range(2):
            self._prepare_osqp(problem, scaled, 1e-8 if attempt == 0 else 1e-9)
            # Retain the accepted primal/dual pair while re-seeding adaptive rho.
            self._solver.update_settings(rho=0.1)
            if self.previous is not None:
                self._solver.warm_start(x=self.previous / self._scale, y=self._last_dual)

            prefix_iterations = 0
            if self._last_dual is None:
                with OSQP_EXECUTION_LOCK:
                    result = self._solver.solve(raise_error=False)
            else:
                # When the previous working set is stale, get a new guess from
                # a bounded ADMM run at the same solver tolerance. If polishing
                # the guess fails, finish ADMM within the original budget.
                self._solver.update_settings(max_iter=_OSQP_WORKING_SET_ITERATIONS)
                try:
                    with OSQP_EXECUTION_LOCK:
                        result = self._solver.solve(raise_error=False)
                    status = result.info.status_val
                    if status in (2, 7):
                        polished = self._try_working_set(
                            problem, scaled, getattr(result, "y", None), result.info.iter
                        )
                        if polished is not None:
                            return polished
                    if status in (2, 4, 6, 7):
                        prefix_iterations = result.info.iter
                        self._solver.update_settings(max_iter=_OSQP_MAX_ITERATIONS - prefix_iterations)
                        with OSQP_EXECUTION_LOCK:
                            result = self._solver.solve(raise_error=False)
                finally:
                    self._solver.update_settings(max_iter=_OSQP_MAX_ITERATIONS)

            status = result.info.status_val
            violation = None
            if status == 1:
                if (
                    result.x is None
                    or np.shape(result.x) != scaled.gradient.shape
                    or not np.isfinite(result.x).all()
                ):
                    self._solver = self.previous = self._last_dual = None
                    raise RuntimeError("dynamics WBC returned an invalid solution")
                physical = result.x * self._scale
                violation = constraint_violation(
                    problem.constraint, problem.lower, problem.upper, physical
                )
                if violation <= _PHYSICAL_TOLERANCE:
                    dual = getattr(result, "y", None)
                    if dual is None or dual.shape != scaled.lower.shape or not np.isfinite(dual).all():
                        dual = None
                    else:
                        dual = dual.copy()
                    return QPResult(
                        "solved", physical, prefix_iterations + result.info.iter, violation,
                        result.info.status,
                    ), dual

            # Inexact solves and physical violations get one fresh, stricter
            # workspace. Hard failures leave no warm start to reuse.
            self._solver = self.previous = self._last_dual = None
            if attempt == 0 and (violation is not None or status in (2, 7)):
                self.solver_recoveries += 1
                continue
            if violation is not None:
                raise RuntimeError(f"dynamics WBC constraint violation: {violation}")
            raise RuntimeError(f"dynamics WBC failed: {result.info.status}")

    def _scaled_problem(self, problem):
        # Scale accelerations, torques and wrenches into comparable QP units.
        scale = self._scale
        matrix = problem.constraint * scale
        row_scale = 1 / np.maximum(np.max(np.abs(matrix), axis=1), 1.0)
        return ScaledContactQP(
            problem.hessian * scale[:, None] * scale,
            problem.gradient * scale,
            matrix * row_scale[:, None],
            problem.lower * row_scale,
            problem.upper * row_scale,
        )

    def solve(self, state, target_com, dt=0.005, *, target_velocity=None, target_acceleration=None):
        problem, terms, contact_rhs = self.formulate(
            state,
            target_com,
            dt,
            target_velocity=target_velocity,
            target_acceleration=target_acceleration,
        )
        scaled = self._scaled_problem(problem)
        candidate = self._try_working_set(problem, scaled, self._last_dual)
        if candidate is None:
            candidate = self._solve_osqp(problem, scaled)
        result, dual = candidate
        return self._control_result(state, dt, terms, contact_rhs, result, dual)

    def _control_result(self, state, dt, terms, contact_rhs, result, dual):
        robot = self.robot
        mass, bias, contact_jacobian = terms[:3]
        nv, na = robot.nv, robot.na
        physical = result.x
        acceleration, torque, wrench = np.split(physical, [nv, nv + na])
        outcome = DynamicsControlResult(
            solver=result,
            command=TorqueCommand(torque, state.stamp, float(state.stamp) + float(dt)),
            acceleration=acceleration,
            wrench=wrench,
            contact_rhs=contact_rhs,
            terms=terms,
            dynamics_residual=float(
                np.max(
                    np.abs(
                        mass @ acceleration
                        + bias
                        - robot.selection @ torque
                        - contact_jacobian.T @ wrench
                    )
                )
            ),
            contact_residual=float(np.max(np.abs(contact_jacobian @ acceleration - contact_rhs))),
        )
        self.previous = physical.copy()
        self._last_dual = dual
        return outcome
