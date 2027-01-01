"""Compare H1 fixed-contact controllers with an independent torque-driven plant."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from wholebodyx import (CoMReference, CoMReferenceManager, CoMState, DynamicsState, FixedContactSimulator,
                        FixedContactTracker, PriorityContactWBC, RobustContactWBC,
                        TorqueControlLoop, TubeContactWBC,
                        estimate_fixed_contact_position, estimate_fixed_contact_velocity)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/python"))
from h1_dynamics_wbc import DynamicsDemo


URDF = ROOT / "tests/data/h1/robot.urdf"
CONTROLLERS = ("weighted", "robust", "priority", "tube")


def _force_map(state):
    # The free-flyer uses body-frame linear coordinates. Express the world
    # axes at the measured pose, without observing the realized disturbance.
    matrix = np.zeros((state.v.size, 3))
    matrix[:3] = Rotation.from_quat(state.q[3:7]).as_matrix().T
    return matrix


def _frame(demo, plant, terms, torque=None, motion=0., joints=None, change=None, curvature=None):
    """Copy world-frame landmarks from the last evaluation at the plant state."""
    robot = demo.robot
    state = plant.read()
    target = demo.target(state.stamp)

    def joint(name):
        index = robot.model.getJointId(name + "_joint")
        if index >= robot.model.njoints:
            raise ValueError(f"missing H1 joint for replay: {name}")
        return robot.data.oMi[index]

    # The inertial URDF has no meshes. Use joint centres, short rigid
    # extensions for the sensor and forearms, and contact-frame endpoints.
    points = [state.q[:3], joint("torso").act(np.array([.045, 0., .67]))]
    for side, sole in zip(("left", "right"), terms.contact_poses):
        hip, knee, ankle, shoulder, elbow = (
            joint(f"{side}_{name}")
            for name in ("hip_pitch", "knee", "ankle", "shoulder_roll", "elbow")
        )
        points.extend([hip.translation, knee.translation, ankle.translation,
                       shoulder.translation, elbow.translation, elbow.act(np.array([.30, 0., 0.])),
                       sole.act(np.array([-.1, 0., 0.])), sole.act(np.array([.1, 0., 0.]))])
    return dict(step=plant.steps, pose=np.rint(np.array(points)*1.e4).astype(int).tolist(),
                com=np.rint(terms.com*1.e4).astype(int).tolist(),
                shift=round(float(terms.com[1]-demo.initial_com[1])*1000., 4),
                goal=round(float(target[1]-demo.initial_com[1])*1000., 4),
                error=round(float(np.linalg.norm(terms.com-target))*1000., 5),
                motion=round(float(motion), 6),
                joints=joints,
                torque=None if torque is None else round(float(torque), 4),
                change=None if change is None else round(float(change), 5),
                curvature=None if curvature is None else round(float(curvature), 5),
                normal=None if torque is None else plant.wrench[2::6].round(2).tolist())


def write_replay(path, runs):
    template = Path(__file__).with_name("contact_replay.html.in").read_text(encoding="utf8")
    data = dict(dt=DynamicsDemo.dt, duration=DynamicsDemo.duration, runs=runs)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__WBX_DATA__", payload), encoding="utf8")


class _JointMeasurements:
    """Alter only the controller observation, leaving the plant and recorded state intact."""

    def __init__(self, plant, noise, steps, na, position_noise=None, *, damping=None,
                 position_damping=None, anchors=None, encoder_filter=None,
                 propagate_after=None, stabilization_rate=None, resume_delay=0):
        def checked(value, name):
            if value is None:
                return None
            samples = np.asarray(value)
            if (samples.shape != (steps, na) or samples.dtype.kind not in "iuf"
                    or not np.isfinite(samples).all()):
                raise ValueError(f"{name} must be a finite (steps, na) array")
            return samples

        self.tracker = None
        self.propagate_after = propagate_after
        self.propagated = 0
        self.resume_delay = resume_delay
        self.remaining = 0
        self.waiting = False
        self.waited = 0
        if propagate_after is not None:
            if type(propagate_after) is not int or propagate_after < 0 or not hasattr(encoder_filter, "age_steps"):
                raise ValueError("propagate_after requires a packet stream and a nonnegative tick count")
            self.tracker = FixedContactTracker(
                plant.dynamics, anchors, position_damping=position_damping,
                velocity_damping=damping, stabilization_rate=stabilization_rate,
            )
        self.encoder_filter = encoder_filter
        self.squared_position = self.squared_velocity = 0.
        self.values = 0
        self.damping = damping
        self.anchors = anchors
        self.position_damping = position_damping
        self.angle_error = self.rate_error = None
        self.peak_position_error = 0.
        self.peak_error = 0.
        self.plant = plant
        self.velocity = checked(noise, "joint_velocity_noise")
        self.position = checked(position_noise, "joint_position_noise")
        self.write, self.stop = plant.write, plant.stop

    def read(self):
        state = self.plant.read()
        q, v = state.q.copy(), state.v.copy()
        if self.velocity is not None:
            v[6:] += self.velocity[self.plant.steps]
        if self.position is not None:
            q[7:] += self.position[self.plant.steps]
        measured = DynamicsState(q, v, state.stamp)
        if self.encoder_filter is None and self.damping is None and self.position_damping is None:
            return measured
        if self.encoder_filter is not None:
            measured = self.encoder_filter.update(measured)
        if self.tracker is not None:
            propagate = self.encoder_filter.age_steps > self.propagate_after
            # Give late packets time to revise the encoder estimate before
            # using angles again. Rates and packet fusion never stop.
            if propagate:
                self.remaining = self.resume_delay
            self.waiting = not propagate and self.remaining > 0
            if self.waiting:
                self.remaining -= 1
                self.waited += 1
                propagate = True
            measured = self.tracker.update(measured, propagate=propagate)
            self.propagated += int(propagate)
        else:
            if self.position_damping is not None:
                measured = estimate_fixed_contact_position(
                    self.plant.dynamics, measured, self.anchors, damping=self.position_damping
                )
            if self.damping is not None:
                measured = estimate_fixed_contact_velocity(self.plant.dynamics, measured, damping=self.damping)
        # The simulator state is used for reporting only, after all corrections.
        dq, dv = measured.q[7:]-state.q[7:], measured.v[6:]-state.v[6:]
        self.angle_error, self.rate_error = dq, dv
        self.peak_position_error = max(self.peak_position_error, float(np.max(abs(dq))))
        self.peak_error = max(self.peak_error, float(np.max(abs(dv))))
        self.squared_position += dq @ dq
        self.squared_velocity += dv @ dv
        self.values += dq.size
        return measured


def _joint_values(names, default, overrides):
    """Expand named overrides in actuator order, rejecting ambiguous inputs."""
    values = np.full(len(names), float(default))
    seen = set()
    for name, value in overrides:
        if name not in names or name in seen:
            raise ValueError(f"unknown or repeated actuated joint: {name}")
        if isinstance(value, str):  # joint overrides from argparse
            value = float(value)
        if np.ndim(value) or np.asarray(value).dtype.kind not in "iuf" or not np.isfinite(value):
            raise ValueError(f"expected a finite scalar for {name}")
        values[names.index(name)] = value
        seen.add(name)
    return values


def trial(backend, *, urdf=URDF, reference="analytic", amplitude=.035, forward_amplitude=0., steps=1600,
          push=(0., 3., 0.), push_start=2., push_duration=.2, budget=(0., 5., 0.),
          posture_radius=None, posture_rate=None, joint_rates=(), joint_velocity_error=None,
          joint_speed_damping=None, torque_step_limit=None, torque_step_weight=0., torque_curvature_weight=0.,
          com_radius=.004, com_rate=8., com_bias_limit=None, com_bias_alpha=1.,
          com_observer_gain=None, com_kalman_alpha=None, com_tracking_rate=None, jerk_preview=False,
          contact_reserve=None, periodic_feedback=1., position_feedback_ramp=None,
          position_feedback_curve="linear",
          periodic_velocity_feedback=None, replan_period=.1, frames=None,
          joint_velocity_noise=None, joint_position_noise=None, projection_start="active",
          projection_solver="python", posture_decay_rate=None, com_decay_rate=None,
          contact_velocity_damping=None, contact_position_damping=None, encoder_filter=None,
          com_reference_alpha=1., early_replan_error=None, min_replan_period=None,
          early_replan_mode="absolute", com_reference_kernel=None, reserve_schedule=None,
          propagate_after=None, stabilization_rate=None, joint_radii=(), tracking_schedule=None,
          resume_delay=0, joint_step_weights=(), joint_step_pairs=(), trace_pair=None, joint_limit_margins=()):
    if tracking_schedule is not None and (backend == "weighted" or not callable(tracking_schedule)):
        raise ValueError("tracking_schedule requires a callable and a bounded controller")
    if type(resume_delay) is not int or resume_delay < 0 or (resume_delay and propagate_after is None):
        raise ValueError("resume_delay requires propagation and a nonnegative tick count")
    if stabilization_rate is not None and propagate_after is None:
        raise ValueError("stabilization_rate requires propagate_after")
    if propagate_after is not None and encoder_filter is None:
        raise ValueError("propagate_after requires encoder_filter")
    if backend not in CONTROLLERS or reference not in ("analytic", "mpc"):
        raise ValueError("invalid controller or reference")
    if backend != "tube" and com_reference_kernel is not None:
        raise ValueError("com_reference_kernel requires the tube controller")
    if backend != "tube" and com_reference_alpha != 1.:
        raise ValueError("com_reference_alpha requires the tube controller")
    if jerk_preview and reference != "mpc":
        raise ValueError("jerk_preview requires the mpc reference")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be positive")
    if torque_step_limit is not None and (not np.isfinite(torque_step_limit) or torque_step_limit < 0.):
        raise ValueError("torque step limit must be finite and nonnegative")
    if not np.isfinite(torque_curvature_weight) or torque_curvature_weight < 0.:
        raise ValueError("torque_curvature_weight must be finite and nonnegative")
    if not np.isfinite(torque_step_weight) or torque_step_weight < 0.:
        raise ValueError("torque step weight must be finite and nonnegative")
    if com_bias_limit is not None:
        if np.ndim(com_bias_limit) or np.asarray(com_bias_limit).dtype.kind not in "iuf":
            raise ValueError("com_bias_limit must be a scalar")
        com_bias_limit = float(com_bias_limit)
        if not np.isfinite(com_bias_limit) or com_bias_limit < 0.:
            raise ValueError("com_bias_limit must be finite and nonnegative")
    if posture_radius is not None and (not np.isfinite(posture_radius) or posture_radius < 0.):
        raise ValueError("posture radius must be finite and nonnegative")
    com_radii = np.asarray(com_radius)
    if com_radii.shape not in ((), (3,)) or com_radii.dtype.kind not in "iuf":
        raise ValueError("CoM radius must be a real scalar or three-vector")
    if not np.isfinite(com_radii).all() or (com_radii < 0.).any():
        raise ValueError("CoM radius must be finite and nonnegative")
    push, budget = np.asarray(push, dtype=float), np.asarray(budget, dtype=float)
    if push.shape != (3,) or budget.shape != (3,) or not np.isfinite([push, budget]).all():
        raise ValueError("push and budget must be finite three-vectors")
    if (budget < 0.).any():
        raise ValueError("force budget must be nonnegative")

    if not np.isfinite(push_start) or not 0. <= push_start <= DynamicsDemo.duration:
        raise ValueError("push_start must be within the motion period")
    start = round(push_start/DynamicsDemo.dt)
    if abs(start*DynamicsDemo.dt-push_start) > 1.e-10:
        raise ValueError("push_start must be on the control grid")

    if not np.isfinite(push_duration) or not 0. < push_duration <= DynamicsDemo.duration:
        raise ValueError("push_duration must be positive and fit within the motion period")
    ticks = round(push_duration/DynamicsDemo.dt)
    if ticks < 1 or abs(ticks*DynamicsDemo.dt-push_duration) > 1.e-10:
        raise ValueError("push_duration must be a positive number of control ticks")
    stop = start + ticks
    period = round(DynamicsDemo.duration/DynamicsDemo.dt)
    if stop > period:
        raise ValueError("push_start and push_duration must fit within the motion period")

    demo = DynamicsDemo(urdf, amplitude=amplitude, forward_amplitude=forward_amplitude,
                        controller="mpc" if reference == "mpc" else "wbc")
    robot, dt = demo.robot, demo.dt
    if demo.planner is not None:
        demo.reference_manager = CoMReferenceManager(
            demo.planner, periodic_feedback=periodic_feedback, replan_period=replan_period,
            position_feedback_ramp=position_feedback_ramp, position_feedback_curve=position_feedback_curve,
            periodic_velocity_feedback=periodic_velocity_feedback, early_replan_error=early_replan_error,
            min_replan_period=min_replan_period, early_replan_mode=early_replan_mode,
        )
    elif early_replan_error is not None or min_replan_period is not None or early_replan_mode != "absolute":
        raise ValueError("early replanning requires the mpc reference")
    elif (periodic_feedback != 1. or periodic_velocity_feedback is not None or replan_period != .1
          or position_feedback_ramp is not None or position_feedback_curve != "linear"):
        raise ValueError("changing periodic feedback or replan_period requires the mpc reference")

    joint_names = [None]*robot.na
    for name, joint in zip(robot.model.names, robot.model.joints):
        if joint.idx_v >= 6:
            joint_names[joint.idx_v-6] = name
    pair_indices = None
    if trace_pair is not None:
        if len(trace_pair) != 2 or trace_pair[0] == trace_pair[1] or any(k not in joint_names for k in trace_pair):
            raise ValueError("trace_pair requires two distinct actuated joint names")
        pair_indices = tuple(joint_names.index(k) for k in trace_pair)
    limit_margin = None
    if joint_limit_margins:
        if backend == "weighted":
            raise ValueError("joint_limit_margins requires a bounded controller")
        limit_margin = _joint_values(joint_names, 0., joint_limit_margins)
    planning_radius = posture_radius
    if joint_radii:
        if posture_radius is None or backend == "weighted":
            raise ValueError("joint_radii requires a posture radius and a bounded controller")
        planning_radius = _joint_values(joint_names, posture_radius, joint_radii)
        if (planning_radius < 0.).any() or (planning_radius > posture_radius).any():
            raise ValueError("joint radius must be inside the outer posture radius")
    step_weights = torque_step_weight
    if joint_step_weights:
        if backend == "weighted":
            raise ValueError("joint_step_weights requires a bounded controller")
        joint_step_weights = tuple(joint_step_weights)
        step_weights = _joint_values(joint_names, torque_step_weight, joint_step_weights)
        if (step_weights < 0.).any():
            raise ValueError("joint_step_weights must be nonnegative")
    step_pairs = []
    if joint_step_pairs:
        if backend == "weighted":
            raise ValueError("joint_step_pairs requires a bounded controller")
        for first, second, rho in joint_step_pairs:
            if first not in joint_names or second not in joint_names:
                raise ValueError("joint_step_pairs requires two actuated joint names")
            if isinstance(rho, str):
                rho = float(rho)
            step_pairs.append((joint_names.index(first), joint_names.index(second), rho))
    if joint_rates:
        if posture_rate is None or np.ndim(posture_rate):
            raise ValueError("joint_rates requires a scalar posture_rate")
        if (np.asarray(posture_rate).dtype.kind not in "iuf" or
                not np.isfinite(posture_rate) or posture_rate <= 0.):
            raise ValueError("posture_rate must be positive and finite")
        posture_rate = _joint_values(joint_names, posture_rate, joint_rates)

    def external_force(state):
        if start <= round(state.stamp/dt) % period < stop:
            return _force_map(state) @ push
        return np.zeros(robot.nv)

    def basis(state):
        return _force_map(state)*budget

    plant = FixedContactSimulator(robot, demo.state, dt, external_force=external_force)
    if backend == "weighted":
        controller = demo.controller
        # Match the original demonstration when a push is configured.
        controller.contact_reserve = .5 if push.any() else 0.
    else:
        kind = {"robust": RobustContactWBC, "priority": PriorityContactWBC,
                "tube": TubeContactWBC}[backend]
        extras = (dict(com_radius=com_radius, com_rate=com_rate, com_decay_rate=com_decay_rate,
                       com_reference_alpha=com_reference_alpha, com_reference_kernel=com_reference_kernel)
                  if backend == "tube" else {})
        controller = kind(robot, demo.state, force_basis=basis, posture_radius=planning_radius,
                          joint_limit_margin=limit_margin,
                          posture_rate=posture_rate, posture_decay_rate=posture_decay_rate,
                          joint_velocity_error=joint_velocity_error, joint_speed_damping=joint_speed_damping,
                          torque_step_limit=torque_step_limit,
                          torque_curvature_weight=torque_curvature_weight,
                          torque_step_weight=step_weights, torque_step_pairs=step_pairs,
                          com_bias_limit=com_bias_limit,
                          com_bias_alpha=com_bias_alpha, com_observer_gain=com_observer_gain,
                          com_tracking_rate=com_tracking_rate, com_kalman_alpha=com_kalman_alpha,
                          projection_start=projection_start, projection_solver=projection_solver, **extras)
    if contact_reserve is not None:
        controller.contact_reserve = contact_reserve
    driver = plant
    if any(x is not None for x in (joint_velocity_noise, joint_position_noise,
                                   contact_velocity_damping, contact_position_damping, encoder_filter)):
        driver = _JointMeasurements(plant, joint_velocity_noise, steps, robot.na, joint_position_noise,
                                    damping=contact_velocity_damping, anchors=controller.anchors,
                                    position_damping=contact_position_damping, encoder_filter=encoder_filter,
                                    propagate_after=propagate_after, stabilization_rate=stabilization_rate,
                                    resume_delay=resume_delay)
    loop = TorqueControlLoop(driver, robot, controller, dt)
    loop.reset()
    requested = None
    position_jump = velocity_jump = 0.
    plan_update, jump = None, 0.

    def preview_with_jerk(stamps):
        # Use only the prescribed reference, including its value at the start
        # of the first interval. No simulated or measured acceleration enters.
        return demo._preview_com_with_jerk(stamps, initial_acceleration=requested.acceleration)

    def desired(state):
        nonlocal requested, position_jump, velocity_jump, plan_update, jump
        if tracking_schedule is not None:
            controller.com_tracking_rate = tracking_schedule()
        if reserve_schedule is not None:
            # The current packets have already been delivered by driver.read().
            reserve = reserve_schedule()
            if reserve != controller.contact_reserve:
                controller.contact_reserve = reserve
        v, a = demo.target_derivatives(state.stamp)
        requested = CoMReference(demo.target(state.stamp), state.stamp, state.stamp+dt, v, a)
        if demo.reference_manager is None:
            return requested
        # The demo initializes CoM acceleration to zero, then uses the
        # previous plant acceleration as a proxy for continuity fallback.
        if plant.acceleration is None:
            terms = robot.terms(state)
            measured = CoMState(terms.com, terms.com_velocity, np.zeros(3), state.stamp)
        else:
            measured = robot.com_state(state, plant.acceleration)
        previous = demo.reference_manager.plan
        preview = preview_with_jerk if jerk_preview else demo._preview_com
        update = demo.reference_manager.update(measured, requested, dt, preview=preview)
        if not update.success:
            raise RuntimeError(update.detail)
        requested = update.reference
        plan_update, jump = update, 0.
        if update.replanned and previous is not None and state.stamp < previous.valid_until:
            pos, vel, _ = previous.sample(state.stamp)
            jump = float(np.max(abs(requested.position[:2]-pos)))
            position_jump = max(position_jump, jump)
            velocity_jump = max(velocity_jump, float(np.max(abs(requested.velocity[:2]-vel))))
        return requested

    rates = None
    if backend != "weighted" and controller.posture_rate is not None:
        rates = np.asarray(controller.posture_rate).tolist()
    results = dict(backend=backend, reference=reference, amplitude_m=amplitude,
                   push_N=push.tolist(), push_start_s=push_start, push_duration_s=push_duration,
                   budget_N=budget.tolist() if backend != "weighted" else None,
                   posture_radius_rad=posture_radius if backend != "weighted" else None,
                   posture_rate_per_s=rates,
                   contact_reserve=controller.contact_reserve,
                   com_bias_limit_m_s2=com_bias_limit if backend != "weighted" else None,
                   com_bias_alpha=controller.com_bias_alpha if backend != "weighted" else None,
                   torque_step_limit_Nm=torque_step_limit if backend != "weighted" else None,
                   torque_step_weight=torque_step_weight if backend != "weighted" else None,
                   requested_steps=steps, status="completed")
    if forward_amplitude:
        results["forward_amplitude_m"] = float(forward_amplitude)
    if limit_margin is not None:
        results["joint_limit_margins_rad"] = {k: float(v) for k, v in joint_limit_margins}
    if backend != "weighted" and torque_curvature_weight:
        results["torque_curvature_weight"] = torque_curvature_weight
    if backend != "weighted" and posture_decay_rate is not None:
        results["posture_decay_rate_per_s"] = controller.posture_decay_rate
    if backend == "tube":
        results["com_reference_alpha"] = controller.com_reference_alpha
        if controller.com_reference_kernel is not None:
            results["com_reference_kernel"] = controller.com_reference_kernel.tolist()
    if backend == "tube" and com_decay_rate is not None:
        results["com_decay_rate_per_s"] = controller.com_decay_rate
    if backend != "weighted" and projection_solver != "python":
        results["projection_solver"] = controller.projection_solver
    if backend != "weighted" and projection_start != "active":
        results["projection_start"] = controller.projection_start
    if jerk_preview:
        results["jerk_preview"] = True
    if backend != "weighted" and joint_speed_damping is not None:
        results["joint_speed_damping"] = list(controller.joint_speed_damping)
    if backend != "weighted" and com_tracking_rate is not None:
        results["com_tracking_rate_per_s"] = np.asarray(controller.com_tracking_rate).tolist()
    if backend != "weighted" and com_kalman_alpha is not None:
        results["com_kalman_alpha"] = np.asarray(controller.com_kalman_alpha).tolist()
    if backend != "weighted" and com_observer_gain is not None:
        results["com_observer_gain"] = controller.com_observer_gain
    if backend != "weighted" and joint_velocity_error is not None:
        results["joint_velocity_error_rad_s"] = np.asarray(joint_velocity_error).tolist()
    if isinstance(results["posture_rate_per_s"], list) or isinstance(
            results.get("joint_velocity_error_rad_s"), list):
        results.update(joint_names=joint_names)
    if backend == "tube":
        results["com_rate_per_s"] = com_rate
        if com_radii.ndim:
            results["com_axis_radii_m"] = controller.com_radius.tolist()
        else:
            results["com_radius_m"] = float(com_radii)
    peak_error = squared = torque = contact = violation = motion = shift = 0.
    axis_squared = np.zeros(3)
    cycle_squared = 0.
    cycle_rms = []
    last_torque = last_step = None
    max_curvature = curvature_squared = 0.
    max_change = change_squared = 0.
    joint_change_squared = np.zeros(robot.na)
    peak_reference = np.zeros(3)
    peak_filtered = np.zeros(3)
    peak_filtered_joint = 0.
    projected = 0
    stride = (steps+3199)//3200
    peak_steps, peak_frames = {}, {}
    joint_low = robot.model.lowerPositionLimit[7:]
    joint_high = robot.model.upperPositionLimit[7:]
    min_clearance = np.inf
    peak_speed, speed_squared = -1., 0.
    trace_packets = frames is not None and hasattr(encoder_filter, "age_steps")
    max_age = max_reserve = -1.
    packet_data = {}
    packet_peaks = {}
    filtered_posture = None
    try:
        if frames is not None:
            frames.append(_frame(demo, plant, robot.terms(plant.read())))
        for _ in range(steps):
            result = loop.step(desired)
            state = plant.read()
            terms = robot.terms(state)
            com = terms.com
            # World-axis error against the original motion, independent
            # of the local MPC reference used in the tube checks.
            displacement = com-demo.target(state.stamp)
            axis_squared += displacement*displacement
            error = float(np.linalg.norm(displacement))
            local = requested.position + dt*(requested.velocity + .5*dt*requested.acceleration)
            peak_reference = np.maximum(peak_reference, np.abs(com-local))
            if backend == "tube":
                # Observe the independent plant relative to the same local
                # reference as the QP, before any subsequent MPC replan.
                dv = terms.com_velocity-(requested.velocity+dt*requested.acceleration)
                filtered_com = np.abs(com-local+dv/controller.com_rate)
                peak_filtered = np.maximum(peak_filtered, filtered_com)
                if rates is not None:
                    z = state.q[7:]-demo.state.q[7:] + state.v[6:]/controller.posture_rate
                    filtered_posture = np.abs(z)
                    peak_filtered_joint = max(peak_filtered_joint, float(np.max(filtered_posture)))
            squared += error**2
            if steps > period:
                cycle_squared += error**2
                if plant.steps % period == 0:
                    cycle_rms.append(1000.*np.sqrt(cycle_squared/period))
                    cycle_squared = 0.
            efforts = abs(result.command.torque)
            excursions = abs(state.q[7:]-demo.state.q[7:])
            effort = float(efforts.max())
            excursion = float(excursions.max())
            lateral = abs(float(com[1]-demo.initial_com[1]))
            peaks = [key for key, value, high in (
                ("torque", effort, torque), ("motion", excursion, motion),
                ("error", error, peak_error), ("shift", lateral, shift)
            ) if value > high or plant.steps == 1]
            # Check accepted plant states, independent of the planner's
            # optional inset, measured angles and nominal posture band.
            joint_speed = np.abs(state.v[6:])
            fastest = int(joint_speed.argmax())
            speed = float(joint_speed[fastest])
            speed_squared += float(joint_speed @ joint_speed)
            if speed > peak_speed:
                peak_speed = speed
                results["fastest_joint"] = joint_names[fastest]
                peaks.append("jointSpeed")
            if frames is not None:
                packet_data.update(jointSpeed=round(speed, 8), jointSpeedJoint=fastest)
            distance = np.minimum(state.q[7:]-joint_low, joint_high-state.q[7:])
            closest = int(distance.argmin())
            clearance = float(distance[closest])
            if clearance < min_clearance:
                min_clearance = clearance
                results["min_joint_clearance_rad"] = clearance
                results["closest_joint"] = joint_names[closest]
                peaks.append("clearance")
            if frames is not None:
                packet_data.update(clearance=round(clearance*1000., 8), clearanceJoint=closest)
            if frames is not None:
                for key, value in zip(("errorX", "errorY", "errorZ"), np.abs(displacement)):
                    packet_data[key] = round(float(value)*1000., 8)
                    if value > packet_peaks.get(key, -1.):
                        peaks.append(key)
                        packet_peaks[key] = value
            change = curvature = None
            if last_torque is not None:
                step = result.command.torque-last_torque
                joint_change_squared += step*step
                if frames is not None and pair_indices is not None:
                    # Orthogonal sum and difference preserve squared magnitude.
                    i, j = pair_indices
                    for field, value in (("pairSum", step[i]+step[j]), ("pairDiff", step[i]-step[j])):
                        value = abs(float(value))*2.**-.5
                        packet_data[field] = round(value, 8)
                        if value > packet_peaks.get(field, -1.):
                            peaks.append(field)
                            packet_peaks[field] = value
                if last_step is not None:
                    second = abs(step-last_step)
                    curvature = float(second.max())
                    if curvature > max_curvature or plant.steps == 3:
                        peaks.append("curvature")
                        max_curvature = curvature
                    curvature_squared += curvature**2
                last_step = step
                differences = abs(step)
                change = float(differences.max())
                if change > max_change or plant.steps == 2:
                    peaks.append("change")
                    max_change = change
                change_squared += change**2
            last_torque = result.command.torque
            if trace_packets:
                # Snapshot only accepted commands, including the last one before a fault.
                age = encoder_filter.age_steps*dt*1000.
                reserve = 100.*controller.contact_reserve
                packet_data.update(age=round(age, 6), reserve=round(reserve, 6))
                if resume_delay:
                    packet_data["waiting"] = driver.waiting
                if tracking_schedule is not None:
                    rate = controller.com_tracking_rate
                    if isinstance(rate, np.ndarray):
                        packet_data["trackingAxes"] = rate.tolist()
                        rate = float(rate.min())
                    packet_data["tracking"] = rate
                # Sensor errors belong to the observation that produced
                # this command. The posture is evaluated after the step.
                for field, values, scale in (("angleError", driver.angle_error, 1e3),
                                             ("rateError", driver.rate_error, 1e3),
                                             ("filtered", filtered_posture, 1.)):
                    if values is not None:
                        index = int(np.argmax(np.abs(values)))
                        value = abs(float(values[index]))*scale
                        packet_data[field] = round(value, 7)
                        packet_data[field+"Joint"] = index
                        if value > packet_peaks.get(field, -1.):
                            peaks.append(field)
                            packet_peaks[field] = value
                if age > max_age:
                    peaks.append("age")
                    max_age = age
                if reserve > max_reserve:
                    peaks.append("reserve")
                    max_reserve = reserve
            if frames is not None and backend == "tube":
                for field, value in zip(("tubeX", "tubeY", "tubeZ"), filtered_com):
                    packet_data[field] = round(float(value)*1000., 8)
                    if value > packet_peaks.get(field, -1.):
                        peaks.append(field)
                        packet_peaks[field] = value
            if frames is not None and plan_update is not None:
                # Use the previous plan at this exact sample, before propagation.
                # A reused plan has no discontinuity, even when tracking error grows.
                packet_data["refresh"] = plan_update.reason
                for field, value in (("residual", (plan_update.tracking_error or 0.)*1e3),
                                     ("jump", jump*1e6)):
                    packet_data[field] = round(value, 8)
                    if value > packet_peaks.get(field, -1.):
                        peaks.append(field)
                        packet_peaks[field] = value
            peak_steps.update(dict.fromkeys(peaks, plant.steps))
            peak_error = max(peak_error, error)
            shift = max(shift, lateral)
            torque = max(torque, effort)
            motion = max(motion, excursion)
            contact = max(contact, controller.contact_violation(plant.wrench))
            violation = max(violation, result.control.violation, result.control.dynamics_residual,
                            result.control.contact_residual)
            projected += result.control.solver.detail.startswith("projected")
            if frames is not None:
                joints = [int(efforts.argmax()), int(excursions.argmax()),
                          None if change is None else int(differences.argmax()),
                          None if curvature is None else int(second.argmax())]
                if plant.steps % stride == 0 or peaks:
                    frame = _frame(demo, plant, terms, effort, excursion, joints, change, curvature)
                    frame.update(packet_data)
                    if plant.steps % stride == 0:
                        frames.append(frame)
                    else:
                        peak_frames.update(dict.fromkeys(peaks, frame))
    except RuntimeError as exc:
        results.update(status="stopped", detail=str(exc))
    finally:
        if not plant.stops:
            plant.stop()
    if trace_pair is not None and frames is not None:
        results["trace_pair"] = list(trace_pair)
    if step_pairs:
        results["joint_step_pairs"] = [[joint_names[i], joint_names[j], rho]
                                       for i, j, rho in controller.torque_step_pairs]
    if joint_step_weights:
        results["joint_step_weights"] = {name: float(value) for name, value in joint_step_weights}
    if joint_radii:
        results["joint_radii_rad"] = dict(joint_radii)
    if propagate_after is not None:
        results.update(propagate_after_steps=propagate_after, propagated_samples=driver.propagated,
                       stabilization_rate=stabilization_rate)
    if resume_delay:
        results.update(resume_delay_steps=resume_delay, waiting_steps=driver.waited)
    if driver is not plant and driver.values:
        results["rms_measured_position_error_rad"] = np.sqrt(driver.squared_position/driver.values)
        results["rms_measured_velocity_error_rad_s"] = np.sqrt(driver.squared_velocity/driver.values)
    if contact_position_damping is not None:
        results["peak_measured_position_error_rad"] = driver.peak_position_error
        results["contact_position_damping"] = contact_position_damping
    if contact_velocity_damping is not None:
        results["peak_measured_velocity_error_rad_s"] = driver.peak_error
        results["contact_velocity_damping"] = contact_velocity_damping
    results.update(completed_steps=plant.steps,
                   replans=demo.planner.replans if demo.planner is not None else 0,
                   projected_steps=projected)
    if demo.reference_manager is not None:
        if early_replan_error is not None:
            if early_replan_mode != "absolute":
                results["early_replan_mode"] = early_replan_mode
            results.update(early_replan_error_m=demo.reference_manager.early_replan_error,
                           min_replan_period_s=demo.reference_manager.min_replan_period,
                           early_replans=demo.reference_manager.early_replans)
        if position_feedback_ramp is not None:
            results["position_feedback_ramp_m"] = demo.reference_manager.position_feedback_ramp
            if position_feedback_curve != "linear":
                results["position_feedback_curve"] = demo.reference_manager.position_feedback_curve
        if periodic_velocity_feedback is not None:
            results["periodic_velocity_feedback"] = demo.reference_manager.periodic_velocity_feedback
        results.update(periodic_feedback=demo.reference_manager.periodic_feedback,
                       replan_period_s=demo.reference_manager.replan_period,
                       max_replan_position_jump_mm=1000.*position_jump,
                       max_replan_velocity_jump_mm_s=1000.*velocity_jump,
                       continuity_fallbacks=demo.reference_manager.continuity_fallbacks)
    if steps > period:
        results.update(cycle_com_rms_mm=cycle_rms)
    if plant.steps >= 3:
        results.update(max_torque_curvature_Nm=max_curvature,
                       rms_torque_curvature_Nm=np.sqrt(curvature_squared/(plant.steps-2)))
    if plant.steps >= 2:
        # Keep the original RMS of the maximum change and report how the
        # same changes are distributed across all actuators.
        means = joint_change_squared/(plant.steps-1)
        results.update(rms_all_torque_change_Nm=float(np.sqrt(means.mean())),
                       rms_joint_torque_change_Nm=dict(zip(joint_names, np.sqrt(means).tolist())),
                       max_torque_change_Nm=max_change,
                       rms_torque_change_Nm=np.sqrt(change_squared/(plant.steps-1)))
    if plant.steps:
        if backend == "tube":
            results["filtered_reference_axis_peak_mm"] = (1000.*peak_filtered).tolist()
            if rates is not None:
                results["peak_filtered_joint_change_rad"] = peak_filtered_joint
        if frames is not None:
            results.update(joint_names=joint_names)
            if frames[-1]["step"] != plant.steps:
                frames.append(_frame(demo, plant, robot.terms(plant.read()),
                                     effort, excursion, joints, change, curvature))
                frames[-1].update(packet_data)
            if peak_frames:
                keep = set(peak_steps.values()) - {f["step"] for f in frames}
                samples = {f["step"]: f for f in peak_frames.values()}
                frames.extend(samples[i] for i in keep)
                frames.sort(key=lambda f: f["step"])
        results.update(com_axis_rms_mm=(1000.*np.sqrt(axis_squared/plant.steps)).tolist(),
                       com_rms_mm=1000.*np.sqrt(squared/plant.steps), com_peak_mm=1000.*peak_error,
                       peak_steps=peak_steps,
                       reference_axis_peak_mm=(1000.*peak_reference).tolist(),
                       peak_joint_speed_rad_s=peak_speed,
                       rms_joint_speed_rad_s=float(np.sqrt(speed_squared/(robot.na*plant.steps))),
                       peak_torque_Nm=torque, peak_joint_change_rad=motion,
                       max_forward_cone_violation=contact, max_wbc_residual=violation)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=(*CONTROLLERS, "all"), default="all")
    parser.add_argument("--reference", choices=("analytic", "mpc"), default="analytic")
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--replan-period", type=float, default=.1,
                        help="time in seconds between scheduled MPC updates")
    parser.add_argument("--periodic-velocity-feedback", type=float,
                        help="override the velocity fraction at scheduled MPC replans")
    parser.add_argument("--periodic-feedback", type=float, default=1.,
                        help="fraction of measured position and velocity error at periodic MPC updates")
    parser.add_argument("--position-feedback-ramp", type=float,
                        help="horizontal position error in m at which MPC position feedback saturates")
    parser.add_argument("--position-feedback-curve", choices=("linear", "quadratic", "smoothstep"), default="linear",
                        help="MPC position gain as a function of the capped error fraction")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--forward-amplitude", type=float, default=0.,
                        help="add a world X target in metres at twice the lateral frequency")
    parser.add_argument("--amplitude", type=float, default=.035)
    parser.add_argument("--push", nargs=3, type=float, default=(0., 3., 0.),
                        help="world force in N at the pelvis")
    parser.add_argument("--push-duration", type=float, default=.2,
                        help="push duration in seconds on the 5 ms control grid")
    parser.add_argument("--push-start", type=float, default=2.,
                        help="push onset in seconds on the 5 ms grid of each 8 s period")
    parser.add_argument("--budget", nargs=3, type=float, default=(0., 5., 0.),
                        help="absolute world-axis force bounds in N for all except weighted")
    parser.add_argument("--joint-limit-margin", dest="joint_limit_margins", nargs=2, action="append",
                        metavar=("JOINT", "RAD"), help="inset both model position limits by joint, repeatable")
    parser.add_argument("--joint-speed-damping", type=float, nargs=2, metavar=("THRESHOLD", "GAIN"),
                        help="extra soft damping above a joint speed in rad/s, gain in 1/s")
    parser.add_argument("--posture-radius", type=float,
                        help="maximum joint change in rad for all except weighted")
    parser.add_argument("--posture-rate", type=float,
                        help="optional joint limit approach rate in 1/s for all except weighted")
    parser.add_argument("--contact-position-damping", type=float,
                        help="fit small encoder errors to fixed anchor poses with this damping")
    parser.add_argument("--contact-velocity-damping", type=float,
                        help="fit joint velocities to stationary contacts with this damping")
    parser.add_argument("--posture-decay-rate", type=float,
                        help="filtered joint error contraction rate in 1/s, requires --posture-rate")
    parser.add_argument("--joint-velocity-error", type=float,
                        help="absolute speed error bound for joint motion limits in rad/s, except weighted")
    parser.add_argument("--joint-rate", dest="joint_rates", nargs=2, action="append",
                        metavar=("JOINT", "RATE"), help="override --posture-rate by joint name, repeatable")
    parser.add_argument("--torque-step-limit", type=float,
                        help="maximum change per joint in N m after the first command, except weighted")
    parser.add_argument("--torque-step-weight", type=float, default=0.,
                        help="weight on squared torque changes for all except weighted")
    parser.add_argument("--joint-step-weight", dest="joint_step_weights", nargs=2, action="append",
                        metavar=("JOINT", "WEIGHT"), help="override --torque-step-weight by joint except weighted, repeatable")
    parser.add_argument("--joint-step-pair", dest="joint_step_pairs", nargs=3, action="append",
                        metavar=("FIRST", "SECOND", "RHO"),
                        help="couple torque changes of two actuators with coefficient in [-1,1], repeatable")
    parser.add_argument("--torque-curvature-weight", type=float, default=0.,
                        help="penalize squared second differences of torque, except weighted")
    parser.add_argument("--com-bias-limit", type=float,
                        help="per-axis cap in m/s² on measured acceleration bias compensation, except weighted")
    parser.add_argument("--com-bias-alpha", type=float, default=1.,
                        help="weight of the latest measured residual, requires --com-bias-limit")
    parser.add_argument("--projection-solver", choices=("python", "native"), default="python",
                        help="least-squares kernel for fallback projection, except weighted")
    parser.add_argument("--projection-start", choices=("active", "crossed"), default="active",
                        help="initialization for fallback contact projection, except weighted")
    parser.add_argument("--jerk-preview", action="store_true",
                        help="track interval-average reference jerk in the MPC cost")
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--com-tracking-axes", type=float, nargs=3, metavar=("X", "Y", "Z"),
                          help="nominal CoM response rates by world axis in 1/s, except weighted")
    tracking.add_argument("--com-tracking-rate", type=float,
                        help="discrete nominal CoM response rate in 1/s, except weighted")
    observer = parser.add_mutually_exclusive_group()
    observer.add_argument("--com-kalman-alpha", type=float,
                          help="Kalman position gain in (0,1), requires --com-bias-limit and default alpha")
    observer.add_argument("--com-kalman-axes", type=float, nargs=3, metavar=("X", "Y", "Z"),
                          help="independent Kalman position gains in world axes, requires --com-bias-limit")
    observer.add_argument("--com-observer-gain", type=float,
                        help="position observer in (0,1], requires --com-bias-limit and default alpha")
    parser.add_argument("--contact-reserve", type=float, help="shrink contact cones by a fraction in [0, .75]")
    radii = parser.add_mutually_exclusive_group()
    radii.add_argument("--com-radius", type=float, default=.004,
                       help="common CoM position radius in m for tube")
    radii.add_argument("--com-axis-radii", type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="world-axis CoM position radii in m for tube")
    parser.add_argument("--com-rate", type=float, default=8.,
                        help="CoM tracking response rate in 1/s for tube")
    parser.add_argument("--com-decay-rate", type=float,
                        help="filtered CoM error contraction rate in 1/s for tube")
    parser.add_argument("--html", type=Path, help="write an offline comparison and pose replay")
    options = vars(parser.parse_args())
    axis_rates = options.pop("com_tracking_axes")
    if axis_rates is not None:
        options["com_tracking_rate"] = axis_rates
    axis_gains = options.pop("com_kalman_axes")
    if axis_gains is not None:
        options["com_kalman_alpha"] = axis_gains
    axis_radii = options.pop("com_axis_radii")
    if axis_radii is not None:
        options["com_radius"] = axis_radii
    selected = options.pop("backend")
    if options["position_feedback_curve"] != "linear" and options["position_feedback_ramp"] is None:
        parser.error("nonlinear feedback requires --position-feedback-ramp")
    if options["position_feedback_ramp"] is not None and options["reference"] != "mpc":
        parser.error("--position-feedback-ramp requires --reference mpc")
    if selected == "weighted" and (options["joint_step_weights"] or options["joint_step_pairs"]):
        parser.error("joint torque change costs require a bounded controller")
    if selected == "weighted" and options["joint_limit_margins"]:
        parser.error("--joint-limit-margin requires a bounded controller")
    html = options.pop("html")
    if html is not None and options["joint_step_pairs"]:
        options["trace_pair"] = options["joint_step_pairs"][0][:2]
    runs = []
    for name in (CONTROLLERS if selected == "all" else (selected,)):
        frames = [] if html is not None else None
        # The weighted baseline has no torque-difference cost.
        config = options
        if name == "weighted":
            config = dict(options, joint_step_weights=(), joint_step_pairs=(), joint_limit_margins=())
        report = trial(name, **config, frames=frames)
        print(json.dumps(report, allow_nan=False), flush=True)
        if frames is not None:
            runs.append(dict(report=report, frames=frames))
    if html is not None:
        write_replay(html, runs)
