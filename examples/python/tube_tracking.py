"""Keep mirrored arms near their joint limits with a persistent state offset."""

import json

import numpy as np

from wholebodyx import ConstrainedWBC, LinearTask, RobotState, TubeJointMPC
from wholebodyx.model import PlanarDualArm
from wholebodyx.simulation import JointIntegrator


def trial(*, budget, reserve=0., mirror=False, feedback=.25, replan=10, offsets=None):
    limits, dt = PlanarDualArm().limits, .02
    initial = np.array([.4, -2.3, 1.])
    target = np.array([.65, -2.8, 1.4])
    goal = np.r_[target, -target]
    state = RobotState(np.r_[initial, -initial], np.zeros(6))
    plant = JointIntegrator(limits, state, control_dt=dt)
    controller = ConstrainedWBC(limits)
    planner = TubeJointMPC(limits, horizon=25, dt=dt, control_weight=.01, disturbance=budget,
                           feedback=feedback, velocity_reserve=reserve)
    if not 1 <= replan <= planner.horizon:
        raise ValueError("replan interval must be within the prediction horizon")
    if offsets is None:
        offsets = np.full((160, 6), .0005)
    pairing = np.hstack((np.eye(3), np.eye(3)))
    residuals, commands, distance, deviations = [], [state.v], [], []
    for k, disturbance in enumerate(offsets):
        state = plant.read()
        i = k % replan
        if i == 0:
            solved = planner.solve(state, goal)
            plan = solved.plan
            if plan is None:
                return {"completed": k, "status": solved.solver.status, "stage": "mpc"}
        if budget:
            center = planner.command(state).velocity
        else:
            # Use the same terminal hold and tracking gain on an untightened
            # nominal plan. External offsets invalidate the zero-width tube.
            center = plan.velocities[i] - planner.feedback/dt*(state.q - plan.positions[i])
        posture = LinearTask(np.eye(6), center)
        if mirror:
            pair = LinearTask(pairing, -(pairing @ state.q)/dt)
            control = controller.step_levels(state, [[pair], [posture]], dt,
                                             constraints=[planner.velocity_constraint(state)])
        else:
            control = controller.step(state, [posture], dt)
        if control.command is None:
            return {"completed": k, "status": control.solver.status, "stage": "wbc"}
        plant.write(control.command)
        q = plant.read().q + disturbance
        if np.any(q > limits.upper) or np.any(q < limits.lower):
            return {"completed": k, "status": "offset_rejected", "stage": "simulation"}
        plant.inject_configuration_offset(disturbance)
        residuals.append(pairing @ q)
        distance.append(np.max(abs(goal - q)))
        deviations.append(q - plan.positions[i+1])
        commands.append(control.command.velocity)
    return {
        "completed": len(distance),
        "status": "complete",
        "pair_rms_mrad": float(1000.*np.sqrt(np.mean(np.square(residuals)))),
        "peak_plan_error_mrad": float(1000.*np.max(np.abs(deviations))),
        "peak_acceleration_rad_s2": float(np.max(abs(np.diff(commands, axis=0)))/dt),
        "first_within_10_mrad_s": next(((i+1)*dt for i, d in enumerate(distance) if d <= .01), None),
    }


def run():
    return {
        "nominal": trial(budget=0.),
        "feedback": trial(budget=.0005),
        "reserved": trial(budget=.0005, reserve=.01),
        "mirrored": trial(budget=.0005, reserve=.01, mirror=True),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
