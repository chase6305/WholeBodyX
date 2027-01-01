"""Compare reactive braking and two sampled MPCs on an XY positioning stage."""

import argparse
import json
from pathlib import Path

import numpy as np

from wholebodyx import BackendRegistry, BallObstacle, ClearanceCost, JointLimits, LinearTask, RobotState
from wholebodyx.simulation import JointIntegrator


DT, STEPS, REPLAN = .1, 32, 4
GOAL = np.array([.7, 0.])
LIMITS = JointLimits([-1., -.72], [1., .72], [1.1, 1.1], [3., 3.])
SCENES = {
    "center": (BallObstacle([0., 0.], .23, padding=.03),),
    "offset": (BallObstacle([.1493, .0675], .49, padding=.03),),
    "slalom": (BallObstacle([-.29, -.1], .17, padding=.03),
               BallObstacle([.29, .1], .17, padding=.03)),
}


def trial(method, obstacles, seed, *, buffer=.04, cap_buffer=True, samples=128, steps=STEPS):
    """Return summary and per-knot playback data, using one shared geometry."""
    registry = BackendRegistry()
    wbc = registry.create_controller("barrier", LIMITS, obstacles=obstacles)
    cost = ClearanceCost(obstacles, buffer=buffer, weight=400., goal=GOAL if cap_buffer else None)
    planner = None
    if method != "barrier":
        planner = registry.create_planner(
            method, LIMITS, horizon=28, dt=DT, samples=samples, batch_size=256, iterations=4,
            knots=7, noise=.55, seed=seed, tracking_weight=5., control_weight=.05,
            terminal_weight=45., rollout_cost=cost,
        )
    initial = RobotState([-.7, 0.], [0., 0.])
    plant = JointIntegrator(LIMITS, initial, control_dt=DT)
    positions, commands, stops, predicted = [initial.q], [], [], []
    adjusted = 0
    for k in range(steps):
        state = plant.read()
        target = 5.*(GOAL - state.q)
        if planner is not None:
            i = k % REPLAN
            if i == 0:
                result = planner.solve(state, GOAL)
                if result.plan is None:
                    raise RuntimeError(result.solver.detail)
                plan = result.plan
                predicted.append(plan.positions.tolist())
            target = plan.velocities[i] + 5.*(plan.positions[i] - state.q)
        control = wbc.step(state, [LinearTask(np.eye(2), target)], DT)
        if control.command is None:
            raise RuntimeError(control.solver.detail)
        command = control.command
        adjusted += int(np.linalg.norm(command.velocity - target) > 1e-6)
        duration = DT*(wbc.last_stop_steps + 1)/2.
        stops.append((state.q + duration*command.velocity).tolist())
        commands.append(command.velocity)
        plant.write(command)
        positions.append(plant.read().q)

    q, v = np.asarray(positions), np.asarray(commands)
    gaps = np.array([obstacle.segment_clearance(q) for obstacle in obstacles])
    if gaps.min() < -1e-8:
        raise RuntimeError("executed path violated the padded obstacle")
    surface = gaps + np.array([o.padding for o in obstacles])[:, None]
    distance = np.linalg.norm(q - GOAL, axis=1)
    outside = np.flatnonzero(distance > .01)
    settled = int(outside[-1]) + 1 if len(outside) else 0
    metrics = {
        "settled_s": DT*settled if settled <= steps else None,
        "length_m": float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1))),
        "min_clearance_mm": float(1000.*surface.min()),
        "final_error_mm": float(1000.*distance[-1]),
        "peak_speed_m_s": float(np.max(np.abs(v))),
        "peak_acceleration_m_s2": float(np.max(np.abs(np.diff(v, axis=0, prepend=0.)))/DT),
        "adjusted_commands": adjusted,
    }
    return metrics, dict(positions=q.tolist(), velocities=v.tolist(), stops=stops,
                         plans=predicted, clearance=surface.min(axis=0).tolist())


def run(seed=0, scene="center", html=None):
    obstacles = SCENES[scene]
    results, paths = {}, {}
    for method in ("barrier", "cem", "mppi"):
        results[method], paths[method] = trial(method, obstacles, seed)
    if html is not None:
        template = Path(__file__).with_name("navigation_replay.html.in").read_text(encoding="utf8")
        balls = [dict(center=o.center.tolist(), radius=o.radius, padding=o.padding) for o in obstacles]
        payload = dict(dt=DT, replan=REPLAN, seed=seed, goal=GOAL.tolist(), balls=balls,
                       paths=paths, results=results)
        data = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        Path(html).write_text(template.replace("__WBX_DATA__", data), encoding="utf8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", choices=SCENES, default="center")
    parser.add_argument("--html", type=Path, help="write a self-contained interactive replay")
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.scene, args.html), indent=2, allow_nan=False))
