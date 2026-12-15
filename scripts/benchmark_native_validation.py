"""Measure native WBC including Python adapters, then check physical commands.

Select a saved baseline or current extension through PYTHONPATH. Timing excludes
task construction, independent checks and the first five solves. Optional traces
support numerical comparison between builds. Percentiles are not real-time guarantees.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter, thread_time

import numpy as np

from wholebodyx import JointLimits, LinearTask, RobotState
from wholebodyx.native import NativeWBC, _extension


def _correlated_tasks(rng, lower, upper, regularization, amplitude):
    """Give signed, nearly parallel columns a known box-constrained optimum."""
    n = len(lower)
    rows = max(1, n // 2)
    jacobian = rng.normal(size=(rows, n)) / np.sqrt(rows)
    first, second = rng.permutation(n)[:2 * (n // 2)].reshape(2, -1)
    gain = rng.choice([-1., 1.], len(first)) * rng.uniform(.5, 1.5, len(first))
    jacobian[:, second] = jacobian[:, first] * gain + .001 * jacobian[:, second]
    target = amplitude * rng.normal(size=rows)
    weight = rng.uniform(.5, 1.5, rows)

    # Prescribe zero gradient in the interior and the appropriate sign at
    # either bound, then solve for the target of a weak posture task.
    face = rng.choice([-1, 0, 0, 1], n)
    expected = np.where(face < 0, lower, np.where(face > 0, upper, rng.uniform(lower, upper)))
    gradient = -face * 10. ** rng.uniform(-6., 0., n)
    posture_weight = .001 * rng.uniform(.5, 1.5, n)
    residual = jacobian.T @ (weight * (jacobian @ expected - target))
    posture = expected + (residual + regularization * expected - gradient) / posture_weight
    return [LinearTask(jacobian, target, weight), LinearTask(np.eye(n), posture, posture_weight)], expected


def benchmark(joints, iterations, *, acceleration=None, near_limits=False, target_amplitude=0.1,
              workload="coupled", regularization=None):
    results, traces = [], {}
    if regularization is None:
        regularization = {"random": 0.01, "correlated": 1e-4}.get(workload, 0.1)
    for n in joints:
        rng = np.random.default_rng(n)
        if workload == "coupled":
            jacobian = rng.normal(size=(2 * n, n))
        limits = JointLimits([-10.0] * n, [10.0] * n, [1.0] * n,
                             None if acceleration is None else [acceleration] * n)
        controller = NativeWBC(limits, regularization=regularization)
        samples, cpu_samples, velocities, iteration_counts = [], [], [], []
        maximum_violation = maximum_stationarity = maximum_error = 0.0
        box_solves = near_bound = max_box_updates = 0
        for k in range(iterations + 5):
            state = RobotState(np.full(n, 9.9995 if near_limits else 0.), np.zeros(n), k * 0.01)
            lower, upper = limits.velocity_bounds(state, 0.01)
            expected = None
            if workload == "posture":
                tasks = [LinearTask(np.eye(n), target_amplitude * np.sin(0.05 * k + np.arange(n)),
                                    np.linspace(0.25, 1.5, n))]
            elif workload == "random":
                rows = max(1, n - 1)
                tasks = [LinearTask(rng.normal(size=(rows, n)), target_amplitude * rng.normal(size=rows))]
            elif workload == "coupled":
                tasks = [LinearTask(
                    jacobian + 0.01 * np.sin(k) * np.eye(2 * n, n),
                    np.full(2 * n, target_amplitude * np.cos(k)),
                )]
            elif workload == "correlated":
                tasks, expected = _correlated_tasks(rng, lower, upper, regularization, target_amplitude)
            else:
                raise ValueError(f"unknown workload: {workload}")
            cpu_started = thread_time()
            started = perf_counter()
            result = controller.step(state, tasks, 0.01)
            elapsed = (perf_counter() - started) * 1e6
            cpu_us = (thread_time() - cpu_started) * 1e6
            if not result.solver.success or result.command is None:
                raise RuntimeError(result.solver)
            velocity = result.command.velocity
            if expected is not None:
                maximum_error = max(maximum_error, float(np.max(np.abs(velocity - expected))))
            violation = max(float(np.max(lower - velocity)), float(np.max(velocity - upper)), 0.0)
            if violation > 1e-6:
                raise RuntimeError(f"invalid physical command: {violation}")
            maximum_violation = max(maximum_violation, violation)
            # Reconstruct the gradient from the tasks, independent of native
            # assembly. A box optimum is a fixed point of projected descent.
            gradient = regularization * velocity
            for task in tasks:
                residual = task.jacobian @ velocity - task.target_velocity
                gradient += task.jacobian.T @ (task.weight * residual)
            projected = np.clip(velocity - gradient, lower, upper)
            stationarity = float(np.max(np.abs(velocity - projected)))
            if not np.isfinite(gradient).all() or not np.isfinite(stationarity):
                raise RuntimeError("nonfinite projected gradient")
            maximum_stationarity = max(maximum_stationarity, stationarity)
            if k >= 5:
                samples.append(elapsed)
                cpu_samples.append(cpu_us)
                velocities.append(velocity)
                iteration_counts.append(result.solver.iterations)
                if result.solver.detail == "WBC box optimum":
                    box_solves += 1
                    max_box_updates = max(max_box_updates, result.solver.iterations)
                near_bound += int(np.minimum(velocity - lower, upper - velocity).min() <= 1e-7)
        results.append(
            dict(
                joints=n,
                p50_us=float(np.median(samples)),
                p95_us=float(np.percentile(samples, 95)),
                p99_us=float(np.percentile(samples, 99)),
                p999_us=float(np.percentile(samples, 99.9)) if iterations >= 1000 else None,
                max_us=max(samples),
                cpu_p50_us=float(np.median(cpu_samples)),
                cpu_p95_us=float(np.percentile(cpu_samples, 95)),
                box_solves=box_solves,
                max_box_updates=max_box_updates if box_solves else None,
                samples_near_bound=near_bound,
                mean_iterations=float(np.mean(iteration_counts)),
                max_physical_violation=maximum_violation,
                max_projected_gradient=maximum_stationarity,
            )
        )
        if workload == "correlated":
            results[-1]["max_velocity_error"] = maximum_error
        traces[str(n)] = np.asarray(velocities)
    extension = Path(_extension().__file__)
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        warmup=5,
        iterations=iterations,
        acceleration=acceleration,
        near_limits=near_limits,
        target_amplitude=target_amplitude,
        workload=workload,
        regularization=regularization,
        threads={
            name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        native_binary=str(extension.resolve()),
        native_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
        results=results,
    ), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", nargs="+", type=int, default=[6, 19, 29])
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--acceleration", type=float, help="enable velocity-slew and braking bounds")
    parser.add_argument("--near-limits", action="store_true", help="exercise the exact braking envelope")
    parser.add_argument("--target-amplitude", type=float, default=0.1,
                        help="increase to force active bounds on coupled tasks")
    parser.add_argument("--workload", choices=("coupled", "posture", "random", "correlated"),
                        default="coupled", help="correlated uses signed column pairs and a known optimum")
    parser.add_argument("--regularization", type=float,
                        help="velocity penalty (random 0.01, correlated 1e-4, other tasks 0.1)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or any(n < 1 for n in args.joints):
        parser.error("iterations and joint counts must be positive")
    if args.acceleration is not None and (not np.isfinite(args.acceleration) or args.acceleration <= 0):
        parser.error("acceleration must be finite and positive")
    if not np.isfinite(args.target_amplitude) or args.target_amplitude <= 0:
        parser.error("target amplitude must be finite and positive")
    if args.regularization is not None and (not np.isfinite(args.regularization) or args.regularization <= 0):
        parser.error("regularization must be finite and positive")
    report, traces = benchmark(args.joints, args.iterations, acceleration=args.acceleration,
                               near_limits=args.near_limits, target_amplitude=args.target_amplitude,
                               workload=args.workload, regularization=args.regularization)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.trace, **traces)
    print(rendered)
