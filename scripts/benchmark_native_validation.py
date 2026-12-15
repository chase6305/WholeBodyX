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


def benchmark(joints, iterations, *, acceleration=None, near_limits=False, target_amplitude=0.1,
              workload="coupled", regularization=None):
    results, traces = [], {}
    if regularization is None:
        regularization = 0.01 if workload == "random" else 0.1
    for n in joints:
        rng = np.random.default_rng(n)
        if workload == "coupled":
            jacobian = rng.normal(size=(2 * n, n))
        limits = JointLimits([-10.0] * n, [10.0] * n, [1.0] * n,
                             None if acceleration is None else [acceleration] * n)
        controller = NativeWBC(limits, regularization=regularization)
        samples, cpu_samples, velocities, iteration_counts = [], [], [], []
        maximum_violation = maximum_stationarity = 0.0
        box_solves = near_bound = max_box_updates = 0
        for k in range(iterations + 5):
            state = RobotState(np.full(n, 9.9995 if near_limits else 0.), np.zeros(n), k * 0.01)
            if workload == "posture":
                task = LinearTask(np.eye(n), target_amplitude * np.sin(0.05 * k + np.arange(n)),
                                  np.linspace(0.25, 1.5, n))
            elif workload == "random":
                rows = max(1, n - 1)
                task = LinearTask(rng.normal(size=(rows, n)), target_amplitude * rng.normal(size=rows))
            elif workload == "coupled":
                task = LinearTask(
                    jacobian + 0.01 * np.sin(k) * np.eye(2 * n, n),
                    np.full(2 * n, target_amplitude * np.cos(k)),
                )
            else:
                raise ValueError(f"unknown workload: {workload}")
            cpu_started = thread_time()
            started = perf_counter()
            result = controller.step(state, [task], 0.01)
            elapsed = (perf_counter() - started) * 1e6
            cpu_us = (thread_time() - cpu_started) * 1e6
            if not result.solver.success or result.command is None:
                raise RuntimeError(result.solver)
            lower, upper = limits.velocity_bounds(state, 0.01)
            velocity = result.command.velocity
            violation = max(float(np.max(lower - velocity)), float(np.max(velocity - upper)), 0.0)
            if violation > 1e-6:
                raise RuntimeError(f"invalid physical command: {violation}")
            maximum_violation = max(maximum_violation, violation)
            # Reconstruct the gradient from the task, independent of native
            # assembly. A box optimum is a fixed point of projected descent.
            residual = task.jacobian @ velocity - task.target_velocity
            gradient = task.jacobian.T @ (task.weight * residual) + regularization * velocity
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
    parser.add_argument("--workload", choices=("coupled", "posture", "random"), default="coupled",
                        help="changing dense, weighted identity, or random low-rank tasks")
    parser.add_argument("--regularization", type=float,
                        help="override the velocity penalty (random 0.01, other tasks 0.1)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or any(n < 1 for n in args.joints):
        parser.error("iterations and joint counts must be positive")
    if args.acceleration is not None and (not np.isfinite(args.acceleration) or args.acceleration <= 0):
        parser.error("acceleration must be finite and positive")
    if not np.isfinite(args.target_amplitude) or args.target_amplitude <= 0:
        parser.error("target amplitude must be finite and positive")
    report, traces = benchmark(args.joints, args.iterations, acceleration=args.acceleration,
                               near_limits=args.near_limits, target_amplitude=args.target_amplitude,
                               workload=args.workload)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.trace, **traces)
    print(rendered)
