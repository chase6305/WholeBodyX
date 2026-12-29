"""Bounded-memory endurance check of the H1 fixed-contact dynamics demo."""
import argparse
from collections.abc import Mapping
import heapq
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from _measurement import rss_kib as current_rss_kib, source_hashes, sources_unchanged

ROOT = Path(__file__).resolve().parents[1]


def run(seconds, amplitude, output, controller="wbc", push_force=0., *, cpu_timing=False,
        constrained_preview=False):
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive")
    if constrained_preview and controller != "mpc":
        raise ValueError("constrained preview requires the mpc controller")
    spec = importlib.util.spec_from_file_location("h1_soak_demo", ROOT / "examples/python/h1_dynamics_wbc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    demo = module.DynamicsDemo(amplitude=amplitude, controller=controller, push_force=push_force)
    if constrained_preview:
        # Exercise the interior solver under measured feedback. The built-in
        # trajectory normally fits entirely inside the free-solution bounds.
        limits = dict(velocity_limit=.04, jerk_limit=1., capture_reserve=.005)
        demo.planner = module.CoMPreviewMPC(demo.planner.support_vertices, demo.initial_com[2], **limits)
        demo.reference_manager = module.CoMReferenceManager(demo.planner)
    steps = int(np.ceil(seconds / demo.dt))
    # Fingerprint the actual loaded library modules and robot model. Optional
    # native/visualization modules that this headless path never imports do not
    # form part of its implementation; the manifest states this exact scope.
    paths = [Path(value.__file__).resolve() for name, value in list(sys.modules.items())
             if (name == "wholebodyx" or name.startswith("wholebodyx.")) and getattr(value, "__file__", None)]
    paths += [ROOT / "examples/python/h1_dynamics_wbc.py", Path(__file__).resolve(), demo.urdf.resolve()]
    sources = source_hashes(ROOT, paths)
    started = heartbeat = time.monotonic()
    report = dict(status="running", controller=controller, push_force_n=push_force, requested_seconds=seconds, amplitude=amplitude,
                  source_sha256=sources, steps=0, min_force_n=float("inf"), max_com_error_m=0.,
                  max_contact_position_error_m=0., max_forward_contact_violation=0.,
                  max_constraint_violation=0., max_forward_dynamics_residual=0., max_quaternion_norm_error=0., max_wbc_ms=0.,
                  initial_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report.update(initial_rss_kib=current_rss_kib(), max_sampled_rss_kib=current_rss_kib(),
                  rss_sample_period_s=30.)
    if constrained_preview:
        timing_ms = dict(period_ms=demo.dt * 1000, max_step_ms=0., max_replan_ms=0.,
                         steps_over_period=0, replans_over_period=0,
                         max_step_thread_ms=0., thread_steps_over_period=0)
        report["preview_limits"] = limits
        report["preview_timing"] = timing_ms
    slowest, slowest_cpu = [], []
    if cpu_timing:
        timing = dict(samples=0, wall_total_ms=0., thread_total_ms=0., process_total_ms=0., max_iterations=0)
        report["cpu_timing"] = timing
        usage_scope = getattr(resource, "RUSAGE_THREAD", resource.RUSAGE_SELF)
        timing["resource_scope"] = "thread" if hasattr(resource, "RUSAGE_THREAD") else "process"
        usage_fields = ("ru_nvcsw", "ru_nivcsw", "ru_minflt", "ru_majflt")
        original_solve = demo.controller.solve

        def timed_solve(*args, **kwargs):
            result = None
            unix_start = time.time()
            usage = resource.getrusage(usage_scope)
            wall = time.perf_counter()
            thread, process = time.thread_time(), time.process_time()
            try:
                result = original_solve(*args, **kwargs)
                return result
            finally:
                process_ms = (time.process_time() - process) * 1000
                thread_ms = (time.thread_time() - thread) * 1000
                wall_ms = (time.perf_counter() - wall) * 1000
                after = resource.getrusage(usage_scope)
                resources = {name: getattr(after, name) - getattr(usage, name) for name in usage_fields}
                timing["samples"] += 1
                timing["wall_total_ms"] += wall_ms
                timing["thread_total_ms"] += thread_ms
                timing["process_total_ms"] += process_ms
                iterations = result.get("iterations") if isinstance(result, Mapping) else None
                if iterations is not None:
                    timing["max_iterations"] = max(timing["max_iterations"], int(iterations))
                sample = (wall_ms, timing["samples"], thread_ms, process_ms, iterations, unix_start, resources)
                if len(slowest) < 10:
                    heapq.heappush(slowest, sample)
                elif wall_ms > slowest[0][0]:
                    heapq.heapreplace(slowest, sample)
                cpu_sample = (thread_ms, timing["samples"], sample)
                if len(slowest_cpu) < 10:
                    heapq.heappush(slowest_cpu, cpu_sample)
                elif thread_ms > slowest_cpu[0][0]:
                    heapq.heapreplace(slowest_cpu, cpu_sample)

        demo.controller.solve = timed_solve
    try:
        for index in range(steps):
            if constrained_preview:
                thread_start = time.thread_time()
                step_start = time.perf_counter()
            row = demo.step()
            if constrained_preview:
                step_ms = (time.perf_counter() - step_start) * 1000
                thread_ms = (time.thread_time() - thread_start) * 1000
                timing_ms["max_step_thread_ms"] = max(thread_ms, timing_ms["max_step_thread_ms"])
                timing_ms["thread_steps_over_period"] += int(thread_ms > timing_ms["period_ms"])
                timing_ms["max_step_ms"] = max(step_ms, timing_ms["max_step_ms"])
                timing_ms["max_replan_ms"] = max(row["mpc_ms"], timing_ms["max_replan_ms"])
                timing_ms["steps_over_period"] += int(step_ms > timing_ms["period_ms"])
                timing_ms["replans_over_period"] += int(row["mpc_ms"] > timing_ms["period_ms"])
            report["steps"] = index + 1
            report["min_force_n"] = min(report["min_force_n"], row["left_fz_n"], row["right_fz_n"])
            for key, source in (("max_com_error_m", "com_error_m"),
                                ("max_contact_position_error_m", "contact_position_error_m"),
                                ("max_forward_contact_violation", "forward_contact_violation"),
                                ("max_constraint_violation", "constraint_violation"),
                                ("max_forward_dynamics_residual", "forward_dynamics_residual"),
                                ("max_wbc_ms", "wbc_ms")):
                report[key] = max(report[key], row[source])
            report["max_quaternion_norm_error"] = max(report["max_quaternion_norm_error"],
                                                       abs(float(np.linalg.norm(demo.state.q[3:7])) - 1))
            if index % 1000 == 0:
                if demo.max_contact_error > 1e-4:
                    raise AssertionError("contact position drift exceeds 0.1 mm")
                if np.any(demo.state.q[7:] < demo.robot.model.lowerPositionLimit[7:] - 1e-6) or np.any(
                        demo.state.q[7:] > demo.robot.model.upperPositionLimit[7:] + 1e-6):
                    raise AssertionError("joint position limit exceeded")
                if time.monotonic() - heartbeat >= 30:
                    heartbeat = time.monotonic()
                    rss = current_rss_kib()
                    report["max_sampled_rss_kib"] = max(report["max_sampled_rss_kib"] or 0, rss or 0) or None
                    print(json.dumps(dict(simulation_s=demo.state.stamp, wall_s=heartbeat - started,
                                          contact_error_m=demo.max_contact_error,
                                          current_rss_kib=rss,
                                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if cpu_timing:
            def timing_row(sample):
                wall, index, thread, process, iterations, unix_start, resources = sample
                return dict(wall_ms=wall, sample=index, thread_ms=thread, process_ms=process,
                            wall_minus_thread_ms=wall - thread, iterations=iterations,
                            unix_start_s=unix_start, resource_delta=resources)

            timing["slowest_wbc_calls"] = [timing_row(sample) for sample in sorted(slowest, reverse=True)]
            timing["slowest_cpu_wbc_calls"] = [timing_row(sample) for _, _, sample in sorted(slowest_cpu, reverse=True)]
        report.update(simulation_s=demo.state.stamp, wall_s=time.monotonic() - started,
                      mpc_continuity_fallbacks=demo.mpc_continuity_fallbacks,
                      solver_setups=demo.controller.solver_setups, solver_recoveries=demo.controller.solver_recoveries, mpc_replans=0 if demo.planner is None else demo.planner.replans,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if constrained_preview:
            report.update(mpc_free=demo.planner._direct_solves, mpc_interior=demo.planner._interior_solves,
                          mpc_backend=demo.planner._qp_solves)
        report["source_unchanged"] = sources_unchanged(ROOT, report["source_sha256"])
        report["final_rss_kib"] = current_rss_kib()
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push-force", type=float, default=0.)
    parser.add_argument("--cpu-timing", action="store_true", help="record WBC wall/thread/process clocks and ten slowest calls")
    parser.add_argument("--controller", choices=("wbc", "mpc"), default="wbc")
    parser.add_argument("--constrained-preview", action="store_true",
                        help="exercise MPC with 0.04 m/s speed, 1 m/s^3 jerk and 5 mm capture reserve")
    parser.add_argument("--seconds", type=float, default=3600.)
    parser.add_argument("--amplitude", type=float, default=.05)
    parser.add_argument("--output", type=Path, default=Path("/tmp/h1-dynamics-soak.json"))
    args = parser.parse_args()
    run(args.seconds, args.amplitude, args.output, args.controller, args.push_force, cpu_timing=args.cpu_timing,
        constrained_preview=args.constrained_preview)
