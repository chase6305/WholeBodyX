"""Paired priority WBC thread CPU times, including command and residual checks."""

import argparse
import json
from time import thread_time_ns
from unittest.mock import patch

import numpy as np

import compare_contact_observer as observer
import compare_contact_wbc as controllers


def summarize(samples):
    times = np.asarray(samples, dtype=float)*1.e-6
    if not len(times):
        return {"steps": 0}
    median, p99, p999 = np.percentile(times, [50, 99, 99.9])
    return dict(steps=len(times), median_ms=median, p99_ms=p99, p999_ms=p999,
                max_ms=float(times.max()), over_5ms=int(np.count_nonzero(times > 5.)))


def benchmark(cases, start):
    samples, torques = [], []

    class Timed(controllers.PriorityContactWBC):
        def step(self, *args, **kwargs):
            tick = thread_time_ns()
            result = super().step(*args, **kwargs)
            elapsed = thread_time_ns()-tick
            samples.append((elapsed, result.solver.detail.startswith("projected")))
            torques.append(result.command.torque.copy())
            return result

    modes = ("python", "native")
    times = {name: [] for name in modes}
    projected = {name: [] for name in modes}
    profiles = {k: observer.KALMAN_PROFILES[k] for k in ("difference", "kalman41", "smooth")}
    peak = rms = 0.
    pairs = 0
    # Only instrument this single-threaded experiment. The plant and the
    # reference manager stay outside the timer and retain their own checks.
    with (patch.object(observer, "KALMAN_PROFILES", profiles),
          patch.object(controllers, "PriorityContactWBC", Timed)):
        for case in cases:
            previous = {}
            # Reverse the order within each recurring disturbance class.
            for mode in modes[::-1] if (case//12+case) % 2 else modes:
                trials = observer.compare(case, 1.e-5, kalman=True, projection_start=start,
                                          projection_solver=mode)
                for row in trials:
                    profile = row["profile"]
                    if (row["status"] != "completed" or row["completed_steps"] != len(samples)
                            or row["projected_steps"] != sum(flag for _, flag in samples)):
                        raise RuntimeError(f"incomplete measurement for {case} {mode} {profile}: {row.get('detail')}")
                    times[mode].extend(t for t, _ in samples)
                    projected[mode].extend(t for t, flag in samples if flag)
                    effort = np.asarray(torques)
                    if profile in previous:
                        other, error = previous[profile]
                        if other.shape != effort.shape:
                            raise RuntimeError("paired runs have different lengths")
                        peak = max(peak, float(np.max(abs(effort-other))))
                        rms = max(rms, abs(error-row["com_rms_mm"]))
                        pairs += 1
                    else:
                        previous[profile] = effort, row["com_rms_mm"]
                    samples.clear()
                    torques.clear()
    return dict(projection_start=start, pairs=pairs, max_torque_delta_Nm=peak, max_com_rms_delta_mm=rms,
                solvers={k: dict(all=summarize(times[k]), projected=summarize(projected[k])) for k in modes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=int, choices=range(observer.CASES), default=80, metavar="0..95")
    group.add_argument("--all", action="store_true", help="all 96 scenarios, three profiles each")
    parser.add_argument("--projection-start", choices=("active", "crossed"), default="active")
    args = parser.parse_args()
    result = benchmark(range(observer.CASES) if args.all else (args.case,), args.projection_start)
    print(json.dumps(result, allow_nan=False))
