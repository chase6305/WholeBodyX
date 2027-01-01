"""Summarize two matched profiles from compare_contact_tube.py JSON lines."""

import argparse
import json
from statistics import mean
import sys

from compare_contact_tube import observed_bounds, observed_excesses


def _comparison(a, b):
    return dict(baseline=a, candidate=b, change_percent=100*(b/a-1) if a else None)


def summarize(rows, baseline, candidate):
    """Report all stops and excesses, averaging metrics only on common completions."""
    if baseline == candidate:
        raise ValueError("choose two distinct profiles")
    groups = {baseline: {}, candidate: {}}
    studies, lags = set(), set()
    for row in rows:
        name = row["profile"]
        if name not in groups:
            continue
        case = row["case"]
        if case in groups[name]:
            raise ValueError(f"duplicate {name} in case {case}")
        studies.add((row["study"], row["requested_steps"], row["position_sigma_rad"],
                     row.get("max_position_lag_steps"), row.get("loss_block_steps")))
        # A synchronized control can be paired with any one delay.
        if row.get("position_lag_steps"):
            lags.add(row["position_lag_steps"])
        groups[name][case] = row
    left, right = groups.values()
    if not left or left.keys() != right.keys():
        raise ValueError("both profiles must cover the same nonempty set of cases")
    if len(studies) != 1 or len(lags) > 1:
        raise ValueError("use one study, duration, noise level, delay and loss pattern")
    amplitudes = {row.get("forward_amplitude_m", 0.) for group in groups.values() for row in group.values()}
    if len(amplitudes) != 1:
        raise ValueError("use one forward_amplitude_m for both profiles and all cases")
    for case in left:
        for key in ("amplitude_m", "push_N", "push_start_s", "push_duration_s", "peak_velocity_noise_rad_s"):
            if left[case][key] != right[case][key]:
                raise ValueError(f"mismatched {key} in case {case}")

        if left[case].get("restart_spike_steps") != right[case].get("restart_spike_steps"):
            raise ValueError(f"mismatched restart spikes in case {case}")
        if left[case].get("loss_start_step") != right[case].get("loss_start_step"):
            raise ValueError(f"mismatched loss timing in case {case}")
        if left[case].get("dropped_packets") != right[case].get("dropped_packets"):
            raise ValueError(f"mismatched packet loss in case {case}")
    common = set(left)
    profiles = {}
    passed = {name: set() for name in groups}
    for name, group in groups.items():
        stopped, excesses, over = [], [], []
        checked = 0
        clearances = []
        tightest = {}
        axis_bounds = {}
        unlabeled = set()
        for case, row in sorted(group.items()):
            excess = observed_excesses(row)
            if excess is None:
                stopped.append(dict(case=case, steps=row["completed_steps"], detail=row.get("detail", "")))
                common.discard(case)
                continue
            # Compare physical slack, not the planner's inner radius.
            # Sorted cases make ties reproducible even for shuffled JSONL.
            for metric, peak, limit in observed_bounds(row):
                margin = limit-peak
                if metric not in tightest or margin < tightest[metric]["margin"]:
                    tightest[metric] = dict(case=case, peak=peak, limit=limit, margin=margin)
            for metric, field in (("com", "reference_axis_peak_mm"),
                                  ("filtered_com", "filtered_reference_axis_peak_mm")):
                # Legacy summaries may only contain a maximum without axis labels.
                if len(row[field]) != 3:
                    unlabeled.add(metric)
                    continue
                axes = axis_bounds.setdefault(metric, {})
                limit = tightest[metric]["limit"]
                for axis, peak in zip("xyz", row[field]):
                    if axis not in axes or peak > axes[axis]["peak"]:
                        axes[axis] = dict(case=case, peak=peak, limit=limit, margin=limit-peak)
            if "min_joint_clearance_rad" in row and "closest_joint" in row:
                clearances.append((row["min_joint_clearance_rad"], case, row["closest_joint"]))
            if excess:
                excesses.append(dict(case=case, metrics=excess))
            else:
                passed[name].add(case)
            if "peak_measured_velocity_error_rad_s" in row and row.get("joint_velocity_error_rad_s") is not None:
                checked += 1
                if row["peak_measured_velocity_error_rad_s"] > row["joint_velocity_error_rad_s"]:
                    over.append(case)
        for metric in unlabeled:
            axis_bounds.pop(metric, None)
        completed = len(group)-len(stopped)
        closest = None
        if completed and len(clearances) == completed:
            distance, case, joint = min(clearances)
            closest = dict(case=case, joint=joint, clearance_rad=distance)
        # Never count a missing speed budget as a successful check.
        both = len(passed[name].difference(over)) if checked == completed else None
        profiles[name] = dict(closest_limit=closest, within_bounds_and_rate_budget=both,
                              completed=completed, within_bounds=completed-len(excesses),
                              stopped=stopped, excesses=excesses, tightest_bounds=tightest,
                              axis_bounds_mm=axis_bounds,
                              rate_budget_checked=checked, rate_budget_exceeded=over)

    # A net count can hide new failures. Show the direction of every
    # change against the common physical limits, independent of rate noise.
    a_ok, b_ok = passed.values()
    outcomes = dict(both=sorted(a_ok & b_ok), baseline_only=sorted(a_ok-b_ok),
                    candidate_only=sorted(b_ok-a_ok), neither=sorted(set(left)-a_ok-b_ok))
    paired = {}
    for key in ("replans", "com_rms_mm", "rms_torque_change_Nm", "rms_torque_curvature_Nm",
                "peak_joint_speed_rad_s", "rms_joint_speed_rad_s",
                "rms_all_torque_change_Nm", "rms_measured_position_error_rad", "rms_measured_velocity_error_rad_s"):
        if common and all(key in group[i] for group in groups.values() for i in common):
            a, b = (mean(group[i][key] for i in common) for group in groups.values())
            paired[key] = _comparison(a, b)
    axes = {}
    if common and all("com_axis_rms_mm" in g[i] for g in groups.values() for i in common):
        if any(len(g[i]["com_axis_rms_mm"]) != 3 for g in groups.values() for i in common):
            raise ValueError("com_axis_rms_mm must have three world-axis values")
        for j, axis in enumerate("xyz"):
            a, b = (mean(g[i]["com_axis_rms_mm"][j] for i in common) for g in groups.values())
            axes[axis] = _comparison(a, b)
    # Never average different actuator sets or mix new telemetry with
    # legacy records over a smaller subset than the main comparison.
    joint_key = "rms_joint_torque_change_Nm"
    joints = {}
    if common and all(joint_key in g[i] for g in groups.values() for i in common):
        names = left[min(common)][joint_key].keys()
        if any(g[i][joint_key].keys() != names for g in groups.values() for i in common):
            raise ValueError("mismatched torque actuator names")
        for name in names:
            a, b = (mean(g[i][joint_key][name] for i in common) for g in groups.values())
            joints[name] = _comparison(a, b)
    study, steps, noise, max_lag, block = studies.pop()
    if max_lag is not None and lags:
        raise ValueError("do not mix fixed and variable position lag")
    timing = (dict(position_lag_steps=max(lags, default=0)) if max_lag is None else
              dict(position_lag_steps=None, max_position_lag_steps=max_lag))
    if block is not None:
        timing["loss_block_steps"] = block
    return dict(study=study, requested_steps=steps, position_sigma_rad=noise,
                **timing, baseline=baseline, candidate=candidate,
                forward_amplitude_m=amplitudes.pop(), paired_com_axes_mm=axes,
                cases=len(left), profiles=profiles, within_bounds_pairs=outcomes,
                common_completed=sorted(common), paired_means=paired, paired_joint_changes_Nm=joints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("inputs", nargs="*", help="JSONL files from one study (default stdin)")
    args = parser.parse_args()

    def records():
        if not args.inputs:
            yield from (json.loads(line) for line in sys.stdin if line.strip())
        for path in args.inputs:
            with open(path, encoding="utf-8") as stream:
                yield from (json.loads(line) for line in stream if line.strip())

    try:
        print(json.dumps(summarize(records(), args.baseline, args.candidate), allow_nan=False, indent=2))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
