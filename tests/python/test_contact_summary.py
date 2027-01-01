"""Check pairing, censored trajectories and sensor budgets independently."""

import pytest

from summarize_contact_tube import summarize


def sample(profile, case, **changes):
    row = dict(study="example", case=case, profile=profile, requested_steps=1600, completed_steps=1600,
               status="completed", position_sigma_rad=.0001, amplitude_m=.05, push_N=[1., 5., -3.],
               push_start_s=0., push_duration_s=8., peak_velocity_noise_rad_s=.01,
               reference_axis_peak_mm=[1.], filtered_reference_axis_peak_mm=[3.],
               peak_joint_change_rad=.3, peak_filtered_joint_change_rad=.34, posture_radius_rad=.35,
               torque_step_limit_Nm=.5, max_torque_change_Nm=.4, replans=800, com_rms_mm=0.)
    return dict(row, **changes)


def test_matched_means_keep_completed_excesses_and_exclude_partial_runs():
    rows = [sample("x", 1), sample("x", 2, replans=900),
            sample("y", 2, status="stopped", completed_steps=100, replans=20),
            sample("y", 1, replans=400, peak_filtered_joint_change_rad=.36,
                   peak_measured_velocity_error_rad_s=.019, joint_velocity_error_rad_s=.018)]
    result = summarize(rows, "x", "y")
    assert result["common_completed"] == [1]
    assert result["profiles"]["x"]["rate_budget_checked"] == 0
    y = result["profiles"]["y"]
    assert y["completed"] == 1 and y["within_bounds"] == 0
    assert y["stopped"] == [dict(case=2, steps=100, detail="")]
    assert y["excesses"] == [dict(case=1, metrics=["filtered_posture"])]
    assert y["rate_budget_exceeded"] == [1]
    assert result["paired_means"]["replans"] == dict(baseline=800, candidate=400, change_percent=-50.)
    assert result["paired_means"]["com_rms_mm"]["change_percent"] is None
    assert summarize(rows[1:3], "x", "y")["paired_means"] == {}


def test_reject_unmatched_duplicate_or_mixed_trials():
    a, b = sample("x", 1, position_lag_steps=4), sample("y", 1, position_lag_steps=0)
    assert summarize([a, b], "x", "y")["position_lag_steps"] == 4
    for rows in ([], [a], [a, b, a], [a, dict(b, case=2)], [a, dict(b, push_duration_s=1.)],
                 [a, dict(b, position_sigma_rad=.0002)], [a, dict(b, position_lag_steps=10)]):
        with pytest.raises(ValueError):
            summarize(rows, "x", "y")
    with pytest.raises(ValueError, match="distinct"):
        summarize([a], "x", "x")


def test_packet_summaries_preserve_variable_delay_and_check_loss_counts():
    x = sample("x", 1, max_position_lag_steps=10, dropped_packets=160, rms_torque_curvature_Nm=.2)
    y = dict(x, profile="y", rms_torque_curvature_Nm=.15)
    result = summarize([x, y], "x", "y")
    assert result["position_lag_steps"] is None and result["max_position_lag_steps"] == 10
    assert result["paired_means"]["rms_torque_curvature_Nm"]["change_percent"] == pytest.approx(-25.)
    for update in (dict(max_position_lag_steps=20), dict(position_lag_steps=4), dict(dropped_packets=161)):
        with pytest.raises(ValueError):
            summarize([x, dict(y, **update)], "x", "y")


def test_equal_counts_cannot_pair_scattered_and_block_losses():
    x = sample("x", 1, max_position_lag_steps=10, dropped_packets=160, loss_block_steps=0)
    y = dict(x, profile="y")
    assert summarize([x, y], "x", "y")["loss_block_steps"] == 0
    with pytest.raises(ValueError, match="loss pattern"):
        summarize([x, dict(y, loss_block_steps=20)], "x", "y")


def test_inner_planning_radius_keeps_the_common_outer_posture_check():
    x = sample("x", 1, posture_radius_rad=.346, outer_posture_radius_rad=.35,
               peak_filtered_joint_change_rad=.349)
    y = dict(x, profile="y", peak_filtered_joint_change_rad=.351)
    profiles = summarize([x, y], "x", "y")["profiles"]
    assert profiles["x"]["within_bounds"] == 1
    assert profiles["y"]["excesses"] == [dict(case=1, metrics=["filtered_posture"])]


def test_equal_loss_counts_must_also_match_start_time():
    x = sample("x", 1, loss_block_steps=160, loss_start_step=240)
    with pytest.raises(ValueError, match="loss timing"):
        summarize([x, dict(x, profile="y", loss_start_step=960)], "x", "y")


def test_restart_spikes_must_share_the_same_sampling_times():
    x = sample("x", 1, restart_spike_steps=[250, 1900])
    with pytest.raises(ValueError, match="restart spikes"):
        summarize([x, dict(x, profile="y", restart_spike_steps=[250, 1901])], "x", "y")


def test_equal_pass_counts_can_hide_opposite_changes():
    rows = [sample(name, case) for case in (4, 3, 2, 1) for name in ("base", "new")]
    rows[0].update(peak_filtered_joint_change_rad=.351)
    rows[1].update(status="stopped", completed_steps=50)
    rows[2].update(status="stopped", completed_steps=45)
    rows[5].update(max_torque_change_Nm=.6)
    rows[7].update(peak_measured_velocity_error_rad_s=.03, joint_velocity_error_rad_s=.018)
    summary = summarize(rows, "base", "new")
    assert summary["common_completed"] == [1, 2]
    assert summary["within_bounds_pairs"] == dict(both=[1], baseline_only=[2],
                                                   candidate_only=[3], neither=[4])
    assert summary["profiles"]["new"]["rate_budget_exceeded"] == [1]


def test_tightest_observed_bounds_keep_excesses_and_ignore_censored_peaks():
    rows = [sample(name, case, posture_radius_rad=.346, outer_posture_radius_rad=.35)
            for case in (3, 2, 1) for name in ("a", "b")]
    for row in rows:
        if row["profile"] == "b" or row["case"] == 1:
            row.update(status="stopped", completed_steps=42, peak_filtered_joint_change_rad=.4)
    rows[0].update(peak_filtered_joint_change_rad=.351)
    profiles = summarize(rows, "a", "b")["profiles"]
    assert profiles["b"]["tightest_bounds"] == {}
    limits = profiles["a"]["tightest_bounds"]
    assert limits["filtered_posture"] == pytest.approx(
        dict(case=3, peak=.351, limit=.35, margin=-.001)
    )
    assert limits["com"] == dict(case=2, peak=1., limit=4., margin=3.)


def test_axis_margins_use_outer_limit_and_worst_completed_case_per_axis():
    rows = [sample(name, case, com_axis_radii_m=[.00398, .00398, .00395],
                   reference_axis_peak_mm=[.1, 2., 3.], filtered_reference_axis_peak_mm=[.2, 3., 3.96])
            for case in (3, 2, 1) for name in ("a", "b")]
    rows[0]["filtered_reference_axis_peak_mm"] = [.1, 4.01, 3.]
    rows[-2].update(status="stopped", completed_steps=200,
                    filtered_reference_axis_peak_mm=[5., 5., 5.])
    profiles = summarize(rows, "a", "b")["profiles"]
    bounds = profiles["a"]["axis_bounds_mm"]
    assert bounds["com"]["x"]["case"] == 2
    assert bounds["filtered_com"]["y"] == pytest.approx(dict(case=3, peak=4.01, limit=4., margin=-.01))
    assert bounds["filtered_com"]["z"] == pytest.approx(dict(case=2, peak=3.96, limit=4., margin=.04))
    assert profiles["b"]["axis_bounds_mm"]["filtered_com"]["z"]["case"] == 1
    legacy = summarize([sample(n, 1) for n in ("a", "b")], "a", "b")
    assert legacy["profiles"]["a"]["axis_bounds_mm"] == {}
    rows[2]["reference_axis_peak_mm"] = [3.]
    mixed = summarize(rows, "a", "b")["profiles"]["a"]["axis_bounds_mm"]
    assert set(mixed) == {"filtered_com"}


def test_joint_step_means_pair_by_name_over_common_completions():
    rows = [
        sample("a", 1, rms_joint_torque_change_Nm={"hip": 0., "knee": 3.}, rms_all_torque_change_Nm=2.),
        sample("b", 1, rms_joint_torque_change_Nm={"knee": 2., "hip": 1.}, rms_all_torque_change_Nm=1.),
        sample("a", 2, rms_joint_torque_change_Nm={"knee": 5., "hip": 0.}, rms_all_torque_change_Nm=4.),
        sample("b", 2, rms_joint_torque_change_Nm={"knee": 4., "hip": 1.}, rms_all_torque_change_Nm=2.),
        sample("a", 3, status="stopped", completed_steps=1),
        sample("b", 3),
    ]
    result = summarize(rows, "a", "b")
    assert result["paired_means"]["rms_all_torque_change_Nm"]["change_percent"] == -50.
    assert result["paired_joint_changes_Nm"] == {
        "knee": dict(baseline=4., candidate=3., change_percent=-25.),
        "hip": dict(baseline=0., candidate=1., change_percent=None),
    }
    rows[1]["rms_joint_torque_change_Nm"] = {"ankle": 2., "hip": 1.}
    with pytest.raises(ValueError, match="actuator names"):
        summarize(rows, "a", "b")
    del rows[1]["rms_joint_torque_change_Nm"]
    assert summarize(rows, "a", "b")["paired_joint_changes_Nm"] == {}


def test_clearance_and_joint_acceptance_ignore_stops_and_flag_incomplete_legacy_data():
    def record(profile, case, clearance, **kw):
        return sample(profile, case, min_joint_clearance_rad=clearance, closest_joint="shoulder",
                      joint_velocity_error_rad_s=.018, peak_measured_velocity_error_rad_s=.017, **kw)

    rows = [record("a", 1, .003), record("a", 2, .001), record("a", 3, 0., status="stopped"),
            record("b", 1, .002), sample("b", 2), sample("b", 3)]
    rows[1]["peak_measured_velocity_error_rad_s"] = .019
    profiles = summarize(rows, "a", "b")["profiles"]
    assert profiles["a"]["closest_limit"] == dict(case=2, joint="shoulder", clearance_rad=.001)
    assert profiles["a"]["within_bounds"] == 2
    assert profiles["a"]["within_bounds_and_rate_budget"] == 1
    assert profiles["b"]["closest_limit"] is None
    assert profiles["b"]["within_bounds_and_rate_budget"] is None
    rows[1]["max_torque_change_Nm"] = .6
    assert summarize(rows, "a", "b")["profiles"]["a"]["within_bounds_and_rate_budget"] == 1


def test_axis_means_pair_complete_matches_only_and_reject_different_paths():
    x = sample("x", 1, com_axis_rms_mm=[1., 0., 3.], forward_amplitude_m=.01)
    y = dict(x, profile="y", com_axis_rms_mm=[.9, .2, 3.])
    d = summarize([x, y, dict(x, case=2), dict(y, case=2, status="stopped")], "x", "y")
    assert d["forward_amplitude_m"] == .01
    assert d["paired_com_axes_mm"]["x"]["change_percent"] == pytest.approx(-10.)
    assert d["paired_com_axes_mm"]["y"]["change_percent"] is None
    with pytest.raises(ValueError, match="forward_amplitude"):
        summarize([x, dict(y, forward_amplitude_m=.015)], "x", "y")
    with pytest.raises(ValueError, match="three"):
        summarize([x, dict(y, com_axis_rms_mm=[.1])], "x", "y")
    del y["com_axis_rms_mm"]
    assert summarize([x, y], "x", "y")["paired_com_axes_mm"] == {}


def test_joint_speeds_only_compare_complete_pairs_with_telemetry():
    rows = [sample("a", 1, peak_joint_speed_rad_s=2., rms_joint_speed_rad_s=.1),
            sample("b", 1, peak_joint_speed_rad_s=1.5, rms_joint_speed_rad_s=.08)]
    means = summarize(rows, "a", "b")["paired_means"]
    assert means["peak_joint_speed_rad_s"]["change_percent"] == -25.
    assert means["rms_joint_speed_rad_s"]["change_percent"] == pytest.approx(-20.)
    rows.extend([sample("a", 2), sample("b", 2)])
    assert "peak_joint_speed_rad_s" not in summarize(rows, "a", "b")["paired_means"]
