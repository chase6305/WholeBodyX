"""CoM references are accepted, scheduled, expired and invalidated explicitly."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wholebodyx import CoMReference, CoMReferenceManager, CoMState
from wholebodyx.centroidal import CoMPlan, CoMPreviewMPC


def planner():
    return CoMPreviewMPC([[-.1, -.2], [.1, -.2], [.1, .2], [-.1, .2]], .95)


def measured(stamp=0., position=None, velocity=None, acceleration=None):
    return CoMState([0, 0, .95] if position is None else position,
                     np.zeros(3) if velocity is None else velocity,
                     np.zeros(3) if acceleration is None else acceleration, stamp)


def desired(stamp, dt=.005):
    return CoMReference([.02, .03, .95], stamp, stamp + dt)


@pytest.mark.parametrize("start", [0., 1e8])
def test_clock_schedule_handles_twenty_small_ticks_per_replan_without_step_drift(start):
    mpc = planner()
    manager = CoMReferenceManager(mpc)
    state = measured(start)
    replan_ticks = []
    preview_calls = []

    def preview(stamps):
        preview_calls.append(stamps.copy())
        return np.tile([.02, .03], (mpc.horizon, 1)), np.zeros((mpc.horizon, 2))

    for tick in range(601):
        update = manager.update(state, desired(state.stamp), .005, preview=preview)
        assert update.success, update.detail
        if update.replanned:
            replan_ticks.append(tick)
        stamp = state.stamp + .005
        p, v, a = manager.plan.sample(stamp)
        state = measured(stamp, np.r_[p, .95], np.r_[v, 0], np.r_[a, 0])
    assert replan_ticks == list(range(0, 601, 20))
    assert len(preview_calls) == len(replan_ticks)
    assert mpc.replans == len(replan_ticks)


def test_replanning_preserves_acceleration_and_forwards_vertical_reference():
    manager = CoMReferenceManager(planner())
    manager.update(measured(), desired(0), .005)
    p, v, a = manager.plan.sample(.1)
    state = measured(.1, np.r_[p, .95], np.r_[v, 0], [0, 0, 0])
    command = CoMReference([.02, .03, .96], .1, .105, [0, 0, .01], [0, 0, .02])
    update = manager.update(state, command, .005)
    assert update.replanned and update.reason == "periodic"
    np.testing.assert_allclose(manager.plan.states[0, 2], a, atol=1e-12)
    assert update.reference.position[2] == .96
    assert update.reference.velocity[2] == .01 and update.reference.acceleration[2] == .02


def test_new_plan_is_a_snapshot_and_stale_or_wrong_start_plans_are_rejected(monkeypatch):
    mpc = planner()
    manager = CoMReferenceManager(mpc)
    original = mpc.plan
    for kind in ("stamp", "start", "height", "coverage"):
        manager.reset()

        def malformed(*args, **kwargs):
            plan = original(*args, **kwargs)
            if kind == "stamp":
                return replace(plan, stamp=.1)
            if kind == "start":
                states = plan.states.copy()
                states[:, 0, 0] += .01
                return replace(plan, states=states)
            if kind == "height":
                return replace(plan, height=.7)
            return CoMPlan(plan.states[:2], plan.jerks[:1], 0., .1, .95, 9.81)

        monkeypatch.setattr(mpc, "plan", malformed)
        update = manager.update(measured(), desired(0), .005)
        assert not update.success and manager.plan is None and update.detail
        monkeypatch.setattr(mpc, "plan", original)
    manager.reset()
    assert manager.update(measured(), desired(0), .005).success
    assert manager.plan is not mpc.last_plan
    np.testing.assert_array_equal(manager.plan.states, mpc.last_plan.states)


def test_infeasible_continuity_seed_retries_once_from_measurement():
    mpc = planner()
    manager = CoMReferenceManager(mpc)
    manager.plan = SimpleNamespace(stamp=0., valid_until=1.,
                                   sample=lambda t: (np.zeros(2), np.zeros(2), np.full(2, 100.)))
    update = manager.update(measured(), desired(0), .005, force=True)
    assert update.success and update.continuity_fallback
    assert manager.continuity_fallbacks == 1
    np.testing.assert_array_equal(manager.plan.states[0, 2], [0, 0])
    manager.plan = SimpleNamespace(stamp=0., valid_until=1.,
                                   sample=lambda t: (np.zeros(2), np.zeros(2), np.full(2, 100.)))
    update = manager.update(measured(acceleration=[100, 100, 0]), desired(0), .005, force=True)
    assert not update.success and update.continuity_fallback and manager.plan is None
    assert mpc.last_plan is None


def test_rollback_is_latched_until_successful_reset_and_reset_failure_discards_plan(monkeypatch):
    mpc = planner()
    manager = CoMReferenceManager(mpc)
    assert manager.update(measured(1), desired(1), .005).success
    assert manager.update(measured(.9), desired(.9), .005).reason == "clock_rollback"
    assert not manager.update(measured(2), desired(2), .005).success
    original = mpc.reset

    def fail():
        raise RuntimeError("external reset failed")

    monkeypatch.setattr(mpc, "reset", fail)
    with pytest.raises(RuntimeError, match="external reset"):
        manager.reset()
    assert manager.plan is None
    assert not manager.update(measured(2), desired(2), .005).success
    monkeypatch.setattr(mpc, "reset", original)
    manager.reset()
    assert manager.update(measured(2), desired(2), .005).success


def test_continuous_support_validator_is_independent_of_qp_matrices():
    mpc = planner()
    valid = mpc.plan([0, 0], [0, 0], [0, 0], np.tile([.02, .03], (20, 1)))
    assert mpc.validate_plan(valid) <= 1e-6
    states = valid.states.copy()
    states[:, 0] += [1, 1]
    outside = replace(valid, states=states)
    # A consistent integrator rollout can still violate the support polygon.
    assert mpc.validate_plan(outside) > .5
    mpc.problem.hessian = np.eye(1)
    assert mpc.validate_plan(valid) <= 1e-6


@pytest.mark.parametrize("gain", [0., .25, 1.])
def test_periodic_feedback_blends_only_horizontal_origin(gain):
    manager = CoMReferenceManager(planner(), periodic_feedback=gain)
    assert manager.update(measured(), desired(0.), .005).success
    p, v, a = manager.plan.sample(.1)
    dp, dv = np.array([.004, -.002]), np.array([.013, -.01])
    state = measured(.1, np.r_[p+dp, .96], np.r_[v+dv, .02])
    update = manager.update(state, desired(.1), .005)
    assert update.replanned and update.reason == "periodic"
    assert update.tracking_error == pytest.approx(.004)
    np.testing.assert_allclose(manager.plan.states[0], [p+gain*dp, v+gain*dv, a], atol=1e-12)
    assert update.reference.position[2] == .95
    assert update.reference.velocity[2] == 0.
    assert manager.planner.validate_plan(manager.plan) <= 1e-6
    manager.reset()
    update = manager.update(state, desired(.1), .005)
    assert update.reason == "initial" and update.success
    np.testing.assert_allclose(update.reference.position[:2], state.position[:2])


@pytest.mark.parametrize("dp,dv,force,reason", [
    (.004, .01, True, "forced"),
    (.031, .01, False, "tracking_error"),
    (.029, .02, False, "periodic"),
])
def test_periodic_feedback_uses_measurement_when_tracking_is_at_risk(dp, dv, force, reason):
    manager = CoMReferenceManager(planner(), periodic_feedback=0.)
    assert manager.update(measured(), desired(0.), .005).success
    p, v, _ = manager.plan.sample(.1)
    state = measured(.1, np.r_[p+[0, dp], .95], np.r_[v+[0, dv], 0.])
    update = manager.update(state, desired(.1), .005, force=force)
    assert update.reason == reason and update.replanned, update.detail
    np.testing.assert_allclose(update.reference.position[:2], state.position[:2])
    np.testing.assert_allclose(update.reference.velocity[:2], state.velocity[:2])


def test_periodic_feedback_retries_with_full_measurement_and_checks_origin(monkeypatch):
    mpc = planner()
    manager = CoMReferenceManager(mpc, periodic_feedback=.25)
    assert manager.update(measured(), desired(0.), .005).success
    p, v, _ = manager.plan.sample(.1)
    state = measured(.1, np.r_[p+.002, .95], np.r_[v+.01, 0.])
    calls = []
    original = mpc.plan

    def fail_once(*args, **kwargs):
        calls.append(np.stack(args[:3]))
        if len(calls) == 1:
            raise RuntimeError("continuation unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(mpc, "plan", fail_once)
    update = manager.update(state, desired(.1), .005)
    assert update.replanned and update.continuity_fallback and len(calls) == 2
    np.testing.assert_allclose(calls[0][:2], [p+.0005, v+.0025])
    np.testing.assert_allclose(calls[1], [p+.002, v+.01, [0., 0.]])
    np.testing.assert_allclose(manager.plan.states[0], calls[1])

    def wrong_origin(position, *args, **kwargs):
        return original(position+.001, *args, **kwargs)

    monkeypatch.setattr(mpc, "plan", wrong_origin)
    update = manager.update(measured(.2), desired(.2), .005)
    assert not update.success and "supplied state" in update.detail and manager.plan is None


@pytest.mark.parametrize("gain", [-.01, 1.01, True, np.nan, np.inf, None, "0", [0.], 1j])
def test_invalid_periodic_feedback(gain):
    with pytest.raises(ValueError, match="periodic_feedback"):
        CoMReferenceManager(planner(), periodic_feedback=gain)


@pytest.mark.parametrize("gp,gv", [(1., 0.), (0., 1.), (.5, .2)])
def test_periodic_velocity_feedback_can_be_tuned_separately(gp, gv):
    manager = CoMReferenceManager(planner(), periodic_feedback=gp, periodic_velocity_feedback=gv)
    assert manager.update(measured(), desired(0.), .005).success
    p, v, a = manager.plan.sample(.1)
    dp, dv = np.array([.002, -.003]), np.array([-.01, .02])
    state = measured(.1, np.r_[p+dp, .96], np.r_[v+dv, .01])
    updated = manager.update(state, desired(.1), .005)
    assert updated.reason == "periodic" and updated.replanned
    np.testing.assert_allclose(manager.plan.states[0], [p+gp*dp, v+gv*dv, a], atol=1e-12)
    # Divergence is checked against the full measured velocity before blending.
    p, v, _ = manager.plan.sample(.2)
    state = measured(.2, np.r_[p+[0., .029], .95], np.r_[v+[0., .02], 0.])
    updated = manager.update(state, desired(.2), .005)
    assert updated.reason == "periodic" and updated.replanned
    np.testing.assert_allclose(updated.reference.position[:2], state.position[:2])
    np.testing.assert_allclose(updated.reference.velocity[:2], state.velocity[:2])


def test_periodic_velocity_feedback_defaults_to_position_fraction():
    manager = CoMReferenceManager(planner(), periodic_feedback=.125)
    assert manager.periodic_velocity_feedback == .125
    for value in (-.01, 1.01, True, np.nan, np.inf, "1", [0.], 1j):
        with pytest.raises(ValueError, match="periodic_velocity_feedback"):
            CoMReferenceManager(planner(), periodic_velocity_feedback=value)


def test_interval_jerk_preview_preserved_across_retry_and_validated(monkeypatch):
    mpc = planner()
    manager = CoMReferenceManager(mpc)
    targets = np.zeros((mpc.horizon, 2))
    jerks = np.tile([.1, -.2], (mpc.horizon, 1))
    original = mpc.plan
    calls = []

    def plan(*args, **kwargs):
        calls.append(kwargs.get("target_jerks"))
        if len(calls) == 2:
            raise RuntimeError("retry from measurement")
        return original(*args, **kwargs)

    monkeypatch.setattr(mpc, "plan", plan)
    assert manager.update(measured(), desired(0.), .005, preview=lambda t: (targets, targets)).success
    assert calls == [None]
    update = manager.update(measured(.1), desired(.1), .005,
                            preview=lambda t: (targets, targets, jerks))
    assert update.success and manager.continuity_fallbacks == 1
    assert len(calls) == 3
    for received in calls[1:]:
        np.testing.assert_array_equal(received, jerks)
    for extra in ((jerks[:-1],), (jerks*np.nan,), (jerks, jerks)):
        result = manager.update(measured(.2), desired(.2), .005, force=True,
                                preview=lambda t: (targets, targets, *extra))
        assert not result.success and "jerks" in result.detail
        assert manager.plan is None and len(calls) == 3


@pytest.mark.parametrize("gp,gv", [(0., .6), (.2, .05), (1., 0.), (1., 1.), (1.e-12, .2)])
def test_early_refresh_scales_feedback_and_restarts_deadline(gp, gv):
    manager = CoMReferenceManager(planner(), periodic_feedback=gp, periodic_velocity_feedback=gv,
                                  early_replan_error=.001, min_replan_period=.02)
    assert manager.update(measured(), desired(0.), .005).replanned

    def advance(stamp, dy):
        p, v, _ = manager.plan.sample(stamp)
        current = measured(stamp, np.r_[p+[0., dy], .95], np.r_[v+[.01, 0.], 0.])
        return manager.update(current, desired(stamp), .005)

    assert advance(.015, .002).reason == "reused"
    assert advance(.02, .0005).reason == "reused"
    p, v, a = manager.plan.sample(.025)
    update = advance(.025, .002)
    assert update.replanned and update.reason == "early"
    assert update.tracking_error == pytest.approx(.002)
    assert manager.early_replans == 1
    new_p, new_v, new_a = manager.plan.states[0]
    np.testing.assert_allclose(new_p, p+[0., .002*(1.-(1.-gp)**.25)], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(new_v, v+[.01*(1.-(1.-gv)**.25), 0.], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(new_a, a, atol=1.e-14, rtol=0.)
    assert advance(.1, .0005).reason == "reused"
    assert advance(.125, .002).reason == "periodic"
    assert manager.early_replans == 1
    manager.reset()
    assert manager.early_replans == 0


def test_early_refresh_never_delays_tracking_recovery_or_masks_divergence():
    manager = CoMReferenceManager(planner(), periodic_feedback=0., early_replan_error=.001,
                                  min_replan_period=.02)
    manager.update(measured(), desired(0.), .005)
    p, v, _ = manager.plan.sample(.005)
    now = measured(.005, np.r_[p+[.031, 0.], .95], np.r_[v, 0.])
    result = manager.update(now, desired(.005), .005)
    assert result.replanned and result.reason == "tracking_error"
    np.testing.assert_allclose(result.reference.position, now.position)
    p, v, _ = manager.plan.sample(.025)
    now = measured(.025, np.r_[p+[0., .029], .95], np.r_[v+[0., .02], 0.])
    result = manager.update(now, desired(.025), .005)
    assert result.replanned and result.reason == "early"
    np.testing.assert_allclose(result.reference.position, now.position)
    np.testing.assert_allclose(result.reference.velocity, now.velocity)


@pytest.mark.parametrize("threshold,period", [
    (None, .01), (.001, None), (.03, .01), (.001, .1), (0., .01), (.001, -.01),
    (True, .01), (.001, True), (np.nan, .01), (.001, np.inf), ([.001], .01),
])
def test_invalid_early_schedule(threshold, period):
    with pytest.raises(ValueError, match="early_replan_error|min_replan_period"):
        CoMReferenceManager(planner(), early_replan_error=threshold, min_replan_period=period)


def test_drift_trigger_uses_signed_change_since_acceptance_and_absolute_recovery():
    manager = CoMReferenceManager(planner(), periodic_feedback=0., early_replan_error=.001,
                                  min_replan_period=.01, early_replan_mode="drift")
    assert manager.update(measured(), desired(0.), .005).replanned

    def update(t, offset):
        p, v, _ = manager.plan.sample(t)
        state = measured(t, np.r_[p+[offset, 0.], .95], np.r_[v, 0.])
        return manager.update(state, desired(t), .005)

    assert update(.01, .002).reason == "early"
    steady = update(.02, .0021)
    assert steady.reason == "reused" and steady.tracking_error == pytest.approx(.0021)
    assert update(.03, .0028).reason == "reused"
    assert update(.04, .0032).reason == "early"
    assert update(.05, -.0032).reason == "early"
    assert update(.15, -.0032).reason == "periodic"
    assert update(.16, -.0032).reason == "reused"
    assert update(.165, -.031).reason == "tracking_error"
    manager.reset()
    assert manager.update(measured(), desired(0.), .005).replanned
    assert update(.01, 0.).reason == "reused"


@pytest.mark.parametrize("mode", [None, True, [], "unknown", "drift"])
def test_invalid_or_incomplete_drift_schedule(mode):
    with pytest.raises(ValueError, match="early_replan"):
        CoMReferenceManager(planner(), early_replan_mode=mode)


@pytest.mark.parametrize("dy", [0., -.001, .002, -.004, .006])
@pytest.mark.parametrize("gain", [.4, 1.])
@pytest.mark.parametrize("curve, power", [("linear", 1), ("quadratic", 2), ("smoothstep", None)])
def test_position_ramp_uses_largest_horizontal_error_and_caps_gain(dy, gain, curve, power):
    manager = CoMReferenceManager(planner(), periodic_feedback=gain,
                                  position_feedback_ramp=.004, position_feedback_curve=curve)
    assert manager.position_feedback_curve == curve
    assert manager.position_feedback_ramp == .004
    assert manager.update(measured(), desired(0.), .005).success
    p, v, a = manager.plan.sample(.1)
    residual = np.array([-.5*dy, dy])
    current = measured(.1, np.r_[p+residual, .95], np.r_[v+[.01, 0.], 0.])
    update = manager.update(current, desired(.1), .005)
    assert update.replanned and update.reason == "periodic" and update.success
    initial = manager.plan.states[0]
    u = min(1., abs(dy)/.004)
    fraction = gain*(3*u**2-2*u**3 if power is None else u**power)
    np.testing.assert_allclose(initial[0], p+fraction*residual, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(initial[1], v+[.01*gain, 0.], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(initial[2], a, atol=1.e-14, rtol=0.)


@pytest.mark.parametrize("curve, retained", [("linear", .8), ("quadratic", .9), ("smoothstep", .8)])
def test_position_ramp_scales_before_early_refresh_and_keeps_divergence_guard(curve, retained):
    manager = CoMReferenceManager(planner(), periodic_feedback=.4, periodic_velocity_feedback=0.,
                                  position_feedback_ramp=.004, position_feedback_curve=curve,
                                  early_replan_mode="drift",
                                  early_replan_error=.001, min_replan_period=.01)
    assert manager.update(measured(), desired(0.), .005).success
    p, v, _ = manager.plan.sample(.025)
    current = measured(.025, np.r_[p+[.002, 0.], .95], np.r_[v+[.01, 0.], 0.])
    update = manager.update(current, desired(.025), .005)
    assert update.reason == "early" and update.success
    np.testing.assert_allclose(manager.plan.states[0, 0], p+[.002*(1.-retained**.25), 0.],
                               atol=1.e-14, rtol=0.)
    np.testing.assert_array_equal(manager.plan.states[0, 1], v)
    sample = manager.plan.sample(.05)
    diverging = measured(.05, np.r_[sample[0]+[.002, 0.], .95], np.r_[sample[1]+[.4, 0.], 0.])
    assert manager._periodic_origin(diverging, sample, .25) is diverging


@pytest.mark.parametrize("invalid", [True, 0., -.01, .031, np.inf, np.nan, [.002], ".01"])
def test_position_ramp_requires_a_distance_within_tracking_tolerance(invalid):
    with pytest.raises(ValueError, match="position_feedback_ramp"):
        CoMReferenceManager(planner(), position_feedback_ramp=invalid)


@pytest.mark.parametrize("curve", [True, None, [], "cubic", ""])
def test_invalid_position_feedback_curve(curve):
    with pytest.raises(ValueError, match="position_feedback_curve"):
        CoMReferenceManager(planner(), position_feedback_ramp=.004, position_feedback_curve=curve)


@pytest.mark.parametrize("curve", ["quadratic", "smoothstep"])
def test_nonlinear_position_feedback_needs_ramp_and_linear_remains_default(curve):
    with pytest.raises(ValueError, match="position_feedback_ramp"):
        CoMReferenceManager(planner(), position_feedback_curve=curve)
    manager = CoMReferenceManager(planner(), position_feedback_ramp=.004)
    assert manager.position_feedback_curve == "linear"
