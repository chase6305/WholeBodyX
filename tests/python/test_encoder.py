"""Cross-check the online estimate against dense Gaussian conditioning."""

import numpy as np
import pytest

from wholebodyx import DynamicsState, JointEncoderFilter


def sample(stamp, q, v):
    return DynamicsState(np.r_[stamp, 0., 0., 0., 0., 0., 1., q], np.r_[np.arange(6.), v], stamp)


@pytest.mark.parametrize("tau", [.001, .1, 10.])
@pytest.mark.parametrize("stride", [1, 4, 10])
def test_encoder_filter_matches_batch_conditioning_on_irregular_samples(tau, stride):
    rng = np.random.default_rng(84615)
    times = np.cumsum(rng.uniform(.002, .012, size=20))
    v = rng.normal(size=(len(times), 4))
    q = rng.normal(size=v.shape)*.002
    sigma_q, sigma_v = .0001, .003
    estimator = JointEncoderFilter(position_sigma=sigma_q, velocity_sigma=sigma_v, correlation_time=tau)
    for i, stamp in enumerate(times):
        state = sample(stamp, q[i], v[i])
        result = estimator.update(state, position_available=i % stride == 0)
        assert result.stamp == stamp
        np.testing.assert_array_equal(result.q[:7], state.q[:7])
        np.testing.assert_array_equal(result.v[:6], state.v[:6])
        if not i:
            assert result is state
            continue

        # Condition the initial position and the entire rate-error sequence
        # on all subsequent encoders in this prefix, without a Kalman update.
        t = times[:i+1]
        cov = np.zeros((i+2, i+2))
        cov[0, 0] = sigma_q**2
        cov[1:, 1:] = sigma_v**2*np.exp(-abs(t[:, None]-t)/tau)
        weights = np.zeros((i, i+1))
        half = np.tril(np.ones((i, i)))*np.diff(t)/2
        weights[:, :-1] += half
        weights[:, 1:] += half
        design = np.column_stack((np.ones(i), -weights))
        predicted = q[0]+weights @ v[:i+1]
        observed = design[stride-1::stride]
        gain = cov @ observed.T
        residual = q[stride:i+1:stride]-predicted[stride-1::stride]
        posterior = gain @ np.linalg.solve(observed @ gain+sigma_q**2*np.eye(len(observed)), residual)
        np.testing.assert_allclose(result.q[7:], predicted[-1]+design[-1] @ posterior, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(result.v[6:], v[i]-posterior[-1], atol=1.e-13, rtol=0.)


def test_encoder_rejected_updates_preserve_history_and_reset_starts_a_new_sequence():
    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    left, right = JointEncoderFilter(**settings), JointEncoderFilter(**settings)
    first = sample(.01, [1.], [0.])
    last = sample(.02, [1.], [.01])
    left.update(first)
    right.update(first)
    for invalid in (None, first, sample(0., [0.], [0.]), sample(.02, [], []),
                    sample(.02, [1., 1.], [0., 0.])):
        with pytest.raises(ValueError):
            left.update(invalid)
    a, b = left.update(last), right.update(last)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_array_equal(a.v, b.v)
    assert 0. < a.v[-1] < last.v[-1]
    left.reset()
    assert left.update(first) is first
    np.testing.assert_array_equal(left.update(last).v, b.v)
    for key in settings:
        for bad in (True, .0, -1., np.nan, np.inf, [1.], "1"):
            with pytest.raises(ValueError, match=key):
                JointEncoderFilter(**{**settings, key: bad})
    for extreme in (1.e-250, 1.e200):
        with pytest.raises(ValueError, match="variance"):
            JointEncoderFilter(**{**settings, "velocity_sigma": extreme})


def test_rate_only_prediction_is_causal_and_leaves_delayed_update_intact():
    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.07)
    estimator, control = JointEncoderFilter(**settings), JointEncoderFilter(**settings)
    times = np.array([.012, .015, .024])
    rates = np.array([[.003, -.01], [.005, -.02], [.02, .015]])
    first = sample(0., [0., 1.], [.002, -.001])
    second = sample(.01, [.00005, .99997], [.02, -.03])
    with pytest.raises(RuntimeError, match="synchronized"):
        estimator.predict_joints(times, rates)
    for model in (control, estimator):
        model.update(first)
        start = model.update(second)
    bias = second.v[6:]-start.v[6:]
    position, velocity = start.q[7:].copy(), start.v[6:]
    stamp = start.stamp
    for k, (t, raw) in enumerate(zip(times, rates)):
        bias *= np.exp(-(t-stamp)/settings["correlation_time"])
        position += .5*(t-stamp)*(velocity+raw-bias)
        velocity, stamp = raw-bias, t
        q, v = estimator.predict_joints(times[:k+1], rates[:k+1])
        np.testing.assert_allclose(q, position, atol=1.e-15, rtol=0.)
        np.testing.assert_allclose(v, velocity, atol=1.e-15, rtol=0.)
        q[:] = v[:] = 100.
    for t, r in (([], []), (times, rates[:2]), (times[::-1], rates), ([.01], rates[:1]),
                 (times, rates.astype(bool)), ([np.nan], rates[:1]), (times, rates*np.inf)):
        with pytest.raises(ValueError):
            estimator.predict_joints(t, r)
    delayed = sample(times[0], [.00008, .99995], rates[0])
    actual, expected = estimator.update(delayed), control.update(delayed)
    np.testing.assert_array_equal(actual.q, expected.q)
    np.testing.assert_array_equal(actual.v, expected.v)


@pytest.mark.parametrize("mode", ["held", "integrated", "predicted"])
def test_delayed_angles_do_not_leak_before_arrival(mode):
    from compare_contact_tube import _PositionDelay

    def driver():
        estimator = (JointEncoderFilter(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
                     if mode == "predicted" else None)
        return _PositionDelay(4, mode, estimator)

    first, other = driver(), driver()
    for i in range(8):
        stamp = i*.005
        q = [stamp**2, -stamp]
        v = [2*stamp, -1.]
        a = first.update(sample(stamp, q, v))
        b = other.update(sample(stamp, [q[0]+(.1 if i == 3 else 0.), q[1]], v))
        assert a.stamp == b.stamp == stamp
        assert a.q[0] == stamp
        if i < 7:
            np.testing.assert_array_equal(a.q, b.q)
            np.testing.assert_array_equal(a.v, b.v)
        else:
            assert abs(a.q[7]-b.q[7]) > 1.e-5
        if mode == "held":
            t = max(i-4, 0)*.005
            np.testing.assert_allclose(a.q[7:], [t*t, -t])
        else:
            np.testing.assert_allclose(a.q[7:], q, atol=1.e-14, rtol=0.)
            np.testing.assert_allclose(a.v[6:], v, atol=1.e-14, rtol=0.)


def test_innovation_limit_clips_each_joint_using_predicted_variance():
    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.08)
    limited = JointEncoderFilter(**settings, innovation_limit=4.)
    nominal = JointEncoderFilter(**settings)
    dt = .005
    rho = np.exp(-dt/settings["correlation_time"])
    # First step, independent initial position and velocity errors.
    bound = 4.*np.sqrt(2.*settings["position_sigma"]**2+
                       .5*dt**2*(1.+rho)*settings["velocity_sigma"]**2)
    initial = sample(0., np.zeros(3), np.zeros(3))
    for f in (limited, nominal):
        assert f.update(initial) is initial
    actual = limited.update(sample(dt, [.01, -.008, .0001], np.zeros(3)))
    expected = nominal.update(sample(dt, [bound, -bound, .0001], np.zeros(3)))
    np.testing.assert_allclose(actual.q, expected.q, atol=1.e-15, rtol=0.)
    np.testing.assert_allclose(actual.v, expected.v, atol=1.e-15, rtol=0.)
    assert nominal.clipped_innovations == 0 and limited.clipped_innovations == 2
    assert type(limited.clipped_innovations) is int
    limited.predict_joints([.01], [np.zeros(3)])
    assert limited.clipped_innovations == 2
    limited.reset()
    assert limited.clipped_innovations == 0
    for bad in (0., -1., np.inf, np.nan, [1.], True):
        with pytest.raises(ValueError, match="innovation_limit"):
            JointEncoderFilter(**settings, innovation_limit=bad)


def test_missing_angles_ignore_placeholders_and_require_synchronized_start():
    model = JointEncoderFilter(position_sigma=.0001, velocity_sigma=.003,
                               correlation_time=.1, innovation_limit=4.)
    start = sample(0., [0.], [1.])
    for flag in (False, 0, 1, None, "True"):
        with pytest.raises(ValueError):
            model.update(start, position_available=flag)
    model.update(start)
    for i in range(1, 6):
        estimate = model.update(sample(.01*i, [10.], [1.]), position_available=False)
        assert estimate.q[-1] == pytest.approx(.01*i)
        assert estimate.v[-1] == 1.
    assert model.clipped_innovations == 0
    model.update(sample(.06, [10.], [1.]))
    assert model.clipped_innovations == 1
    model.reset()
    with pytest.raises(ValueError, match="first sample"):
        model.update(start, position_available=False)


def test_buffered_fusion_matches_each_causal_prefix_with_loss_and_reordering():
    from wholebodyx import BufferedJointEncoderFilter

    rng = np.random.default_rng(23421)
    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.08, innovation_limit=3.)
    model = BufferedJointEncoderFilter(max_delay_steps=6, **settings)
    times = np.cumsum(rng.uniform(.002, .008, size=40))
    positions = rng.normal(0., .0001, (40, 4))
    positions[::7, 0] += .002
    positions[0, 0] = 0.
    samples = [sample(t, q, rng.normal(0., .003, 4)) for t, q in zip(times, positions)]
    delays = np.resize([0, 6, 0, 4, 2, 2, 9, 1], len(samples))
    for i, state in enumerate(samples):
        # Delay 9 denotes a dropped sample. Some ticks deliver three earlier positions.
        available = delays[i] == 0
        delayed = [(times[k], positions[k]) for k in reversed(range(i))
                   if k+delays[k] == i and delays[k] <= 6]
        current = state if available else sample(state.stamp, [20.]*4, state.v[6:])
        actual = model.update(current, position_available=available, delayed_positions=delayed)
        reference = JointEncoderFilter(**settings)
        for j in range(i+1):
            expected = reference.update(samples[j], position_available=delays[j] <= 6 and j+delays[j] <= i)
        np.testing.assert_array_equal(actual.q, expected.q)
        np.testing.assert_array_equal(actual.v, expected.v)
        assert model.clipped_innovations == reference.clipped_innovations


def test_buffer_rejects_invalid_packets_atomically_and_expires_history():
    from wholebodyx import BufferedJointEncoderFilter

    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    for bad in (0, -1, True, 3.5):
        with pytest.raises(ValueError, match="max_delay_steps"):
            BufferedJointEncoderFilter(max_delay_steps=bad, **settings)
    model = BufferedJointEncoderFilter(max_delay_steps=2, **settings)
    states = [sample(.005*i, [.001*i], [.2]) for i in range(6)]
    with pytest.raises(ValueError, match="first"):
        model.update(states[0], position_available=False)
    model.update(states[0])
    model.update(states[1], position_available=False)
    model.update(states[2])
    valid = (states[1].stamp, [.001])
    for bad in (valid, (0., [0.]), (.01, [.002]), (np.nan, [0.]), (.005, [np.inf]),
                (.005, [[.3]]), (.005, [1., 1.]), (.015, [.003])):
        with pytest.raises(ValueError):
            model.update(states[3], delayed_positions=[valid, bad])
    with pytest.raises(ValueError):
        model.update(states[2], delayed_positions=[valid])
    actual = model.update(states[3], delayed_positions=[valid])
    np.testing.assert_allclose(actual.q, states[3].q)
    with pytest.raises(ValueError, match="expired"):
        model.update(states[4], delayed_positions=[valid])
    model.reset()
    assert model.update(states[0]) is states[0]


def test_delayed_packet_angles_are_snapshotted_for_later_replay():
    from wholebodyx import BufferedJointEncoderFilter

    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    model = BufferedJointEncoderFilter(max_delay_steps=4, **settings)
    samples = [sample(.005*i, [.001*i], [.2]) for i in range(5)]
    model.update(samples[0])
    model.update(samples[1], position_available=False)
    model.update(samples[2], position_available=False)
    angles = np.array([.002])
    model.update(samples[3], delayed_positions=[(.01, angles)])
    angles.fill(12.)
    result = model.update(samples[4], delayed_positions=[(.005, [.001])])
    np.testing.assert_allclose(result.q, samples[4].q)


def test_packet_stream_discards_only_older_arrivals_and_does_not_peek():
    from contact_packets import PacketStream

    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    schedule = [0, 3, 1, 0, -1]
    streams = [PacketStream(schedule, discard_old=flag, **settings) for flag in (True, False)]
    for i in range(5):
        q = .01 if i == 1 else 0.
        estimates = [s.update(sample(.005*i, [q], [0.])) for s in streams]
        if i < 4:
            for estimate in estimates:
                assert estimate.q[-1] == 0.
    assert estimates[0].q[-1] == 0. and estimates[1].q[-1] > 0.
    assert [s.received for s in streams] == [4, 4]
    assert [s.discarded for s in streams] == [1, 0]


@pytest.mark.parametrize("ceiling", [.06, .075])
def test_reserve_ramp_uses_freshest_arrived_angle_and_recovers_gradually(ceiling):
    from contact_packets import AgeReserve, PacketStream

    stream = PacketStream([0, 3, 1]+[-1]*33+[0]*21, discard_old=False,
                          position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    reserve = AgeReserve(stream, ceiling=ceiling)
    ages, values = [], []
    for i in range(57):
        stream.update(sample(.005*i, [0.], [0.]))
        ages.append(stream.age_steps)
        values.append(reserve())
    # At step 4 an older packet arrives but the newest sample is still step 2.
    assert ages[:5] == [0, 1, 2, 1, 2]
    assert values[:13] == [.045]*13
    np.testing.assert_allclose(values[12:33], np.linspace(.045, ceiling, 21))
    assert values[32:36] == [ceiling]*4
    np.testing.assert_allclose(values[35:56], np.linspace(ceiling, .045, 21))
    assert reserve.peak_reserve == ceiling and reserve.active_ticks == 42


def test_tracking_schedule_uses_latest_sample_and_recovers_at_half_speed():
    from contact_packets import AgeTrackingRate, PacketStream

    stream = PacketStream([0]+[-1]*51+[0]*81, discard_old=False, position_sigma=.0001,
                          velocity_sigma=.003, correlation_time=.1)
    schedule = AgeTrackingRate(stream)
    rates = []
    for i in range(133):
        stream.update(sample(.005*i, [0.], [0.]))
        rates.append(schedule())
    assert rates[:11] == [48.]*11
    np.testing.assert_allclose(rates[10:51], np.linspace(48., 44., 41))
    np.testing.assert_allclose(rates[51:132], np.linspace(44., 48., 81))
    assert rates[-1] == 48. and schedule.minimum == 44.
    assert schedule.active_ticks == 120


@pytest.mark.parametrize("limit", [0, -1, True, [.01], np.nan, np.inf])
def test_rate_bias_limit_must_be_a_positive_finite_scalar(limit):
    from wholebodyx import BufferedJointEncoderFilter

    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1, bias_limit=limit)
    with pytest.raises(ValueError, match="bias_limit"):
        JointEncoderFilter(**settings)
    with pytest.raises(ValueError, match="bias_limit"):
        BufferedJointEncoderFilter(max_delay_steps=2, **settings)


def test_bounded_bias_propagates_and_late_packets_replace_clip_history():
    from wholebodyx import BufferedJointEncoderFilter

    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1, bias_limit=.009)
    direct = JointEncoderFilter(**settings)
    replay = BufferedJointEncoderFilter(max_delay_steps=2, **settings)
    initial = sample(0., [0., 0.], [0., 0.])
    spike = sample(.005, [.01, -.01], [0., 0.])
    current = sample(.01, [0., 0.], [.02, -.02])
    for estimator in (direct, replay):
        estimator.update(initial)
        assert estimator.clipped_biases == 0
    out = direct.update(spike)
    np.testing.assert_allclose(out.v[6:], [.009, -.009], atol=1.e-14)
    expected = direct.update(current, position_available=False)
    np.testing.assert_allclose(expected.v[6:]-current.v[6:], out.v[6:]*np.exp(-.005/.1))
    replay.update(spike, position_available=False)
    assert replay.clipped_biases == 0
    result = replay.update(current, position_available=False, delayed_positions=[(spike.stamp, spike.q[7:])])
    np.testing.assert_array_equal(expected.q, result.q)
    np.testing.assert_array_equal(expected.v, result.v)
    assert replay.clipped_biases == direct.clipped_biases == 2
    assert replay.clipped_innovations == direct.clipped_innovations == 0
    with pytest.raises(ValueError, match="duplicate"):
        replay.update(sample(.015, [0., 0.], [0., 0.]), delayed_positions=[(spike.stamp, spike.q[7:])])
    assert replay.clipped_biases == 2
    replay.reset()
    direct.reset()
    assert replay.clipped_biases == direct.clipped_biases == 0


def test_bias_cap_limits_rate_correction_after_a_spike_at_reacquisition():
    settings = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1, innovation_limit=4.)
    unbounded = JointEncoderFilter(**settings)
    bounded = JointEncoderFilter(**settings, bias_limit=.009)
    peaks = []
    for estimator in (unbounded, bounded):
        speeds = []
        for tick in range(200):
            q = .003 if tick == 161 else 0.
            state = sample(.005*tick, [q], [0.])
            result = estimator.update(state, position_available=tick == 0 or tick > 160)
            speeds.append(abs(result.v[-1]))
        peaks.append(max(speeds))
    assert peaks[0] > .018
    assert peaks[1] <= .009
    assert bounded.clipped_biases > 0


@pytest.mark.parametrize("cap", [0., -1., True, np.inf, np.nan, [1.]])
def test_innovation_cap_requires_positive_finite_radians(cap):
    from wholebodyx import BufferedJointEncoderFilter

    kw = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1, innovation_cap=cap)
    with pytest.raises(ValueError, match="innovation_cap"):
        JointEncoderFilter(**kw)
    with pytest.raises(ValueError, match="innovation_cap"):
        BufferedJointEncoderFilter(max_delay_steps=2, **kw)


@pytest.mark.parametrize("sigma_limit", [None, 4.])
def test_innovation_cap_during_reacquisition_and_late_replay(sigma_limit):
    from wholebodyx import BufferedJointEncoderFilter

    kw = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1,
              innovation_limit=sigma_limit)
    reference = JointEncoderFilter(**kw)
    capped = JointEncoderFilter(**kw, innovation_cap=.0006)
    replay = BufferedJointEncoderFilter(max_delay_steps=2, **kw, innovation_cap=.0006)
    for i in range(161):
        state = sample(.005*i, [0., 0.], [0., 0.])
        for f in (reference, capped, replay):
            f.update(state, position_available=i == 0)
    spike = sample(.805, [.003, -.003], [0., 0.])
    expected = reference.update(sample(.805, [.0006, -.0006], [0., 0.]))
    actual = capped.update(spike)
    assert reference.clipped_innovations == 0 and capped.clipped_innovations == 2
    np.testing.assert_array_equal(actual.q, expected.q)
    np.testing.assert_array_equal(actual.v, expected.v)
    replay.update(spike, position_available=False)
    current = sample(.81, [0., 0.], [0., 0.])
    direct = capped.update(current, position_available=False)
    later = replay.update(current, position_available=False, delayed_positions=[(spike.stamp, spike.q[7:])])
    np.testing.assert_array_equal(later.q, direct.q)
    np.testing.assert_array_equal(later.v, direct.v)
    assert replay.clipped_innovations == 2


def test_standard_deviation_limit_still_applies_below_absolute_cap():
    kw = dict(position_sigma=.0001, velocity_sigma=.003, correlation_time=.1, innovation_limit=2.)
    a, b = JointEncoderFilter(**kw), JointEncoderFilter(**kw, innovation_cap=.0006)
    for f in (a, b):
        f.update(sample(0., [0., 0.], [0., 0.]))
    spike = sample(.005, [.003, -.003], [0., 0.])
    x, y = a.update(spike), b.update(spike)
    np.testing.assert_array_equal(x.q, y.q)
    np.testing.assert_array_equal(x.v, y.v)
    assert b.clipped_innovations == a.clipped_innovations == 2


def test_late_reserve_ramp_follows_age_after_release_and_new_loss():
    from types import SimpleNamespace
    from contact_packets import AgeReserve

    stream = SimpleNamespace(age_steps=0)
    ramp = AgeReserve(stream, ceiling=.075, start_age=100, ramp_steps=25)
    values = []
    for age in [0, 100, 101, 124, 125, 160, 0, 1, 2, 123, 124, 125]+[0]*26:
        stream.age_steps = age
        values.append(ramp())
    np.testing.assert_allclose(values[:12], [.045, .045, .0462, .0738, .075, .075,
                                             .0738, .0726, .0714, .0726, .0738, .075])
    np.testing.assert_allclose(values[11:37], np.linspace(.075, .045, 26))
    assert values[-1] == .045 and ramp.peak_reserve == .075


@pytest.mark.parametrize("name, value", [
    ("start_age", -1), ("start_age", True), ("start_age", 10.),
    ("ramp_steps", 0), ("ramp_steps", False), ("ramp_steps", 1.5),
])
def test_reserve_timing_rejects_invalid_tick_counts(name, value):
    from contact_packets import AgeReserve

    with pytest.raises(ValueError, match=name):
        AgeReserve(None, **{name: value})
