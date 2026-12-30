"""Cross-check the online estimate against dense Gaussian conditioning."""

import numpy as np
import pytest

from wholebodyx import DynamicsState, JointEncoderFilter


def sample(stamp, q, v):
    return DynamicsState(np.r_[stamp, 0., 0., 0., 0., 0., 1., q], np.r_[np.arange(6.), v], stamp)


@pytest.mark.parametrize("tau", [.001, .1, 10.])
def test_encoder_filter_matches_batch_conditioning_on_irregular_samples(tau):
    rng = np.random.default_rng(84615)
    times = np.cumsum(rng.uniform(.002, .012, size=20))
    v = rng.normal(size=(len(times), 4))
    q = rng.normal(size=v.shape)*.002
    sigma_q, sigma_v = .0001, .003
    estimator = JointEncoderFilter(position_sigma=sigma_q, velocity_sigma=sigma_v, correlation_time=tau)
    for i, stamp in enumerate(times):
        state = sample(stamp, q[i], v[i])
        result = estimator.update(state)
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
        gain = cov @ design.T
        posterior = gain @ np.linalg.solve(design @ gain+sigma_q**2*np.eye(i), q[1:i+1]-predicted)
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
