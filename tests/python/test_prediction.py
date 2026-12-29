"""Causal time-stamped joint forecasts and trajectory handoff."""

import numpy as np
import pytest

from wholebodyx import (FeedforwardJointMPC, JointLimits, JointTrajectory, KernelJointPredictor,
                        MPCReferenceManager, RobotState)


def test_irregular_times_match_direct_kernel_regression_and_discard_old_positions(monkeypatch):
    from wholebodyx import prediction

    calls = []
    original = prediction.cho_factor

    def factor(matrix):
        calls.append(matrix.shape)
        return original(matrix)

    monkeypatch.setattr(prediction, "cho_factor", factor)
    predictor = KernelJointPredictor(history_size=4, length_scale=.13, regularization=.003)
    stamps = np.array([1., 1.01, 1.025, 1.07, 1.09, 1.11])
    q = np.column_stack((np.sin(stamps), np.cos(2.*stamps)))
    buf = np.empty(2)
    path = None
    for t, value in zip(stamps, q):
        buf[:] = value
        current = predictor.observe(t, buf)
        assert path is None or current is path
        path = current
        buf.fill(1.e5)
    assert not calls
    times, positions = stamps[-4:], q[-4:]
    distance = times[:, None] - times
    gram = np.exp(-.5 * (distance / .13)**2) + .003*np.eye(4)
    for stamp in (stamps[-1], 1.15, 1.18, 1.3):
        weights = np.linalg.solve(gram, np.exp(-.5 * ((stamp - times)/.13)**2))
        expected = q[-1] + weights @ (positions - q[-1])
        sample = path.sample(stamp)
        np.testing.assert_allclose(sample, expected, atol=1e-12, rtol=0.)
        assert not sample.flags.writeable
    assert calls == [(4, 4)]
    assert predictor.observe(1.13, [0., 0.]) is path
    path.sample(1.14)
    assert calls == [(4, 4), (4, 4)]


def test_reset_starts_a_separate_segment_and_replans_immediately():
    limits = JointLimits([-1.], [1.], [2.], [5.])
    planner = FeedforwardJointMPC(limits, dt=.02, horizon=12)
    manager = MPCReferenceManager(planner, limits, replan_period=.1)
    predictor = KernelJointPredictor()
    first = predictor.observe(0., [0.])
    assert isinstance(first, JointTrajectory)
    assert manager.update(RobotState([0.], [0.]), first, .02).replanned
    same = predictor.observe(.02, [.002])
    update = manager.update(RobotState([0.], [0.], .02), same, .02)
    assert update.success and not update.replanned
    prior = first.sample(.1)
    predictor.reset()
    second = predictor.observe(.04, [-.2])
    assert second is not first
    np.testing.assert_array_equal(second.sample(.1), [-.2])
    np.testing.assert_array_equal(first.sample(.1), prior)
    changed = manager.update(RobotState([0.], [0.], .04), second, .02)
    assert changed.replanned and changed.reason == "goal_changed"
    assert changed.velocity[0] < 0.
    predictor.reset()
    np.testing.assert_array_equal(predictor.observe(0., [1., 2.]).sample(.1), [1., 2.])


def test_bad_observations_do_not_replace_the_latest_segment():
    predictor = KernelJointPredictor()
    path = predictor.observe(2., [.1])
    for t in (-1., 0., 2., np.inf, np.nan, True, 1j):
        with pytest.raises(ValueError):
            predictor.observe(t, [.3])
    for q in ([], [[.1]], [1., 2.], [1j], [np.inf], [np.nan]):
        with pytest.raises(ValueError):
            predictor.observe(3., q)
    with pytest.raises(ValueError, match="precedes"):
        path.sample(1.99)
    np.testing.assert_array_equal(path.sample(10.), [.1])
    assert predictor.observe(2.01, [.2]) is path


def test_hold_constant_and_return_to_latest_prior_at_large_times():
    hold = KernelJointPredictor(history_size=1)
    kernel = KernelJointPredictor()
    for i in range(24):
        t = 20. + .01*i
        np.testing.assert_array_equal(hold.observe(t, [float(i)]).sample(t+.1), [float(i)])
        path = kernel.observe(t, [3., .1*i])
        assert path.sample(t + .06)[0] == 3.
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(path.sample(1e308), [3., .1*23])


@pytest.mark.parametrize("options", [
    {"history_size": 0}, {"history_size": 1.5}, {"history_size": True},
    {"length_scale": 0.}, {"length_scale": np.inf}, {"length_scale": None},
    {"regularization": 1j}, {"regularization": False},
    {"regularization": 0.}, {"regularization": np.nan}, {"regularization": 1.e-30},
])
def test_predictor_rejects_invalid_configuration(options):
    with pytest.raises(ValueError):
        KernelJointPredictor(**options)
