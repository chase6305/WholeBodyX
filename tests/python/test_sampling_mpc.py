"""Independent scoring, projection and distribution checks for sampled plans."""

import numpy as np
import pytest

from wholebodyx import (
    BallObstacle, ClearanceCost, CrossEntropyMPC, JointLimits, JointTrajectory,
    PathIntegralMPC, RobotState,
)


METHODS = (CrossEntropyMPC, PathIntegralMPC)
LIMITS = JointLimits([-1., -.72], [1., .72], [1.1, 1.1], [3., 3.])
START = RobotState([-.7, 0.], [0., 0.], 4.)
GOAL = np.array([.7, 0.])


@pytest.mark.parametrize("method", METHODS)
def test_best_evaluated_feasible_path_is_retained_across_batches(method):
    observed = []
    obstacle = BallObstacle([0., 0.], .23, padding=.03)
    objective = ClearanceCost([obstacle], buffer=.04, weight=400.)

    def score(times, q, v):
        for item in (times, q, v):
            with pytest.raises(ValueError):
                item.setflags(write=True)
        np.testing.assert_allclose(times, START.stamp + .1*np.arange(29))
        assert q.shape == (len(v), 29, 2) and v.shape[1:] == (28, 2)
        assert len(q) <= 37
        np.testing.assert_allclose(q[:, 0], np.broadcast_to(START.q, (len(q), 2)))
        np.testing.assert_allclose(np.diff(q, axis=1), v*.1, atol=1e-14)
        assert np.all(v[:, -1] == 0.)
        assert np.max(abs(v)) <= 1.1 + 1e-10
        assert np.max(abs(np.diff(v, axis=1, prepend=0.))) <= .3 + 1e-10
        assert np.all(q <= LIMITS.upper + 1e-10) and np.all(q >= LIMITS.lower - 1e-10)
        extra = objective(times, q, v)
        total = (5.*np.sum((q[:, 1:-1] - GOAL)**2, axis=(1, 2))
                 + 45.*np.sum((q[:, -1] - GOAL)**2, axis=1)
                 + .05*np.sum(v**2, axis=(1, 2)) + extra)
        observed.extend(zip(total, v))
        return extra

    planner = method(LIMITS, horizon=28, dt=.1, samples=128, iterations=4, batch_size=37,
                     knots=7, noise=.55, tracking_weight=5., control_weight=.05,
                     terminal_weight=45., rollout_cost=score)
    result = planner.solve(START, GOAL)
    assert result.plan is not None and result.solver.iterations == 4
    assert len(observed) == planner.last_evaluations
    cost, best = min(observed, key=lambda item: item[0])
    assert np.isfinite(cost) and any(np.isinf(c) for c, _ in observed)
    assert planner.last_costs[-1] == pytest.approx(cost)
    assert len(planner.last_costs) == 5
    assert np.all(np.diff(planner.last_costs) <= 0.)
    assert cost < .6*planner.last_costs[0]
    np.testing.assert_array_equal(result.plan.velocities, best)
    np.testing.assert_array_equal(result.solver.x, best.ravel())
    assert np.min(obstacle.segment_clearance(result.plan.positions)) >= 0.
    np.testing.assert_allclose(result.plan.positions[-1], GOAL, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("acceleration", [None, LIMITS.acceleration])
def test_preview_seed_reset_and_batch_size(method, acceleration):
    limits = JointLimits(LIMITS.lower, LIMITS.upper, LIMITS.velocity, acceleration)
    visits = []

    def reference(t):
        visits.append(t)
        return [.2*np.cos(t), .1*np.sin(t)]

    options = dict(horizon=12, dt=.08, samples=19, iterations=3, seed=981)
    p = method(limits, batch_size=7, **options)
    path = JointTrajectory(reference)
    result = p.solve_trajectory(START, path)
    np.testing.assert_allclose(visits, START.stamp + .08*np.arange(1, 13))
    knots = np.stack([reference(t) for t in visits.copy()])
    for batch in (1, 18, 64):
        planner = method(limits, batch_size=batch, **options)
        other = planner.solve_trajectory(START, knots)
        np.testing.assert_allclose(other.plan.velocities, result.plan.velocities, atol=1e-11)
        np.testing.assert_allclose(planner.last_costs, p.last_costs, atol=1e-11)
    best = p.last_costs[-1]
    p.solve_trajectory(START, knots)
    assert p.last_costs[-1] <= best + 1e-10
    p.reset()
    assert p.last_evaluations == 0 and not p.last_costs
    again = p.solve_trajectory(START, np.vstack(([0., 0.], knots)))
    np.testing.assert_array_equal(result.plan.velocities, again.plan.velocities)


def test_path_integral_uses_proposal_likelihood_and_stable_exponents():
    planner = PathIntegralMPC(LIMITS, noise=.7, temperature=.6)
    mean = np.array([[.3, -.5], [.2, .5]])
    params = np.array([mean, mean + .1, -.7*mean, -mean])
    scores = np.array([8000., 8001., 8000.5, 8000.3])
    actual, std = planner._update(mean, planner.noise, params, scores)
    # Ratio of the density around zero to that around the proposed mean.
    norm = lambda x: np.sum(x*x, axis=(1, 2))
    ratio = np.exp((norm(params - mean) - norm(params))/(2*planner.noise**2))
    weights = np.exp(-(scores - scores.min())/planner.temperature)*ratio
    np.testing.assert_allclose(actual, np.average(params, weights=weights, axis=0))
    assert std == planner.noise


def test_elite_update_uses_low_cost_samples_and_retains_exploration():
    p = CrossEntropyMPC(LIMITS, samples=4, elite_fraction=.5, noise=.4)
    draws = np.array([[[0., 1.]], [[-1., 0.]], [[0., -2.]], [[1., 0.]]])
    mean, std = p._update(None, None, draws, np.array([2., 4., 1., 5.]))
    np.testing.assert_allclose(mean, [[0., -.5]])
    np.testing.assert_allclose(std, [[.02, 1.5]])


@pytest.mark.parametrize("method", METHODS)
def test_projection_matches_independent_one_step_boxes_and_rest(method):
    rng = np.random.default_rng(4871)
    for horizon in (1, 2, 8, 25):
        limits = JointLimits([-1., -.5, -.9], [.45, 1., .3], [1., 2., 3.], [2., 5., 6.])
        state = RobotState([.435, -.48, .26], [.12, -.22, .28])
        p = method(limits, horizon=horizon, dt=.08)
        inputs = rng.normal(0., 5., (10, horizon, 3))
        q, v = p._rollout(state, inputs)
        for positions, velocities, candidates in zip(q, v, inputs):
            current = state
            for k, (u, desired) in enumerate(zip(velocities, candidates)):
                lo, hi = limits.velocity_bounds(current, p.dt)
                cap = (horizon - k - 1)*p.dt*limits.acceleration
                expected = np.clip(desired, np.maximum(lo, -cap), np.minimum(hi, cap))
                np.testing.assert_allclose(u, expected, atol=1e-11)
                current = RobotState(current.q + p.dt*u, u)
                np.testing.assert_allclose(positions[k+1], current.q, atol=1e-12)
            assert (velocities[-1] == 0.).all()


@pytest.mark.parametrize("method", METHODS)
def test_sampling_failure_is_distinct_from_unreachable_rest(method):
    def reject(times, positions, velocities):
        return np.full(len(positions), np.inf)

    p = method(LIMITS, horizon=2, samples=5, rollout_cost=reject)
    result = p.solve(START, GOAL)
    assert result.solver.status == "iteration_limit" and result.plan is None
    assert p.last_evaluations >= p.samples*p.iterations
    assert all(np.isinf(p.last_costs))
    moving = RobotState(START.q, [1., 0.])
    result = p.solve(moving, GOAL)
    assert result.solver.status == "infeasible" and result.plan is None
    assert p.last_evaluations == 0 and not p.last_costs


@pytest.mark.parametrize("bad", [None, 1., [1j], [-np.inf], [np.nan], [[1.]]])
def test_invalid_rollout_cost_never_becomes_a_plan(bad):
    planner = CrossEntropyMPC(LIMITS, batch_size=1, rollout_cost=lambda *args: bad)
    with pytest.raises(ValueError, match="rollout_cost"):
        planner.solve(START, GOAL)


@pytest.mark.parametrize("kwargs", [
    {"samples": 1}, {"samples": 7.}, {"knots": -1}, {"iterations": True},
    {"seed": -1}, {"batch_size": 0}, {"noise": np.inf}, {"noise": False},
])
def test_invalid_sampler_options(kwargs):
    with pytest.raises(ValueError):
        PathIntegralMPC(LIMITS, **kwargs)


def test_invalid_method_specific_options_and_goal_shape():
    with pytest.raises(ValueError):
        CrossEntropyMPC(LIMITS, elite_fraction=1.1)
    with pytest.raises(ValueError):
        PathIntegralMPC(LIMITS, temperature=0.)
    with pytest.raises(TypeError):
        PathIntegralMPC(LIMITS, rollout_cost=2.)
    with pytest.raises(ValueError):
        PathIntegralMPC(LIMITS).solve(START, [1.])
    with pytest.raises(ValueError):
        CrossEntropyMPC(LIMITS).solve_trajectory(START, np.zeros((16, 2), dtype=complex))
