"""Joint MPC by cross-entropy search or path-integral rollouts."""

from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from .mpc import (JointPlan, PlanResult, _JointMPC, _MPCSettings, _joint_plan_violation,
                  _preview_positions, _time_window)
from .obstacles import ClearanceCost
from .qp import QPResult, _immutable, _real_qp_array
from .reach_mpc import ReachabilityJointMPC
from .types import _braking_speed


def _count(value, name, minimum=1):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name, limit=float("inf")):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not 0. < float(value) <= limit or not np.isfinite(float(value))):
        raise ValueError(f"invalid {name}")
    return float(value)


@dataclass(frozen=True)
class _SamplingSettings(_MPCSettings):
    samples: int = 96
    iterations: int = 4
    knots: int = 6
    noise: float = .5
    seed: int = 0
    batch_size: int = 128
    rollout_cost: Callable | None = field(default=None, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        for name, minimum in (("samples", 2), ("iterations", 1), ("knots", 1),
                              ("seed", 0), ("batch_size", 1)):
            object.__setattr__(self, name, _count(getattr(self, name), name, minimum))
        object.__setattr__(self, "noise", _real(self.noise, "noise"))
        object.__setattr__(self, "knots", min(self.knots, max(1, self.horizon - 1)))
        if self.rollout_cost is not None and not callable(self.rollout_cost):
            raise TypeError("rollout_cost must be callable")
        if (isinstance(self.rollout_cost, ClearanceCost)
                and self.rollout_cost.obstacles[0].joints != len(self.limits.lower)):
            raise ValueError("obstacle dimensions do not match joint limits")


@dataclass(frozen=True)
class _CEMSettings(_SamplingSettings):
    elite_fraction: float = .15

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "elite_fraction", _real(self.elite_fraction, "elite_fraction", 1.))


@dataclass(frozen=True)
class _MPPISettings(_SamplingSettings):
    temperature: float = 1.

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "temperature", _real(self.temperature, "temperature"))


class _SamplingMPC(_JointMPC):
    """Sample interpolated velocity corrections, always braking to rest.

    A rollout_cost(times, positions, velocities) callback receives immutable
    arrays of shape (N+1,), (B,N+1,J) and (B,N,J), in absolute seconds and
    model joint order. Return one additive cost per sample, or +inf to
    exclude a path. Each score must depend only on its own trajectory.
    Results are the best evaluated admissible plans, not global optima.
    """

    def __init__(self, settings):
        self._settings = settings
        self._cost = settings.rollout_cost
        self._reach = ReachabilityJointMPC(self.limits, self.horizon, self.dt)
        self._index = np.rint(np.linspace(0, max(0, self.horizon - 2), self.knots)).astype(int)
        self._basis = np.column_stack([np.interp(np.arange(self.horizon), self._index, e)
                                      for e in np.eye(self.knots)])
        self._weights = np.full((1, self.horizon, 1), self.tracking_weight)
        self._weights[:, -1] = self.terminal_weight
        self._slew = self._cap = self._factor = None
        if self.limits.acceleration is not None:
            self._slew = self.limits.acceleration * self.dt
            remaining = np.arange(self.horizon)[::-1, None]
            self._cap = np.minimum(self.limits.velocity, remaining * self._slew)
            # The quadratic root used by _braking_speed needs only a
            # multiply in the rollout loop when its coefficient is safe.
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                factor = 2. / (self._slew*self.dt)
                span = factor * (self.limits.upper - self.limits.lower)
            self._factor = factor if (factor > 0.).all() and np.isfinite(span).all() else None
        self.reset()

    samples = property(lambda self: self._settings.samples)
    iterations = property(lambda self: self._settings.iterations)
    noise = property(lambda self: self._settings.noise)
    seed = property(lambda self: self._settings.seed)
    knots = property(lambda self: self._settings.knots)
    batch_size = property(lambda self: self._settings.batch_size)
    last_costs = property(lambda self: self._costs)
    last_evaluations = property(lambda self: self._evaluations)

    def reset(self):
        self._last_plan = None
        self._costs = ()
        self._evaluations = 0
        self._rng = np.random.default_rng(self.seed)

    def solve(self, state, goal):
        self.limits.check_state(state)
        _time_window(state.stamp, self.dt, self.horizon)
        goal = _real_qp_array(goal, 1, "goal")
        if goal.shape != state.q.shape:
            raise ValueError("goal and state dimensions differ")
        return self._solve(state, np.broadcast_to(goal, (self.horizon, goal.size)))

    def solve_trajectory(self, state, targets):
        self.limits.check_state(state)
        targets = _preview_positions(state, targets, self.dt, self.horizon, include_current=False)
        return self._solve(state, targets[-self.horizon:])

    def _stop_speed(self, distance):
        if self._factor is None:
            return _braking_speed(distance, self.limits.acceleration, self.dt)
        distance = np.maximum(0., distance)
        count = np.maximum(1., np.ceil(np.sqrt(distance*self._factor + .25) - .5))
        return (distance/count)/self.dt + .5*(count-1.)*self._slew

    def _rollout(self, state, desired, suffix=None):
        # Keep one contiguous batch for the recursion at each knot.
        lim, dt = self.limits, self.dt
        v = desired.transpose(1, 0, 2).copy(order="C")
        q = np.empty((self.horizon + 1, len(desired), len(state.q)))
        q[0] = state.q
        v[-1] = 0.
        if self._slew is None:
            np.clip(v, -lim.velocity, lim.velocity, out=v)
        else:
            np.clip(v, -self._cap[:, None, :], self._cap[:, None, :], out=v)
        # At step k the cap leaves N-1-k decrements to reach rest.
        # Clip to today's slew and the exact discrete stopping distance
        # in the proposed direction. Keep the terminal zero exact.
        for k in range(self.horizon - 1):
            u = v[k]
            if suffix is not None:
                starts, goal = suffix
                # Sorted prefix lengths let one contiguous slice switch
                # to braking feedback at this step.
                end = starts.searchsorted(k, side="right")
                if end:
                    d = goal - q[k, :end]
                    if self._slew is None:
                        u[:end] = np.clip(d/dt, -lim.velocity, lim.velocity)
                    else:
                        approach = np.copysign(self._stop_speed(np.abs(d)), d)
                        u[:end] = np.clip(approach, -self._cap[k], self._cap[k])
            if k == 0:
                lo, hi = lim.velocity_bounds(state, dt)
                np.clip(u, lo, hi, out=u)
            elif self._slew is None:
                np.clip(u, (lim.lower - q[k])/dt, (lim.upper - q[k])/dt, out=u)
            else:
                np.clip(u, v[k-1] - self._slew, v[k-1] + self._slew, out=u)
                distance = np.where(u > 0., lim.upper - q[k], q[k] - lim.lower)
                bound = self._stop_speed(distance)
                np.clip(u, -bound, bound, out=u)
            q[k+1] = q[k] + dt*u
        q[-1] = q[-2]
        return q.swapaxes(0, 1), v.swapaxes(0, 1)

    def _evaluate(self, state, targets, times, desired, suffix):
        q, v = self._rollout(state, desired, suffix)
        value = (np.sum(self._weights*(q[:, 1:] - targets)**2, axis=(1, 2))
                 + self.control_weight*np.sum(v**2, axis=(1, 2)))
        if self._cost is not None:
            extra = np.asarray(self._cost(times, _immutable(q), _immutable(v)))
            if (extra.shape != value.shape or extra.dtype.kind not in "iuf"
                    or np.isnan(extra).any() or np.isneginf(extra).any()):
                raise ValueError("rollout_cost must return one real cost or +inf per rollout")
            value += extra
        return value, q, v

    def _solve(self, state, targets):
        self._costs, self._evaluations = (), 0
        # This exact reachability check also provides a useful proposal.
        # An empty sampled feasible set alone does not prove infeasibility.
        seed = self._reach.solve(state, targets[0])
        if seed.plan is None:
            return seed
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                return self._search(state, targets, seed.plan.velocities)
        except (FloatingPointError, OverflowError):
            return PlanResult(QPResult("error", detail="nonfinite sampling calculation"))

    def _search(self, state, targets, initial):
        dt, speed = self.dt, self.limits.velocity
        times = _immutable(state.stamp + dt*np.arange(self.horizon + 1))
        # Approach the first target and superimpose later reference
        # secants. The samples perturb this proposal in units of vmax.
        base = initial.copy()
        base[1:] += np.diff(targets, axis=0) / dt
        np.clip(base, -speed, speed, out=base)
        warm = None
        if self._last_plan is not None and state.stamp < self._last_plan.valid_until:
            warm = self._warm_velocities(state)
        seed = [base, np.zeros_like(base)]
        if self._slew is not None and self._cost is not None:
            # A proportional stop can follow a different line than
            # independently braking each joint at its own limit.
            steps = max(1., np.ceil(np.max(np.abs(state.v)/self._slew)))
            seed.append(np.maximum(0., 1. - np.arange(1, self.horizon+1)[:, None]/steps)*state.v)
        mean = np.zeros((self.knots, len(speed)))
        if warm is not None:
            seed.append(warm)
            mean = (warm[self._index] - base[self._index]) / speed

        best = np.inf
        winner = None
        history = []

        def evaluate(batch, suffix=None):
            nonlocal best, winner
            value, q, v = self._evaluate(state, targets, times, batch, suffix)
            self._evaluations += len(batch)
            i = np.argmin(value)
            if value[i] < best:
                best = float(value[i])
                winner = q[i].copy(), v[i].copy()
            return value

        for i in range(0, len(seed), self.batch_size):
            evaluate(np.stack(seed[i:i+self.batch_size]))
        history.append(best)
        std = self.noise
        prior_mean = False
        for _ in range(self.iterations):
            params = mean + self._rng.standard_normal((self.samples, *mean.shape))*std
            # Batch the previous mean with the next generation. Evaluate
            # it like any path but exclude it from the random sample.
            if prior_mean:
                params = np.concatenate((mean[None], params))
            costs = np.empty(len(params))
            for i in range(0, len(params), self.batch_size):
                section = slice(i, i + self.batch_size)
                costs[section] = evaluate(base + (self._basis @ params[section])*speed)
            if prior_mean:
                history[-1] = min(history[-1], float(costs[0]))
                params, costs = params[1:], costs[1:]
            good = np.isfinite(costs)
            prior_mean = good.any()
            if prior_mean:
                mean, std = self._update(mean, std, params[good], costs[good])
            history.append(best)
        if prior_mean:
            evaluate((base + (self._basis @ mean)*speed)[None])
            history[-1] = best
        if winner is not None and self.horizon > 1 and np.all(targets == targets[0]):
            # Keep the sampled detour, then try switching to direct braking
            # at different knots. Score each complete path again, including
            # user costs. Bound this pass by one generation of samples.
            velocity = winner[1]
            goal = np.clip(targets[0], self.limits.lower, self.limits.upper)
            count = min(self.samples, self.horizon - 1)
            starts = np.linspace(0, self.horizon - 2, count, dtype=int)
            for i in range(0, count, self.batch_size):
                prefix = starts[i:i+self.batch_size]
                batch = np.broadcast_to(velocity, (len(prefix), *velocity.shape))
                evaluate(batch, (prefix, goal))
            history[-1] = best
        self._costs = tuple(history)
        if winner is None:
            return PlanResult(QPResult("iteration_limit", iterations=self.iterations,
                                       detail="no acceptable sampled trajectory"))
        q, v = winner
        violation = _joint_plan_violation(self.limits, q, v, state.v, dt)
        if violation > 1e-6:
            return PlanResult(QPResult("error", iterations=self.iterations, violation=violation,
                                       detail="sampled plan violates joint limits"))
        self._last_plan = JointPlan(q, v, state.stamp, dt)
        result = QPResult("solved", _immutable(v.ravel()), self.iterations, violation, self._detail)
        return PlanResult(result, self._last_plan)


class CrossEntropyMPC(_SamplingMPC):
    """Fit a diagonal Gaussian to low-cost feasible velocity perturbations.

    noise is the initial standard deviation as a fraction of joint speed.
    elite_fraction selects the retained fraction, with a minimum of two
    when available. A rollout_cost callback may reject paths with +inf.
    """

    _detail = "cross-entropy search"

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., *, samples=96, iterations=4, knots=6, noise=.5, seed=0,
                 batch_size=128, elite_fraction=.15, rollout_cost=None):
        super().__init__(_CEMSettings(limits, horizon, dt, tracking_weight, control_weight,
                                     terminal_weight, samples, iterations, knots, noise, seed,
                                     batch_size, elite_fraction, rollout_cost=rollout_cost))

    elite_fraction = property(lambda self: self._settings.elite_fraction)

    def _update(self, mean, std, params, costs):
        count = max(2, int(np.ceil(self.samples * self.elite_fraction)))
        elite = params[np.argsort(costs, kind="stable")[:count]]
        return elite.mean(axis=0), np.maximum(elite.std(axis=0), .05*self.noise)


class PathIntegralMPC(_SamplingMPC):
    """Path-integral sampling over interpolated Gaussian velocity knots.

    temperature controls the weighting of finite costs. Apply the Gaussian
    likelihood ratio in knot space before projection to actuator bounds.
    A rollout_cost callback may reject paths with +inf.
    """

    _detail = "path-integral search"

    def __init__(self, limits, horizon=15, dt=.1, tracking_weight=10., control_weight=.1,
                 terminal_weight=30., *, samples=96, iterations=4, knots=6, noise=.5, seed=0,
                 batch_size=128, temperature=1., rollout_cost=None):
        super().__init__(_MPPISettings(limits, horizon, dt, tracking_weight, control_weight,
                                      terminal_weight, samples, iterations, knots, noise, seed,
                                      batch_size, temperature, rollout_cost=rollout_cost))

    temperature = property(lambda self: self._settings.temperature)

    def _update(self, mean, std, params, costs):
        # Gaussian log likelihood ratio, up to a common additive constant.
        bias = np.sum(((params - mean)/std)*(mean/std), axis=(1, 2))
        log = -(costs - np.min(costs))/self.temperature - bias
        weights = np.exp(log - np.max(log))
        return np.einsum("s,sij->ij", weights/weights.sum(), params), std
