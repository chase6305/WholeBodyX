"""Bounded latest-request MPC in a spawned process.

Only the relay thread touches IPC. submit/poll/cancel never wait for a solver,
pipe transfer or a held relay lock. Construction, wait_ready and close belong
outside the control cycle. Python scheduling still prevents hard-RT guarantees.
"""

from dataclasses import dataclass, replace
import hashlib
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
from threading import Condition, Event, Lock, Thread
from time import perf_counter
from typing import NamedTuple, TYPE_CHECKING

import numpy as np

from .backends import _PREVIEW_PLANNERS, _builtin_planner
from .mpc import (
    FrameTrajectory,
    JointPlan,
    JointTrajectory,
    PlanResult,
    _check_plan_acceptance,
    _JointGrid,
    _MPCSettings,
    _preview_positions,
    _time_window,
    _validated_joint_plan,
)
from .qp import QPResult, _immutable, _immutable_array_key
from .types import JointLimits, RobotState, _snapshot, positive

if TYPE_CHECKING:
    from .corridor import JointCorridor


_PEAK_BACKENDS = ("peak", "native-peak")


@dataclass(frozen=True)
class _PeakSettings(_JointGrid):
    disturbance: np.ndarray | float = 0.
    error_profile: np.ndarray | None = None
    error_limit: np.ndarray | None = None

    def __post_init__(self):
        from .corridor import _Viability
        from .minimax_mpc import _error_limit, _profile

        super().__post_init__()
        grid = _Viability(self, self.disturbance)
        shape = (self.horizon, self.limits.lower.size)
        object.__setattr__(self, "disturbance", grid.disturbance)
        object.__setattr__(self, "error_profile", _profile(self.error_profile, shape))
        object.__setattr__(self, "error_limit", _error_limit(self.error_limit, shape))


@dataclass(frozen=True)
class PlanningToken:
    generation: int
    sequence: int


@dataclass(frozen=True)
class PlanningReply:
    """Owner-side snapshots. Peak planners also return feedback windows.

    The reference managers sample only the nominal plan. Apply CorridorWBC
    at the actual measurement times to use a solved peak planner's bounds.
    """

    token: PlanningToken
    state: RobotState
    goal: np.ndarray
    outcome: PlanResult
    solve_ms: float
    error_bounds: np.ndarray | None = None
    corridor: "JointCorridor | None" = None


class _CompactPlan(NamedTuple):
    solver: QPResult
    positions: np.ndarray
    stamp: float
    dt: float
    velocity_shape: tuple[int, int]


class _PeakOutcome(NamedTuple):
    outcome: PlanResult | _CompactPlan
    error_bounds: np.ndarray


_LARGE_DECISION_BYTES = 256 * 1024


def _pack_outcome(outcome):
    """Encode the velocity only once when both arrays contain the same bits."""
    if not isinstance(outcome, PlanResult) or not isinstance(outcome.solver, QPResult):
        return outcome
    solver, plan = outcome.solver, outcome.plan
    if not solver.success or not isinstance(plan, JointPlan):
        return outcome
    decision = solver.x
    velocity = plan.velocities
    if (
        type(decision) is np.ndarray
        and type(velocity) is np.ndarray
        and decision.ndim == 1
        and velocity.ndim == 2
        and velocity.size
        and decision.dtype == velocity.dtype == np.dtype(float)
        and decision.size in (velocity.size, 2 * velocity.size)
        and np.array_equal(
            decision[-velocity.size:].reshape(velocity.shape).view(np.uint64),
            velocity.view(np.uint64),
        )
    ):
        if decision.nbytes >= _LARGE_DECISION_BYTES and decision.flags.c_contiguous:
            # With protocol 5 a contiguous read-only view can arrive backed
            # by bytes. The solver keeps its original array and flags.
            decision = decision.view()
            decision.setflags(write=False)
            solver = replace(solver, x=decision)
        return _CompactPlan(solver, plan.positions, plan.stamp, plan.dt, velocity.shape)
    return outcome


def _snapshot_solution(value):
    """Validate the decision and reuse large bytes-backed buffers."""
    if (
        type(value) is np.ndarray
        and not value.flags.writeable
        and value.flags.c_contiguous
        and value.flags.aligned
        and value.nbytes >= _LARGE_DECISION_BYTES
        and value.dtype == np.dtype(float)
        and value.ndim == 1
        and _immutable_array_key(value) is not None
    ):
        if not np.isfinite(value).all():
            raise ValueError("worker solution must be a finite 1-D array")
        return value.view()
    if np.iscomplexobj(value):
        raise ValueError("worker solution must be real-valued")
    return _snapshot(value, 1, "worker solution")


def _worker_preview(worker, state, goal):
    if worker.backend not in _PREVIEW_PLANNERS:
        raise ValueError("JointTrajectory requires a preview planner")
    current = worker.backend == "feedforward" and getattr(worker, "feedforward_gain", 1.) != 0.
    return _immutable(_preview_positions(
        state, goal, worker.dt, worker.horizon, include_current=current
    ))


def _worker_blocks(worker):
    from .preview_mpc import _block_lengths
    return _block_lengths(worker.horizon, getattr(worker, "block_lengths", None))


def _decision_size(worker, joints):
    if worker.backend == "blocked":
        return len(_worker_blocks(worker)) * joints
    return worker.horizon * joints * (2 if "sparse" in worker.backend else 1)


def _check_planner_decision(worker, plan, decision):
    """Check model-specific invariants even on a custom relay path."""
    backend = worker.backend
    if backend not in _PREVIEW_PLANNERS and backend != "reach":
        return
    velocities = plan.velocities
    blocks = decision.reshape(-1, velocities.shape[1])
    if backend == "blocked":
        blocks = np.repeat(blocks, _worker_blocks(worker), axis=0)
    if not np.array_equal(velocities, blocks):
        raise ValueError("worker returned inconsistent block velocities")
    if backend in ("stopping", "reach", "cem", "mppi", *_PEAK_BACKENDS) and np.any(velocities[-1] != 0.):
        raise ValueError("worker returned a nonzero terminal velocity")
    if backend in ("cem", "mppi") and getattr(worker, "rollout_cost", None) is not None:
        from .obstacles import ClearanceCost
        if isinstance(worker.rollout_cost, ClearanceCost):
            for obstacle in worker.rollout_cost.obstacles:
                if (obstacle.segment_clearance(plan.positions) < 0.).any():
                    raise ValueError("worker plan intersects a padded obstacle")


def _child_main(connection, backend, settings):
    try:
        factory = _builtin_planner(backend)
        planner = factory(**vars(settings))
        package = Path(__file__).resolve().parent
        import osqp
        import scipy

        info = dict(
            backend=backend,
            package=str(package),
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            osqp=osqp.__version__,
            source_sha256={
                str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in package.rglob("*.py")
            },
        )
        if backend.startswith("native"):
            import wholebodyx_native

            binary = Path(wholebodyx_native.__file__).resolve()
            info.update(
                native_file=str(binary),
                native_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            )
        connection.send(("ready", info))
        generation = None
        while True:
            message = connection.recv()
            if message == ("close",):
                break
            tag, token, q, v, stamp, goal = message
            if tag != "solve" or not isinstance(token, PlanningToken):
                raise ValueError("invalid planning request")
            if token.generation != generation:
                planner.reset()
                generation = token.generation
            started = perf_counter()
            try:
                state = RobotState(q, v, stamp)
                if goal.ndim == 2:
                    outcome = planner.solve_trajectory(state, goal)
                else:
                    outcome = planner.solve(state, goal)
            except (ValueError, RuntimeError) as exc:
                outcome = PlanResult(QPResult("error", detail=str(exc)[:1000]))
            solve_ms = (perf_counter() - started) * 1000
            packet = _pack_outcome(outcome)
            if backend in _PEAK_BACKENDS and outcome.plan is not None:
                # Only the per-joint radii need to cross the pipe. The
                # owner already knows the targets and disturbance bounds.
                packet = _PeakOutcome(packet, planner.error_bounds)
            message = ("result", token, packet, solve_ms)
            # Protocol 5 can serialize contiguous NumPy buffers with fewer
            # copies while keeping the reply in a single pipe message.
            connection.send_bytes(pickle.dumps(message, protocol=5))
    except (EOFError, BrokenPipeError, ConnectionError):
        pass
    except BaseException as exc:
        try:
            connection.send(("fatal", f"{type(exc).__name__}: {exc}"[:1000]))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class ProcessMPCWorker:
    """One control owner, one relay, one spawned built-in joint MPC planner.

    Storage is limited to one in-flight request, one replaceable pending request
    and one completed reply. A new submission supersedes older replies. cancel
    immediately fences all older generations without waiting for child work.

    As in the in-process planners, smooth takes slew_weight,
    blocked takes block_lengths, feedforward takes feedforward_gain and
    slew_weight. Peak planners take disturbance, error_profile and error_limit.
    Sampling planners support ClearanceCost with built-in
    BallObstacle geometry. Arbitrary callbacks stay in-process.
    Options are validated and copied before the process starts.
    """

    def __init__(
        self,
        limits,
        *,
        backend="sparse",
        horizon=30,
        dt=0.02,
        tracking_weight=10.0,
        control_weight=0.1,
        terminal_weight=30.0,
        **strategy,
    ):
        _builtin_planner(backend)
        if backend == "reach" or backend in _PEAK_BACKENDS:
            if (tracking_weight, control_weight, terminal_weight) != (10., .1, 30.):
                raise ValueError(f"{backend} does not use cost weights")
            settings = _JointGrid if backend == "reach" else _PeakSettings
            self._settings = settings(limits, horizon, dt, **strategy)
        else:
            settings = _MPCSettings
            if backend in ("cem", "mppi"):
                from .obstacles import ClearanceCost
                from .sampling_mpc import _CEMSettings, _MPPISettings
                settings = _CEMSettings if backend == "cem" else _MPPISettings
                cost = strategy.get("rollout_cost")
                if cost is not None:
                    if type(cost) is not ClearanceCost:
                        raise TypeError("process planner requires a built-in ClearanceCost")
                    strategy["rollout_cost"] = cost._snapshot()
            elif backend in _PREVIEW_PLANNERS:
                from .preview_mpc import _BlockedSettings, _FeedforwardSettings, _SmoothSettings
                settings = {"blocked": _BlockedSettings, "feedforward": _FeedforwardSettings,
                            "smooth": _SmoothSettings, "stopping": _MPCSettings}[backend]
            self._settings = settings(
                limits, horizon, dt, tracking_weight, control_weight, terminal_weight, **strategy
            )
        self._backend = backend
        self._generation = self._sequence = 0
        self._latest = self._outbox = self._reply = None
        self._closed = False
        self._shutdown_complete = False
        self._error = None
        self._info = None
        self._lock = Lock()
        self._request_available = Condition(self._lock)
        self._stop, self._ready = Event(), Event()
        self._counts = dict(
            submitted=0, coalesced=0, completed=0, discarded=0, max_solve_ms=0.0, mean_solve_ms=0.0
        )
        context = mp.get_context("spawn")
        self._connection, child = context.Pipe()
        self._process = context.Process(
            target=_child_main, args=(child, backend, self._settings), daemon=True
        )
        try:
            self._process.start()
        except BaseException:
            self._connection.close()
            child.close()
            raise
        child.close()
        self._pid = self._process.pid
        self._relay = Thread(target=self._relay_main, name="wholebodyx-mpc-relay", daemon=True)
        try:
            self._relay.start()
        except BaseException:
            self._closed = True
            self._process.terminate()
            self._process.join(1.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(1.0)
            self._connection.close()
            if not self._process.is_alive():
                self._process.close()
            raise

    @property
    def limits(self):
        limits = self._settings.limits
        return JointLimits(limits.lower, limits.upper, limits.velocity, limits.acceleration)

    def _matches_plan_limits(self, limits):
        """Check the limits used to validate replies before publishing them."""
        if type(limits) is not JointLimits:
            return False
        checked = self._settings.limits
        for name in ("lower", "upper", "velocity", "acceleration"):
            actual, expected = getattr(limits, name), getattr(checked, name)
            if actual is expected:
                continue
            if (
                type(actual) is not np.ndarray or expected is None
                or actual.dtype != expected.dtype or not np.array_equal(actual, expected)
            ):
                return False
        return True

    block_lengths = property(lambda self: getattr(self._settings, "block_lengths", None))
    feedforward_gain = property(lambda self: getattr(self._settings, "feedforward_gain", None))
    slew_weight = property(lambda self: getattr(self._settings, "slew_weight", None))
    samples = property(lambda self: getattr(self._settings, "samples", None))
    iterations = property(lambda self: getattr(self._settings, "iterations", None))
    knots = property(lambda self: getattr(self._settings, "knots", None))
    noise = property(lambda self: getattr(self._settings, "noise", None))
    seed = property(lambda self: getattr(self._settings, "seed", None))
    batch_size = property(lambda self: getattr(self._settings, "batch_size", None))
    elite_fraction = property(lambda self: getattr(self._settings, "elite_fraction", None))
    temperature = property(lambda self: getattr(self._settings, "temperature", None))
    rollout_cost = property(lambda self: getattr(self._settings, "rollout_cost", None))
    disturbance = property(lambda self: getattr(self._settings, "disturbance", None))
    error_profile = property(lambda self: getattr(self._settings, "error_profile", None))
    error_limit = property(lambda self: getattr(self._settings, "error_limit", None))
    horizon = property(lambda self: self._settings.horizon)
    backend = property(lambda self: self._backend)
    dt = property(lambda self: self._settings.dt)
    pid = property(lambda self: self._pid)
    error = property(lambda self: "planner worker is closed" if self._closed else self._error)
    ready = property(lambda self: self._ready.is_set() and self.error is None)

    @property
    def runtime_info(self):
        if self._info is None:
            return None
        return {**self._info, "source_sha256": dict(self._info["source_sha256"])}

    @property
    def statistics(self):
        # Advisory counters; reading them never waits for the relay lock.
        return {
            **self._counts,
            "generation": self._generation,
            "pid": self._pid,
            "ready": self.ready,
            "closed": self._closed,
        }

    def wait_ready(self, timeout=10.0):
        """Startup barrier for use before starting the control cycle."""
        if self.error is not None:
            raise RuntimeError(self.error)
        if not self._ready.wait(positive(timeout, "startup timeout")):
            raise TimeoutError("planner worker startup timed out")
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.runtime_info

    def submit(self, state, goal):
        """Return a token, or None if the relay slot is busy.

        Preview backends also accept a JointTrajectory or an array of N
        future positions, optionally preceded by the current target. The
        caller samples the trajectory before attempting the mailbox lock.
        """
        if self.error is not None:
            raise RuntimeError(self.error)
        self._settings.limits.check_state(state)
        state = RobotState(state.q, state.v, state.stamp)
        object.__setattr__(state, "q", _immutable(state.q))
        object.__setattr__(state, "v", _immutable(state.v))
        if isinstance(goal, FrameTrajectory):
            raise ValueError("FrameTrajectory requires a synchronous frame planner")
        if isinstance(goal, JointTrajectory) or np.ndim(goal) == 2:
            goal = _worker_preview(self, state, goal)
        else:
            if np.iscomplexobj(goal):
                raise ValueError("goal must be real-valued")
            goal = _snapshot(goal, 1, "goal")
            if goal.shape != state.q.shape:
                raise ValueError("goal and state dimensions differ")
            _time_window(state.stamp, self.dt, self.horizon)
        if not self._lock.acquire(blocking=False):
            return None
        try:
            self._sequence += 1
            token = PlanningToken(self._generation, self._sequence)
            if self._outbox is not None:
                self._counts["coalesced"] += 1
            self._outbox = (token, state, goal)
            self._latest = token
            self._reply = None
            self._counts["submitted"] += 1
            self._request_available.notify()
            return token
        finally:
            self._lock.release()

    def poll(self):
        """Take the latest completed reply without waiting on IPC or a lock."""
        if self.error is not None:
            return None
        if not self._lock.acquire(blocking=False):
            return None
        try:
            reply, self._reply = self._reply, None
            if (
                reply is not None
                and reply.token == self._latest
                and reply.token.generation == self._generation
            ):
                return reply
            return None
        finally:
            self._lock.release()

    def cancel(self):
        """Nonblocking generation fence, including on a closed worker."""
        self._generation += 1
        self._latest = None
        if self._lock.acquire(blocking=False):
            try:
                self._outbox = self._reply = None
                self._request_available.notify()
            finally:
                self._lock.release()

    def reset(self):
        if self.error is not None:
            raise RuntimeError(self.error)
        self.cancel()

    def _snapshot(self, outcome, state):
        if not isinstance(outcome, (PlanResult, _CompactPlan)) or not isinstance(outcome.solver, QPResult):
            raise ValueError("worker returned an invalid planning result")
        result = outcome.solver
        if not result.success:
            return PlanResult(
                QPResult(
                    result.status,
                    iterations=result.iterations,
                    violation=result.violation,
                    detail=result.detail,
                )
            )
        shape = (self.horizon, state.q.size)
        velocity_count = shape[0] * shape[1]
        size = _decision_size(self, state.q.size)
        x = _snapshot_solution(result.x)
        if x.shape != (size,):
            raise ValueError("worker returned an invalid solution shape or missing plan")
        if isinstance(outcome, _CompactPlan):
            if outcome.velocity_shape != shape:
                raise ValueError("worker returned a different planning model")
            velocities = x[-velocity_count:].reshape(shape)
            plan = JointPlan(outcome.positions, velocities, outcome.stamp, outcome.dt)
            _check_plan_acceptance(plan, state, self._settings.limits, self.dt)
        else:
            if outcome.plan is None:
                raise ValueError("worker returned an invalid solution shape or missing plan")
            plan = _validated_joint_plan(outcome.plan, state, self._settings.limits, self.dt)
        if plan.velocities.shape != shape or plan.dt != self.dt:
            raise ValueError("worker returned a different planning model")
        _check_planner_decision(self, plan, x)
        return PlanResult(
            QPResult("solved", x, result.iterations, result.violation, result.detail), plan
        )

    def _reply_snapshot(self, token, state, goal, packet, solve_ms):
        has_bounds = isinstance(packet, _PeakOutcome)
        result = self._snapshot(packet.outcome if has_bounds else packet, state)
        expects_bounds = self.backend in _PEAK_BACKENDS and result.plan is not None
        if has_bounds != expects_bounds:
            raise ValueError("worker returned an unexpected feedback model")
        if not has_bounds:
            return PlanningReply(token, state, goal, result, solve_ms)

        if self.backend == "native-peak":
            from .native import NativeJointCorridor as corridor_type
        else:
            from .corridor import JointCorridor as corridor_type

        if np.iscomplexobj(packet.error_bounds):
            raise ValueError("invalid worker error bounds")
        bounds = _snapshot(packet.error_bounds, 1, "worker error bounds")
        if bounds.shape != state.q.shape or (bounds < 0.).any():
            raise ValueError("invalid worker error bounds")
        target = goal[-self.horizon:] if goal.ndim == 2 else goal
        with np.errstate(over="raise", invalid="raise"):
            width = bounds*self.error_profile
            if self.error_limit is not None:
                width = np.minimum(width, self.error_limit)
            if (abs(result.plan.positions[1:]-target) > width+1e-7).any():
                raise ValueError("worker plan exceeds error bounds")
            corridor = corridor_type(self.limits, target-width, target+width, self.dt,
                                     stamp=state.stamp, disturbance=self.disturbance)
        lo, hi = corridor.velocity_bounds(state)
        velocity = result.plan.velocities[0]
        if ((velocity < lo-1e-7) | (velocity > hi+1e-7)).any():
            raise ValueError("worker plan starts outside feedback corridor")
        return PlanningReply(token, state, goal, result, solve_ms, bounds, corridor)

    def _relay_main(self):
        sent = None
        try:
            while not self._stop.is_set():
                waiting_for_child = sent is not None or self._info is None
                if self._connection.poll(0.001 if waiting_for_child else 0):
                    message = self._connection.recv()
                    if not isinstance(message, tuple) or not message:
                        raise ValueError("invalid planner worker message")
                    if message[0] == "ready" and len(message) == 2 and self._info is None:
                        self._info = message[1]
                        self._ready.set()
                    elif message[0] == "fatal" and len(message) == 2:
                        raise RuntimeError(str(message[1]))
                    elif message[0] == "result" and len(message) == 4 and sent is not None:
                        _, token, outcome, solve_ms = message
                        expected, state, goal = sent
                        if token != expected:
                            raise ValueError("planner worker reply token differs")
                        solve_ms = float(solve_ms)
                        if not np.isfinite(solve_ms) or solve_ms < 0:
                            raise ValueError("invalid planner worker duration")
                        reply = self._reply_snapshot(token, state, goal, outcome, solve_ms)
                        with self._lock:
                            self._counts["completed"] += 1
                            self._counts["max_solve_ms"] = max(
                                self._counts["max_solve_ms"], solve_ms
                            )
                            self._counts["mean_solve_ms"] += (
                                solve_ms - self._counts["mean_solve_ms"]
                            ) / self._counts["completed"]
                            if token == self._latest and token.generation == self._generation:
                                self._reply = reply
                            else:
                                self._counts["discarded"] += 1
                        # The mailbox now owns the accepted reply. Release
                        # the wire data and local references before idling.
                        del message, outcome, reply, state, goal
                        sent = None
                    else:
                        raise ValueError("unexpected planner worker message")
                if self._info is not None and sent is None:
                    with self._request_available:
                        if self._outbox is None and not self._stop.is_set():
                            # An idle relay wakes on submit. Poll the child's
                            # health periodically even without new requests.
                            self._request_available.wait(timeout=0.02)
                        request, self._outbox = self._outbox, None
                    if request is not None and not self._stop.is_set():
                        token, state, goal = request
                        if token == self._latest and token.generation == self._generation:
                            self._connection.send(
                                ("solve", token, state.q, state.v, state.stamp, goal)
                            )
                            sent = request
                        del request, state, goal
                if not self._process.is_alive():
                    raise RuntimeError("planner worker exited unexpectedly")
        except BaseException as exc:
            if not self._closed:
                self._error = f"{type(exc).__name__}: {exc}"[:1000]
                self._ready.set()

    def close(self, timeout=1.0):
        """Teardown outside the cycle; at most three timeout waits, idempotent."""
        timeout = positive(timeout, "close timeout")
        if self._shutdown_complete:
            return
        self._closed = True
        self._stop.set()
        self.cancel()
        # Termination also unblocks a relay receiving a partial IPC frame.
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(timeout)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout)
        self._relay.join(timeout)
        if self._process.is_alive() or self._relay.is_alive():
            raise RuntimeError(
                "planner worker or relay did not stop within close timeouts; retry close"
            )
        self._connection.close()
        self._process.close()
        self._shutdown_complete = True

    def __enter__(self):
        try:
            self.wait_ready()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *args):
        self.close()
