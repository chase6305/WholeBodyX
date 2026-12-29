"""Real spawned planners, bounded mailboxes and process lifetime."""

from dataclasses import replace
import multiprocessing as mp
import os
from pathlib import Path
import pickle
from threading import Condition, Event
import time
from weakref import ref

import numpy as np
import pytest

from wholebodyx import (AsyncMPCReferenceManager, BackendRegistry, BallObstacle, ClearanceCost,
                        FrameTrajectory, JointLimits, JointPlan, JointTrajectory,
                        ProcessMPCWorker, RobotState)


def limits(n=3):
    return JointLimits([-1.] * n, [1.] * n, [.8] * n, [2.] * n)


def receive(worker, timeout=10.):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if worker.error:
            raise RuntimeError(worker.error)
        reply = worker.poll()
        if reply is not None:
            return reply
        time.sleep(.005)
    raise TimeoutError("test did not receive a planning reply")


@pytest.mark.parametrize("backend", [
    "python", "sparse", "native", "native-sparse", "smooth", "blocked", "stopping", "feedforward",
    "cem", "mppi", "reach", "peak", "native-peak",
])
def test_spawned_backend_returns_validated_current_request_and_closes(backend):
    if backend.startswith("native"):
        pytest.importorskip("wholebodyx_native")
    worker = ProcessMPCWorker(limits(), backend=backend, horizon=10)
    pid = worker.pid
    with worker:
        assert pid != os.getpid() and Path(f"/proc/{pid}").exists()
        info = worker.runtime_info
        assert info["backend"] == backend and "process_mpc.py" in info["source_sha256"]
        info["source_sha256"].clear()
        assert worker.runtime_info["source_sha256"]
        goal = np.full(3, .3)
        token = worker.submit(RobotState(np.zeros(3), np.zeros(3), 4.), goal)
        goal[:] = -.8
        reply = receive(worker)
        assert reply.token == token and reply.state.stamp == 4.
        np.testing.assert_array_equal(reply.goal, [.3] * 3)
        assert reply.outcome.solver.success and reply.outcome.plan.stamp == 4.
        assert reply.solve_ms >= 0 and worker.poll() is None
        velocities = reply.outcome.plan.velocities
        decision = reply.outcome.solver.x
        if backend == "blocked":
            assert decision.size == 6 * 3
            expected = np.repeat(decision.reshape(-1, 3), (1, 1, 1, 3, 3, 1), axis=0)
            bad = replace(reply.outcome, solver=replace(reply.outcome.solver, x=-decision))
            with pytest.raises(ValueError, match="inconsistent block"):
                worker._snapshot(bad, reply.state)
        else:
            expected = decision[-velocities.size:].reshape(velocities.shape)
        if backend in ("stopping", "reach", "cem", "mppi", "peak", "native-peak"):
            np.testing.assert_array_equal(velocities[-1], np.zeros(3))
        if backend in ("peak", "native-peak"):
            assert reply.corridor.stamp == reply.state.stamp
            np.testing.assert_allclose(reply.corridor.lower, reply.goal[None, :] -
                                       worker.error_profile*reply.error_bounds)
        else:
            assert reply.corridor is reply.error_bounds is None
        np.testing.assert_array_equal(velocities.view(np.uint64), expected.view(np.uint64))
        for value in (reply.state.q, reply.state.v, reply.goal, reply.outcome.solver.x):
            with pytest.raises(ValueError):
                value.setflags(write=True)
        assert worker.statistics["completed"] == 1
    assert not Path(f"/proc/{pid}").exists() and not worker._relay.is_alive()
    worker.close()
    worker.cancel()
    assert worker.error
    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(RobotState([0.] * 3, [0.] * 3), [0.] * 3)


def test_latest_request_and_generation_fence_discard_old_work():
    with ProcessMPCWorker(limits(), horizon=10) as worker:
        state = RobotState([0.] * 3, [0.] * 3)
        for k in range(50):
            token = worker.submit(state, [.001 * k] * 3)
            if token is not None:
                latest = token
        reply = receive(worker)
        assert reply.token == latest
        worker.cancel()
        assert worker.poll() is None
        next_token = worker.submit(state, [-.2] * 3)
        reply = receive(worker)
        assert reply.token == next_token and next_token.generation > latest.generation
        np.testing.assert_array_equal(reply.goal, [-.2] * 3)
        assert worker.statistics["submitted"] > 1


def test_submit_poll_cancel_never_wait_on_held_relay_lock():
    with ProcessMPCWorker(limits()) as worker:
        with worker._lock:
            started = time.monotonic()
            assert worker.submit(RobotState([0.] * 3, [0.] * 3), [.2] * 3) is None
            assert worker.poll() is None
            worker.cancel()
            assert time.monotonic() - started < .1
        token = worker.submit(RobotState([0.] * 3, [0.] * 3), [.2] * 3)
        assert receive(worker).token == token


def test_submission_notifies_an_idle_relay(monkeypatch):
    from wholebodyx import process_mpc

    waiting = Event()

    class SlowHealthCheck(Condition):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout=10.)

    monkeypatch.setattr(process_mpc, "Condition", SlowHealthCheck)
    with ProcessMPCWorker(limits(), horizon=5) as worker:
        assert waiting.wait(5.)
        state = RobotState([0.] * 3, [0.] * 3)
        deadline = time.monotonic() + 2.
        token = None
        while token is None and time.monotonic() < deadline:
            token = worker.submit(state, [.01] * 3)
            if token is None:
                time.sleep(.001)
        assert token is not None
        assert receive(worker, timeout=2.).token == token


def test_worker_death_is_reported_and_can_be_reaped():
    with ProcessMPCWorker(limits()) as worker:
        worker._process.kill()
        deadline = time.monotonic() + 5
        while worker.error is None and time.monotonic() < deadline:
            time.sleep(.005)
        assert worker.error
        with pytest.raises(RuntimeError):
            worker.reset()


def test_worker_configuration_rejects_invalid_values_before_spawning():
    with pytest.raises(ValueError, match="does not use cost weights"):
        ProcessMPCWorker(limits(), backend="reach", tracking_weight=2.)
    for kwargs in ({"backend": "other"}, {"horizon": True}, {"dt": float("nan")}, {"horizon": 0}):
        with pytest.raises(ValueError):
            ProcessMPCWorker(limits(), **kwargs)


def test_relay_start_failure_reaps_the_already_spawned_child(monkeypatch):
    from wholebodyx import process_mpc
    before = {p.pid for p in mp.active_children()}

    class BrokenThread:
        def __init__(self, **kwargs):
            pass

        def start(self):
            raise RuntimeError("relay start failed")

    monkeypatch.setattr(process_mpc, "Thread", BrokenThread)
    with pytest.raises(RuntimeError, match="relay start failed"):
        ProcessMPCWorker(limits())
    assert {p.pid for p in mp.active_children()} == before


def test_close_before_readiness_is_safe_and_future_wait_fails_immediately():
    worker = ProcessMPCWorker(limits())
    worker.close()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="closed"):
        worker.wait_ready()
    assert time.monotonic() - started < .1
    assert not worker._relay.is_alive() and not Path(f"/proc/{worker.pid}").exists()


def test_invalid_submission_cannot_replace_the_latest_valid_request():
    with ProcessMPCWorker(limits()) as worker:
        token = worker.submit(RobotState([0.] * 3, [0.] * 3), [.1] * 3)
        with pytest.raises(ValueError):
            worker.submit(RobotState([0.] * 3, [0.] * 3), [float("nan")] * 3)
        with pytest.raises(ValueError):
            worker.submit(RobotState([0.] * 2, [0.] * 2), [.1] * 2)
        assert receive(worker).token == token


def test_packing_preserves_distinct_velocity_bits():
    from wholebodyx.mpc import PlanResult
    from wholebodyx.process_mpc import _CompactPlan, _pack_outcome
    from wholebodyx.qp import QPResult

    plan = JointPlan([[0.], [0.]], [[0.]], 0., .1)
    outcome = PlanResult(QPResult("solved", np.array([0.])), plan)
    assert isinstance(_pack_outcome(outcome), _CompactPlan)
    differing = replace(outcome, solver=replace(outcome.solver, x=np.array([-0.])))
    assert _pack_outcome(differing) is differing


def test_large_decision_snapshot_shares_only_immutable_bytes():
    from wholebodyx.mpc import PlanResult
    from wholebodyx.process_mpc import _pack_outcome, _snapshot_solution
    from wholebodyx.qp import QPResult

    plan = JointPlan(np.zeros((201, 96)), np.zeros((200, 96)), 0., .02)
    decision = np.zeros(200 * 96 * 2)
    outcome = PlanResult(QPResult("solved", decision), plan)
    packed = _pack_outcome(outcome)
    assert decision.flags.writeable and not packed.solver.x.flags.writeable

    # A read-only view of mutable storage still needs its own copy.
    fallback = _snapshot_solution(packed.solver.x)
    assert not np.shares_memory(fallback, decision)
    decision[0] = 1.
    assert fallback[0] == 0.

    wire = pickle.loads(pickle.dumps(packed, protocol=5))
    accepted = _snapshot_solution(wire.solver.x)
    assert np.shares_memory(accepted, wire.solver.x)
    assert accepted is not wire.solver.x
    np.testing.assert_array_equal(accepted, decision)
    with pytest.raises(ValueError):
        accepted.setflags(write=True)

    reversed_decision = accepted[::-1]
    contiguous = _snapshot_solution(reversed_decision)
    assert contiguous.flags.c_contiguous and not np.shares_memory(contiguous, accepted)
    np.testing.assert_array_equal(contiguous, reversed_decision)

    decision[-1] = np.nan
    invalid = pickle.loads(pickle.dumps(packed, protocol=5))
    with pytest.raises(ValueError, match="finite 1-D array"):
        _snapshot_solution(invalid.solver.x)


def test_compact_payload_plan_geometry_is_validated_in_the_relay():
    from wholebodyx.process_mpc import _CompactPlan
    from wholebodyx.qp import QPResult

    state = RobotState(np.zeros(3), np.zeros(3))
    result = QPResult("solved", np.zeros(30))
    with ProcessMPCWorker(limits(), horizon=5) as worker:
        plan = _CompactPlan(result, np.zeros((6, 3)), 0., worker.dt, (3, 5))
        with pytest.raises(ValueError, match="different planning model"):
            worker._snapshot(plan, state)
        positions = np.zeros((6, 3))
        positions[1:] = .05
        with pytest.raises(ValueError, match="integrator dynamics"):
            worker._snapshot(plan._replace(positions=positions, velocity_shape=(5, 3)), state)


def test_idle_relay_releases_wire_and_consumed_reply_buffers(monkeypatch):
    with ProcessMPCWorker(limits(), horizon=5) as worker:
        snapshot = worker._snapshot
        buffers = []

        def record_buffers(outcome, state):
            accepted = snapshot(outcome, state)
            buffers.extend((ref(outcome.solver.x), ref(accepted.plan.positions)))
            return accepted

        monkeypatch.setattr(worker, "_snapshot", record_buffers)
        state = RobotState(np.zeros(3), np.zeros(3))
        deadline = time.monotonic() + 3.
        token = None
        while token is None and time.monotonic() < deadline:
            token = worker.submit(state, [.01] * 3)
            if token is None:
                time.sleep(.001)
        assert token is not None
        reply = receive(worker, timeout=3.)
        assert reply.token == token and len(buffers) == 2
        buffers.append(ref(reply.goal))
        del reply
        while any(buffer() is not None for buffer in buffers) and time.monotonic() < deadline:
            time.sleep(.001)
        assert all(buffer() is None for buffer in buffers)


@pytest.mark.parametrize("case", ["transfer", "limits", "interval", "replaced_poll"])
def test_reference_receipt_reuses_only_applicable_relay_validation(case, monkeypatch):
    from wholebodyx import async_runtime

    with ProcessMPCWorker(limits(), horizon=8, dt=.1) as worker:
        manager = AsyncMPCReferenceManager(worker, lookahead=.2)
        state = RobotState(np.zeros(3), np.zeros(3))
        goal = np.full(3, .3)
        seed = JointPlan(np.zeros((21, 3)), np.zeros((20, 3)), 0., .1)
        manager.seed(seed, state, goal, .02)
        assert manager.update(state, goal, .02).success
        deadline = time.monotonic() + 3.
        control_dt = .02
        if case == "transfer":
            def unexpected_validation(*args, **kwargs):
                raise AssertionError("the reply has already passed relay validation")

            monkeypatch.setattr(async_runtime, "_validated_joint_plan", unexpected_validation)
        elif case == "limits":
            manager.limits.velocity.setflags(write=True)
            manager.limits.velocity[:] = 1e-4
        elif case == "interval":
            control_dt = .9
        else:
            poll = worker.poll

            def replaced_poll():
                reply = poll()
                if reply is None:
                    return None
                outcome = replace(reply.outcome, solver=replace(reply.outcome.solver, x=np.zeros(1)))
                return replace(reply, outcome=outcome)

            monkeypatch.setattr(worker, "poll", replaced_poll)
        while worker._reply is None and time.monotonic() < deadline and not worker.error:
            time.sleep(.001)
        assert worker._reply is not None, worker.error
        current = RobotState(np.zeros(3), np.zeros(3), .2)
        result = manager.update(current, goal, control_dt)
        # A legitimate concurrent relay-lock hold can defer reading the reply.
        while result.success and not result.replanned and time.monotonic() < deadline:
            result = manager.update(current, goal, control_dt)
            time.sleep(.001)
        if case == "transfer":
            assert result.success and result.replanned
        else:
            assert not result.success and result.reason == "worker_result"
            assert manager.plan is None


def test_close_during_real_pending_solve_reaps_child_and_relay():
    worker = ProcessMPCWorker(limits(30), horizon=60, backend="native-sparse")
    try:
        try:
            worker.wait_ready()
        except RuntimeError as exc:
            if "wholebodyx_native" in str(exc):
                pytest.skip("native extension unavailable")
            raise
        worker.submit(RobotState([0.] * 30, [0.] * 30), [.7] * 30)
        time.sleep(.005)
    finally:
        worker.close()
    assert not worker._relay.is_alive() and not Path(f"/proc/{worker.pid}").exists()

@pytest.mark.parametrize("name", ["hierarchical", "minimax", "huber", "task-scaling", "constrained", "barrier", "other"])
def test_spawned_planner_rejects_unknown_or_controller_only_backend(name):
    with pytest.raises(ValueError, match="built-in joint MPC"):
        ProcessMPCWorker(limits(), backend=name)


@pytest.mark.parametrize("backend,options", [
    ("smooth", {}), ("blocked", {}), ("stopping", {}), ("feedforward", {}),
    ("peak", {}), ("native-peak", {}),
    ("smooth", {"slew_weight": .2}), ("blocked", {"block_lengths": (3, 2, 7)}),
    ("feedforward", {"feedforward_gain": .5, "slew_weight": .4}),
    ("feedforward", {"feedforward_gain": 0.}),
    ("cem", {"samples": 18, "iterations": 3, "knots": 4, "noise": .3, "elite_fraction": .25}),
    ("mppi", {"seed": 731, "batch_size": 9, "temperature": .7}),
])
def test_spawned_preview_matches_in_process_and_sends_only_numeric_positions(backend, options):
    if backend.startswith("native"):
        pytest.importorskip("wholebodyx_native")
    state = RobotState([.1, -.2, .3], [0.]*3, 4.)
    shared = np.zeros(3)
    visits = []

    # This local function cannot be passed to a spawned child.
    def position(stamp):
        visits.append(stamp)
        shared[:] = state.q + (stamp - 4.)**2 * np.array([.2, -.3, .1])
        return shared

    path = JointTrajectory(position)
    inputs = dict(options)
    if "block_lengths" in options:
        inputs["block_lengths"] = list(options["block_lengths"])
    with ProcessMPCWorker(limits(), backend=backend, horizon=12, dt=.05, **inputs) as worker:
        if "block_lengths" in inputs:
            inputs["block_lengths"][:] = [12]
        for key, value in options.items():
            assert getattr(worker, key) == value
            with pytest.raises(AttributeError):
                setattr(worker, key, None)
        token = worker.submit(state, path)
        shared[:] = 1e6
        assert token is not None
        reply = receive(worker)
        assert reply.token == token
        current = backend == "feedforward" and options.get("feedforward_gain", 1.) != 0.
        assert len(visits) == 12 + current
        np.testing.assert_allclose(
            reply.goal, state.q + (np.array(visits)[:, None] - 4.)**2 * [.2, -.3, .1]
        )
        with pytest.raises(ValueError):
            reply.goal.setflags(write=True)
        direct = BackendRegistry().create_planner(backend, limits(), horizon=12, dt=.05, **options)
        reference = direct.solve_trajectory(state, path)
        np.testing.assert_allclose(reply.outcome.plan.velocities, reference.plan.velocities, atol=1e-7)
        assert worker.error is None

        # A matrix provided by the owner must also be a submission-time snapshot.
        samples = reply.goal.copy()
        assert worker.submit(state, samples) is not None
        samples[:] = -1e6
        for invalid in (np.zeros((11, 3)), np.zeros((12, 2)),
                        np.zeros((14, 3)), np.full((12, 3), 1j)):
            with pytest.raises(ValueError):
                worker.submit(state, invalid)
        repeated = receive(worker)
        np.testing.assert_array_equal(repeated.goal, reply.goal)
        # Sampling planners carry their random stream and shifted solution
        # into the next request. Compare matching steps in both processes.
        if backend in ("cem", "mppi"):
            reference = direct.solve_trajectory(state, reply.goal)
        np.testing.assert_allclose(repeated.outcome.plan.velocities,
                                   reference.plan.velocities, atol=1e-7)
        assert worker.statistics["submitted"] == 2
    assert not worker._relay.is_alive() and not Path(f"/proc/{worker.pid}").exists()


@pytest.mark.parametrize("backend", ["peak", "native-peak"])
def test_spawned_minimax_reply_carries_independent_feedback_and_rejects_corruption(backend):
    if backend.startswith("native"):
        pytest.importorskip("wholebodyx_native")
    from wholebodyx import CorridorWBC, LinearTask
    from wholebodyx.process_mpc import _PeakOutcome

    profile = np.ones((10, 3))
    profile[[3, 8], :] = .25
    limit = np.full((10, 3), np.inf)
    limit[-1, :] = [.002, .004, .006]
    offset = np.array([.001, .002, .003])
    state = RobotState([0.]*3, [0.]*3, 1.)
    targets = np.linspace(state.q, [.10, -.08, .03], 11)
    with ProcessMPCWorker(limits(), backend=backend, dt=.05, horizon=10,
                          disturbance=offset, error_profile=profile, error_limit=limit) as worker:
        offset[:] = profile[:] = limit[:] = 99.
        assert worker.submit(state, targets) is not None
        reply = receive(worker)
        np.testing.assert_array_equal(worker.disturbance, [.001, .002, .003])
        assert worker.error_profile[3, 0] == .25
        np.testing.assert_array_equal(worker.error_limit[-1], [.002, .004, .006])
        width = np.minimum(worker.error_profile*reply.error_bounds, worker.error_limit)
        np.testing.assert_allclose(reply.corridor.upper, targets[1:]+width)
        for array in (worker.error_profile, worker.error_limit, worker.disturbance, reply.error_bounds,
                      reply.corridor.lower, reply.corridor.upper):
            with pytest.raises(ValueError):
                array.setflags(write=True)
        for bad in (np.ones(2), -np.ones(3), np.ones(3)*1j, np.zeros(3)):
            packet = _PeakOutcome(reply.outcome, bad)
            with pytest.raises(ValueError, match="error bounds"):
                worker._reply_snapshot(reply.token, state, reply.goal, packet, 0.)
        with pytest.raises(ValueError, match="feedback model"):
            worker._reply_snapshot(reply.token, state, reply.goal, reply.outcome, 0.)
        # The last action must be zero, but not even maximum braking
        # can stop this measured state before passing the physical limit.
        impossible = RobotState([.999]*3, [.5]*3)
        assert worker.submit(impossible, [0.]*3) is not None
        failure = receive(worker)
        assert failure.outcome.solver.status == "infeasible"
        assert failure.corridor is failure.error_bounds is None

    wbc = CorridorWBC(reply.corridor)
    for i, target in enumerate(targets[1:]):
        task = LinearTask(np.eye(3), np.full(3, -1. if i%2 else 1.))
        v = wbc.step(state, [task], .05).command.velocity
        q = state.q + .05*v + (-1)**i*reply.corridor.disturbance
        assert (abs(q-target) <= width[i]+1e-9).all()
        state = RobotState(q, v, state.stamp+.05)
    np.testing.assert_array_equal(v, np.zeros(3))


@pytest.mark.parametrize("backend", ["cem", "mppi"])
def test_spawned_sampling_copies_builtin_cost_and_rechecks_padded_segments(backend):
    lim = JointLimits([-1., -.72], [1., .72], [1.1, 1.1], [3., 3.])
    state = RobotState([-.7, 0.], [0., 0.])
    goal = [.7, 0.]
    ball = BallObstacle([0., 0.], .23, projection=np.eye(2), padding=.03)
    cost = ClearanceCost([ball], buffer=.04, weight=400., goal=goal)
    params = dict(horizon=28, dt=.1, samples=128, knots=7, noise=.55,
                  tracking_weight=5., control_weight=.05, terminal_weight=45.)
    direct = BackendRegistry().create_planner(backend, lim, rollout_cost=cost, **params)
    expected = direct.solve(state, goal).plan
    with ProcessMPCWorker(lim, backend=backend, rollout_cost=cost, **params) as worker:
        assert worker.rollout_cost is not cost and worker.rollout_cost.obstacles[0] is not ball
        assert worker.submit(state, goal) is not None
        actual = receive(worker).outcome.plan
        np.testing.assert_allclose(actual.velocities, expected.velocities, atol=1e-8)
        assert ball.segment_clearance(actual.positions).min() >= 0.
        assert actual.positions[:, 0].max() > .3
        straight = BackendRegistry().create_planner("reach", lim, horizon=28, dt=.1)
        with pytest.raises(ValueError, match="padded obstacle"):
            worker._snapshot(straight.solve(state, goal), state)


def test_fixed_goal_backend_rejects_path_without_sampling_or_replacing_request():
    state = RobotState([0.]*3, [0.]*3)
    with ProcessMPCWorker(limits(), backend="python", horizon=3) as worker:
        token = worker.submit(state, [.01]*3)
        path = JointTrajectory(lambda _: pytest.fail("unsupported sampler was called"))
        with pytest.raises(ValueError, match="synchronous frame planner"):
            worker.submit(state, FrameTrajectory(path.position_at))
        for unsupported in (path, np.zeros((3, 3))):
            with pytest.raises(ValueError, match="preview planner"):
                worker.submit(state, unsupported)
        assert receive(worker).token == token


@pytest.mark.parametrize("backend, options, error", [
    ("blocked", {"block_lengths": (2, 1)}, ValueError),
    ("smooth", {"slew_weight": 0.}, ValueError),
    ("feedforward", {"feedforward_gain": np.nan}, ValueError),
    ("feedforward", {"slew_weight": -1.}, ValueError),
    ("reach", {"block_lengths": (30,)}, TypeError),
    ("peak", {"tracking_weight": 3.}, ValueError),
    ("peak", {"disturbance": -1.}, ValueError),
    ("native-peak", {"error_profile": [1., 2.]}, ValueError),
    ("peak", {"error_limit": -np.ones(30)}, ValueError),
    ("cem", {"samples": 0}, ValueError),
    ("cem", {"rollout_cost": lambda *args: None}, TypeError),
    ("mppi", {"rollout_cost": ClearanceCost([BallObstacle([0.], .1)])}, ValueError),
    ("mppi", {"elite_fraction": .2}, TypeError),
    ("mppi", {"temperature": 0.}, ValueError),
    ("stopping", {"feedforward_gain": 1.}, TypeError),
    ("smooth", {"block_lengths": (30,)}, TypeError),
    ("python", {"slew_weight": .1}, TypeError),
])
def test_invalid_strategy_options_are_rejected_before_spawning(monkeypatch, backend, options, error):
    monkeypatch.setattr(mp, "get_context", lambda *_: pytest.fail("unexpected process creation"))
    with pytest.raises(error):
        ProcessMPCWorker(limits(), backend=backend, **options)
