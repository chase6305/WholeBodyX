"""Independent checks for bounded forces and lexicographic contact control."""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from wholebodyx import (CoMReference, DynamicsState, FixedContactSimulator, PriorityContactWBC,
                        RobustContactWBC, TorqueControlLoop, TubeContactWBC)
from wholebodyx._contact_qp import ScaledContactQP
from wholebodyx.contact_wbc import _braking_acceleration, _project_contact
from wholebodyx.dynamics import FloatingBaseDynamics


@pytest.fixture
def stance():
    pytest.importorskip("pinocchio")
    robot = FloatingBaseDynamics(Path(__file__).parents[1] / "data/h1/robot.urdf")
    q = robot.pin.neutral(robot.model)
    for side, yaw in (("left", .08), ("right", -.08)):
        for name, value in (("hip_yaw", yaw), ("hip_pitch", -.15), ("knee", .3), ("ankle", -.15)):
            joint = robot.model.getJointId(f"{side}_{name}_joint")
            q[robot.model.joints[joint].idx_q] = value
    return robot, DynamicsState(q, np.zeros(robot.nv))


@pytest.mark.parametrize("dt", [.001, .005, .02])
def test_braking_bound_accounts_for_this_interval_and_the_entire_ramp(dt):
    rng = np.random.default_rng(12472)
    v = rng.uniform(-2., 2., 70)
    d = rng.uniform(.001, .12, len(v))
    u = v + dt*_braking_acceleration(d, v, dt)

    def travel(next_speed):
        move = .5*dt*(v+next_speed)
        current = np.maximum(next_speed, 0.)
        for _ in range(200):
            after = np.maximum(0., current-20.*dt)
            move += .5*dt*(current+after)
            current = after
        assert not current.any()
        return move

    # The cap is tight. An even slightly higher speed cannot stop in time.
    np.testing.assert_allclose(travel(u), d, atol=1.e-13, rtol=0.)
    assert (travel(u+1.e-7) > d).all()


def test_projection_preserves_unattainable_rank_deficient_rows_and_secondary_optimum():
    # x = y, x <= 0.6, x + z <= 1. The primary asks twice for x = 2.
    # Once saturated, the remaining posture objective wants z = 0.8.
    matrix = np.array([[1., -1., 0.], [2., -2., 0.], [1., 0., 1.], [1., 0., 0.]])
    qp = ScaledContactQP(np.eye(3), np.array([1., 1., -.8]), matrix,
                         np.array([0., 0., -np.inf, -1.]), np.array([0., 0., 1., .6]))
    task = np.array([[1., 0., 0.], [2., 0., 0.]])
    projected, count = _project_contact(qp, task, np.array([2., 4.]))
    np.testing.assert_allclose(projected, [.6, .6, .4], atol=1.e-12)
    assert count > 0
    weighted, _ = _project_contact(qp, None, None)
    np.testing.assert_allclose(weighted, [-1., -1., .8], atol=1.e-12)


def test_projection_with_only_equalities():
    qp = ScaledContactQP(np.eye(3), np.array([0., -1., -.2]), np.array([[1., 0., 0.]]),
                         np.array([.4]), np.array([.4]))
    x, _ = _project_contact(qp, np.array([[1., 1., 0.]]), np.array([.6]))
    np.testing.assert_allclose(x, [.4, .2, .2], atol=1.e-12)


def test_warm_projection_releases_redundant_faces_and_handles_new_equalities():
    # Two parallel constraints can be tight together. They should not
    # prevent leaving that face in the next problem.
    matrix = np.array([[1., 0.], [2., 0.], [1., 1.], [0., 1.]])
    qp = ScaledContactQP(np.eye(2), np.array([1., -.2]), matrix, np.full(4, -np.inf),
                         np.array([.1, .2, .5, .8]))
    hint = np.array([.1, .4]), np.array([1., 1., 1., 0.])
    optimum, _ = _project_contact(qp, None, None, hint)
    np.testing.assert_allclose(optimum, [-1., .2], atol=1.e-12)
    changed = qp._replace(lower=np.array([.1, -np.inf, -np.inf, -np.inf]))
    optimum, _ = _project_contact(changed, None, None, hint)
    np.testing.assert_allclose(optimum, [.1, .2], atol=1.e-12)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC])
@pytest.mark.parametrize("rate", [None, 8.])
def test_force_box_tightening_matches_all_independent_forward_corners(stance, kind, rate):
    robot, state = stance
    basis = np.zeros((robot.nv, 3))
    basis[:3] = np.diag([1., 5., 2.])
    basis[4, 0] = .03
    force = basis.copy()
    options = {} if rate is None else dict(posture_radius=.02, posture_rate=rate)
    controller = kind(robot, state, force_basis=basis, **options)
    basis.fill(0.)
    with pytest.raises(ValueError):
        controller.force_basis.setflags(write=True)
    target = robot.terms(state).com + [0., .005, 0.]
    problem, terms, rhs = controller.formulate(state, target)
    assert controller.previous is None
    base = kind(robot, state, **options).formulate(state, target).problem
    control = controller.solve(state, target)
    assert control.solver.success and control.violation < 1.e-8
    np.testing.assert_array_equal(problem.constraint, base.constraint)
    nominal = base.constraint @ control.solver.x
    deviations = []
    for signs in product((-1., 1.), repeat=3):
        load = force @ signs
        a, f = robot.forward(state, control.command.torque, rhs, terms, external_force=load)
        y = base.constraint @ np.r_[a, control.command.torque, f]
        y[:robot.nv] -= load
        assert np.max(y-base.upper) < 1.e-7 and np.max(base.lower-y) < 1.e-7
        assert controller.contact_violation(f) < 1.e-7
        deviations.append(y-nominal)
    radius = np.max(np.abs(deviations), axis=0)
    np.testing.assert_allclose(problem.lower, base.lower+radius, atol=1.e-8)
    np.testing.assert_allclose(problem.upper, base.upper-radius, atol=1.e-8)
    controller.reset()
    assert controller.previous is controller._last_dual is None


@pytest.mark.parametrize("solver", ["python", "native"])
def test_exact_com_and_projected_requests_have_no_feasible_descent(stance, serial_linprog, solver):
    if solver == "native":
        module = pytest.importorskip("wholebodyx_native")
        if not hasattr(module, "_contact_fit"):
            pytest.skip("optional native contact kernel not installed")
    robot, state = stance
    basis = np.zeros((robot.nv, 2))
    basis[0, 0], basis[1, 1] = 1., 5.
    controller = PriorityContactWBC(robot, state, force_basis=basis, projection_solver=solver)
    target = robot.terms(state).com
    for requested in (.1, 5., .1):
        acceleration = np.array([0., requested, 0.])
        form, rhs = controller.formulate_levels(state, target, target_acceleration=acceleration)
        control = controller.solve(state, target, target_acceleration=acceleration)
        p = form.problem
        x = control.solver.x
        a = np.zeros((3, len(x)))
        a[:, :robot.nv] = form.terms.com_jacobian
        error = a @ x-rhs
        if requested < 1.:
            np.testing.assert_allclose(error, 0., atol=1.e-9)
        else:
            assert np.linalg.norm(error) > 1.
        # Check stationarity using feasible directions in physical units.
        # Once the primary is optimal, hold its output for the next LP.
        values = p.constraint @ x
        active_low = values-p.lower < 1.e-7
        active_high = p.upper-values < 1.e-7
        faces = np.vstack((-p.constraint[active_low], p.constraint[active_high]))
        for gradient in (a.T @ error, p.hessian @ x+p.gradient):
            descent = serial_linprog(gradient/max(1., np.linalg.norm(gradient)),
                                     faces, np.zeros(len(faces)), bounds=(-1., 1.))
            assert descent.success and descent.fun >= -1.e-7
            faces = np.vstack((faces, a, -a))


@pytest.mark.parametrize("start", ["active", "crossed"])
def test_contact_projection_rechecks_the_warm_start_and_retries_cold(stance, monkeypatch, start):
    import wholebodyx.contact_wbc as contact

    robot, state = stance
    target = robot.terms(state).com
    controller = PriorityContactWBC(robot, state, projection_start=start)
    attempts = []

    def solve(acceleration):
        return controller.solve(state, target, target_acceleration=[0., acceleration, 0.])

    def project(*args, **kwargs):
        attempts.append(args[-1] is not None)
        if attempts == [True]:
            raise ArithmeticError("stale projection")
        return _project_contact(*args, **kwargs)

    first = solve(5.)
    monkeypatch.setattr(contact, "_project_contact", project)
    retry = solve(5.)
    assert attempts == [True, False]
    np.testing.assert_allclose(retry.solver.x, first.solver.x, atol=1.e-8)
    warm = solve(5.)
    assert attempts[-1] is True
    if start == "active":
        assert warm.solver.iterations < first.solver.iterations
    np.testing.assert_allclose(warm.solver.x, first.solver.x, atol=1.e-8)
    reverse = solve(-5.)
    assert attempts[-1] is False
    controller.reset()
    assert controller._last_gradient is controller._last_dual is controller.previous is None
    cold = solve(-5.)
    np.testing.assert_allclose(reverse.solver.x, cold.solver.x, atol=1.e-8)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC])
def test_tight_box_and_infeasible_box_in_torque_loop(stance, kind):
    robot, state = stance
    target = robot.terms(state).com
    forces = np.zeros((robot.nv, 2))
    forces[0, 0], forces[1, 1] = 3., 5.
    visits = []

    def directions(measurement):
        visits.append(measurement.stamp)
        return forces

    controller = kind(robot, state, force_basis=directions)
    plant = FixedContactSimulator(robot, state, external_force=lambda _: forces @ [-1., 1.])
    loop = TorqueControlLoop(plant, robot, controller)
    loop.reset()
    result = loop.step(CoMReference(target, 0., .005))
    assert visits == [0.] and plant.steps == 1
    assert controller.contact_violation(plant.wrench) <= 1.e-7
    assert result.control.violation <= 1.e-8
    forces[0, 0] = 10.
    with pytest.raises(RuntimeError, match="fault"):
        loop.step(CoMReference(target, .005, .010))
    assert visits == [0., .005] and plant.steps == 1 and plant.stops == 1


def test_posture_radius_intersects_physical_limits_and_survives_reset(stance):
    robot, state = stance
    radius = np.full(robot.na, np.inf)
    radius[0] = .0001
    controller = PriorityContactWBC(robot, state, posture_radius=radius)
    radius[:] = 0.
    controller.reset()
    assert controller.posture_radius[0] == .0001 and controller.posture_radius[1] == np.inf
    with pytest.raises(ValueError):
        controller.posture_radius.setflags(write=True)
    terms = robot.terms(state)
    bounded = controller.formulate(state, terms.com).problem
    row = robot.nv + len(terms.contact_jacobian) + 6
    assert bounded.upper[row] == pytest.approx(4.)
    assert bounded.lower[row] == pytest.approx(-4.)
    assert bounded.upper[row+1] == 40.
    for bad in (np.nan, -1., np.zeros(robot.na+1), 1j, True):
        with pytest.raises(ValueError, match="posture_radius"):
            PriorityContactWBC(robot, state, posture_radius=bad)


@pytest.mark.parametrize("decay", [None, 4., 24.])
def test_posture_rate_bounds_trapezoidal_motion_toward_each_limit(stance, decay):
    robot, initial = stance
    dt, rate, radius = .005, 8., .2
    q, v = initial.q.copy(), initial.v.copy()
    q[7:9] += [.16, -.16]
    v[6:8] = [.2, -.2]
    state = DynamicsState(q, v)
    target = robot.terms(state).com
    controller = PriorityContactWBC(robot, initial, posture_radius=radius, posture_rate=rate,
                                    posture_decay_rate=decay)
    problem, terms, _ = controller.formulate(state, target, dt)
    start = robot.nv + len(terms.contact_jacobian) + 6
    acc = np.array([problem.upper[start], problem.lower[start+1]])
    if decay is None:
        assert acc[0] < 0. and acc[1] > 0.
    # Saturation must give equality in the filtered position bound, even
    # when the current speed would fit the discrete stopping constraint.
    e = q[7:9]-initial.q[7:9]
    z = e+v[6:8]/rate
    next_v = v[6:8]+dt*acc
    next_z = e+.5*dt*(v[6:8]+next_v)+next_v/rate
    pole = rate if decay is None else decay
    rho = (1.-.5*pole*dt)/(1.+.5*pole*dt)
    np.testing.assert_allclose(next_z, rho*z+(1.-rho)*np.array([radius, -radius]), atol=1.e-14)
    controller.reset()
    assert controller.posture_rate == rate
    for bad in (0., -1., True, np.nan, [3.], 1.j, 401.):
        with pytest.raises(ValueError, match="posture_rate"):
            RobustContactWBC(robot, initial, posture_rate=bad).formulate(state, target, dt)


def test_force_basis_validation_and_nonunique_reactions(floating_robot, monkeypatch):
    robot, state = floating_robot
    for bad in (np.ones(robot.nv), np.ones((robot.nv-1, 1)), np.ones((robot.nv, 0)),
                np.full((robot.nv, 1), np.nan), np.full((robot.nv, 1), 1j)):
        with pytest.raises(ValueError):
            RobustContactWBC(robot, state, force_basis=bad)
    terms = robot.terms(state)
    invalid = RobustContactWBC(robot, state, force_basis=lambda _: np.ones((1, 1)))
    with pytest.raises(ValueError, match="force basis"):
        invalid.solve(state, terms.com)
    controller = PriorityContactWBC(robot, state, force_basis=np.eye(robot.nv))
    jacobian = terms.contact_jacobian.copy()
    jacobian[-1] = jacobian[0]
    monkeypatch.setattr(robot, "terms", lambda _: terms._replace(contact_jacobian=jacobian))
    with pytest.raises(RuntimeError, match="unique"):
        controller.solve(state, terms.com)


@pytest.mark.parametrize("dt,rate", [(.001, 8.), (.005, 14.), (.02, 100.)])
@pytest.mark.parametrize("decay", [None, 16.])
def test_tube_invariance_for_every_forward_force_corner(stance, dt, rate, decay):
    robot, state = stance
    terms = robot.terms(state)
    B = np.zeros((robot.nv, 3))
    B[:3] = np.diag([.75, 5., 1.])
    visits = []

    def basis(measured):
        visits.append(measured.stamp)
        return B

    radius = np.array([.001, .0015, .002])
    e = radius * [.3, -.8, 1.]
    # At rate*dt = 2 an immediate reversal would require more acceleration
    # than the stance permits. Start that case already moving inward.
    z = 2.*e/3. if rate*dt == 2. else radius * [-.5, 1., .9]
    v = rate*(z-e)
    feedforward = np.array([.01, -.02, .003])
    controller = TubeContactWBC(robot, state, com_radius=radius, com_rate=rate,
                                com_decay_rate=decay, force_basis=basis)
    ref = CoMReference(terms.com-e, 0., dt, terms.com_velocity-v, feedforward)
    control = controller.step(state, ref, dt)
    assert visits == [state.stamp]
    pole = rate if decay is None else decay
    rho = (1.-.5*pole*dt)/(1.+.5*pole*dt)
    for signs in product((-1., 1.), repeat=3):
        a, _ = robot.forward(state, control.command.torque, control.contact_rhs,
                             terms, external_force=B @ signs)
        dv = dt*(terms.com_jacobian @ a + terms.com_drift - feedforward)
        e_next = e + dt*(v+.5*dv)
        z_next = e_next + (v+dv)/rate
        assert (np.abs(z_next-rho*z) <= (1.-rho)*radius+1.e-10).all()
        assert (np.abs(z_next) <= radius+1.e-10).all()
        assert (np.abs(e_next) <= radius+1.e-10).all()


def test_tube_limits_contraction_and_infeasibility(stance):
    robot, state = stance
    terms = robot.terms(state)
    r = np.array([np.inf, .001, .001])
    controller = TubeContactWBC(robot, state, com_radius=r)
    r.fill(0.)
    assert controller.com_radius[0] == np.inf
    with pytest.raises(ValueError):
        controller.com_radius.setflags(write=True)
    e = np.array([0., .003, 0.])
    result = controller.solve(state, terms.com-e)
    a = terms.com_jacobian @ result.acceleration + terms.com_drift
    assert a[1] < 0.
    # When already outside, the filtered error still moves toward the band.
    dt = .005
    z_next = e + dt*(.5*dt+1./controller.com_rate)*a
    assert z_next[1] < e[1]
    B = np.zeros((robot.nv, 1))
    B[1] = 5.
    controller = TubeContactWBC(robot, state, com_radius=.0001, force_basis=B)
    with pytest.raises(RuntimeError, match="too narrow"):
        controller.solve(state, terms.com)
    assert controller.previous is None
    for bad in (None, np.nan, -.1, [.01], False, .001j):
        with pytest.raises(ValueError, match="com_radius"):
            TubeContactWBC(robot, state, com_radius=bad)
    with pytest.raises(ValueError, match="com_radius"):
        TubeContactWBC(robot, state, com_radius=1.e308).solve(state, terms.com)
    for bad in (np.inf, 0., -1., [8.], True, 1j, 1.e-20, 401.):
        with pytest.raises(ValueError, match="com_rate"):
            TubeContactWBC(robot, state, com_radius=.01, com_rate=bad).solve(state, terms.com)


@pytest.mark.parametrize("backend,reference", [("robust", "analytic"), ("priority", "mpc"),
                                               ("tube", "mpc")])
def test_h1_plant_completes_the_whole_push(backend, reference):
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    result = trial(backend, reference=reference, amplitude=.05, steps=450, push=(0., 5., 0.),
                   posture_radius=.5)
    assert result["status"] == "completed" and result["completed_steps"] == 450
    assert bool(result["replans"]) == (reference == "mpc")
    assert result["peak_joint_change_rad"] <= .5+1.e-7
    assert result["max_forward_cone_violation"] <= 1.e-7
    assert result["max_wbc_residual"] <= 1.e-8
    assert result["com_peak_mm"] < (1. if backend == "priority" else 15.)
    if backend == "priority":
        assert result["projected_steps"] > 0
    if backend == "tube":
        assert max(result["reference_axis_peak_mm"]) <= 4.


def test_contact_replay_preserves_measured_frames_and_failure_prefix(tmp_path):
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial, write_replay

    frames = []
    result = trial("priority", steps=25, posture_rate=16., frames=frames)
    assert result["status"] == "completed"
    assert [f["step"] for f in frames] == list(range(26))
    assert frames[0]["normal"] is frames[0]["torque"] is None
    assert np.asarray(frames[-1]["pose"]).shape == (18, 3)
    assert min(frames[-1]["normal"]) > 0.
    assert frames[0]["change"] is frames[1]["change"] is None
    changes = [f["change"] for f in frames[2:]]
    assert np.sqrt(np.mean(np.square(changes))) == pytest.approx(
        result["rms_torque_change_Nm"], abs=.000006
    )
    for field, summary in (("torque", "peak_torque_Nm"), ("motion", "peak_joint_change_rad"),
                           ("change", "max_torque_change_Nm"),
                           ("error", "com_peak_mm")):
        peak = frames[result["peak_steps"][field]]
        assert peak[field] == pytest.approx(result[summary], abs=.000051)
    closest = frames[result["peak_steps"]["clearance"]]
    assert closest["clearance"] == min(f["clearance"] for f in frames[1:])
    assert closest["clearance"] == pytest.approx(1000*result["min_joint_clearance_rad"], abs=5.1e-9)
    assert result["joint_names"][closest["clearanceJoint"]] == result["closest_joint"]
    for index in frames[-1]["joints"]:
        assert result["joint_names"][index].endswith("_joint")

    stopped = []
    failure = trial("tube", steps=3, com_radius=1.e-5, frames=stopped)
    assert failure["status"] == "stopped" and failure["completed_steps"] == 0
    assert len(stopped) == 1 and "peak_steps" not in failure
    failure["detail"] += " </script>"
    runs = [dict(report=result, frames=frames), dict(report=failure, frames=stopped)]
    path = tmp_path / "offline" / "contact.html"
    write_replay(path, runs)
    html = path.read_text(encoding="utf8")
    content = html.split('<script type="application/json" id="data">')[1].split("</script>")[0]
    assert json.loads(content)["runs"] == runs
    assert "__WBX_DATA__" not in html and '<script src=' not in html


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_torque_changes_use_previous_command_and_preserve_effort_limits(stance, kind):
    robot, state = stance
    target = robot.terms(state).com
    kwargs = {"com_radius": .02} if kind is TubeContactWBC else {}
    limits = np.linspace(.01, .2, robot.na)
    limits[0], limits[-1] = 0., np.inf
    weights = np.linspace(0., 2., robot.na)
    controller = kind(robot, state, torque_step_limit=limits, torque_step_weight=weights, **kwargs)
    baseline = kind(robot, state, **kwargs)
    initial = controller.solve(state, target).command.torque
    np.testing.assert_allclose(initial, baseline.solve(state, target).command.torque)
    q0 = baseline.formulate(state, target).problem
    q1 = controller.formulate(state, target).problem
    rows = slice(controller._bounds_start+robot.nv, controller._cone_start)
    cols = slice(robot.nv, robot.nv+robot.na)
    np.testing.assert_allclose(q1.lower[rows], np.maximum(q0.lower[rows], initial-limits))
    np.testing.assert_allclose(q1.upper[rows], np.minimum(q0.upper[rows], initial+limits))
    np.testing.assert_allclose((q1.hessian-q0.hessian)[cols, cols], np.diag(weights))
    np.testing.assert_allclose((q1.gradient-q0.gradient)[cols], -weights*initial)
    second = controller.solve(state, target+[0., .01, 0.]).command.torque
    assert np.all(abs(second-initial) <= limits+1e-8)
    assert np.max(abs(second-initial)) > 1e-5
    controller.reset()
    np.testing.assert_allclose(controller.solve(state, target).command.torque, initial)


def test_initial_torque_and_failed_solve_do_not_corrupt_history(stance):
    robot, state = stance
    target = robot.terms(state).com
    seed = RobustContactWBC(robot, state).solve(state, target).command.torque.copy()
    saved = seed.copy()
    controller = TubeContactWBC(robot, state, com_radius=.001, initial_torque=seed,
                                torque_step_limit=.05, torque_step_weight=.2)
    seed.fill(0.)
    np.testing.assert_array_equal(controller.initial_torque, saved)
    with pytest.raises(RuntimeError):
        controller.solve(state, target+[0., 1., 0.])
    assert controller.previous is None
    first = controller.solve(state, target).command.torque
    assert np.max(abs(first-saved)) <= .05+1e-8
    with pytest.raises(RuntimeError):
        controller.solve(state, target+[0., 1., 0.])
    np.testing.assert_array_equal(controller.previous[robot.nv:robot.nv+robot.na], first)
    controller.reset()
    np.testing.assert_allclose(controller.solve(state, target).command.torque, first)


@pytest.mark.parametrize("name,bad", [
    ("torque_step_limit", [-1.]), ("torque_step_limit", -1.), ("torque_step_limit", np.nan),
    ("torque_step_weight", np.inf), ("torque_step_weight", True), ("torque_step_weight", -1.),
    ("initial_torque", 1.), ("initial_torque", [0.]),
])
def test_invalid_torque_step_settings(stance, name, bad):
    with pytest.raises(ValueError, match=name):
        RobustContactWBC(*stance, **{name: bad})


def test_push_start_uses_exact_control_ticks_in_simulator_and_replay(tmp_path):
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial, write_replay

    runs = []
    for amplitude in (0., 5.):
        frames = []
        report = trial("robust", steps=30, push=(0., amplitude, 0.), push_start=.05,
                       torque_step_weight=.5, torque_step_limit=1., frames=frames)
        assert report["completed_steps"] == 30
        assert report["push_start_s"] == .05
        assert report["max_torque_change_Nm"] <= 1.+1e-8
        runs.append(dict(report=report, frames=frames))
    left, right = (x["frames"] for x in runs)
    assert left[:11] == right[:11]
    assert left[11]["normal"] != right[11]["normal"]
    page = tmp_path / "shift.html"
    write_replay(page, runs[1:])
    assert '"push_start_s":0.05' in page.read_text(encoding="utf8")
    for bad in (-.005, .006, 7.805, np.nan, np.inf):
        with pytest.raises(ValueError, match="push_start"):
            trial("tube", steps=1, push_start=bad)


def test_torque_history_is_immutable_and_first_step_can_be_infeasible(stance):
    robot, state = stance
    target = robot.terms(state).com
    seed = robot.model.effortLimit[6:]+1.
    controller = RobustContactWBC(robot, state, torque_step_limit=.1, initial_torque=seed)
    with pytest.raises(RuntimeError, match="inconsistent"):
        controller.solve(state, target)
    assert controller.previous is None
    for value in (controller.initial_torque, controller.torque_step_limit, controller.torque_step_weight):
        with pytest.raises(ValueError):
            value.setflags(write=True)
    for bad in (np.zeros(robot.na, dtype=bool), np.full(robot.na, np.nan),
                np.ones(robot.na, dtype=complex)):
        with pytest.raises(ValueError, match="initial_torque"):
            RobustContactWBC(robot, state, initial_torque=bad)
    with pytest.raises(ValueError, match="torque_step_weight"):
        RobustContactWBC(robot, state, torque_step_weight=np.finfo(float).max)


@pytest.mark.parametrize("key", ["torque_step_weight", "torque_step_limit"])
@pytest.mark.parametrize("value", [-.1, np.nan, np.inf])
def test_invalid_contact_trial_torque_options(key, value):
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    with pytest.raises(ValueError, match="torque step"):
        trial("robust", steps=1, **{key: value})


def test_contact_trial_reports_periodic_mpc_reference_jumps():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    for gain in (0., 1.):
        result = trial("robust", steps=60, reference="mpc", periodic_feedback=gain)
        assert result["periodic_feedback"] == gain and result["replans"] == 3
        assert result["continuity_fallbacks"] == 0
        for key in ("max_replan_position_jump_mm", "max_replan_velocity_jump_mm_s"):
            assert result[key] > 0. if gain else result[key] == 0.
    with pytest.raises(ValueError, match="requires the mpc reference"):
        trial("robust", steps=1, periodic_feedback=.5)


def test_joint_specific_approach_rates_match_scalar_bounds(stance):
    robot, state = stance
    target = robot.terms(state).com
    rates = np.where(np.arange(robot.na) % 2, 3., 8.)
    vector = PriorityContactWBC(robot, state, posture_rate=rates, posture_radius=.05)
    rates.fill(0.)
    with pytest.raises(ValueError):
        vector.posture_rate.setflags(write=True)
    vector.reset()
    problem = vector.formulate(state, target).problem
    start = vector._bounds_start+6
    for rate in (3., 8.):
        fixed = PriorityContactWBC(robot, state, posture_rate=rate, posture_radius=.05)
        other = fixed.formulate(state, target).problem
        indices = start+np.flatnonzero(vector.posture_rate == rate)
        assert indices.size
        np.testing.assert_array_equal(problem.lower[indices], other.lower[indices])
        np.testing.assert_array_equal(problem.upper[indices], other.upper[indices])
    assert problem.upper[start] > problem.upper[start+1]
    result = vector.solve(state, target)
    assert result.violation <= 1e-7
    assert result.command.torque.shape == (robot.na,)


def test_invalid_joint_rate_vectors(stance):
    robot, state = stance
    target = robot.terms(state).com
    for value in (0., -1., np.nan, np.inf, 401., 1.e-300):
        rates = np.full(robot.na, 4.)
        rates[-1] = value
        with pytest.raises(ValueError, match="posture_rate"):
            RobustContactWBC(robot, state, posture_rate=rates).formulate(state, target)
    for rates in (np.ones(robot.na, dtype=bool), np.ones((robot.na, 1)),
                  np.ones(robot.na, dtype=complex), np.ones(robot.na-1)):
        with pytest.raises(ValueError, match="posture_rate"):
            RobustContactWBC(robot, state, posture_rate=rates)


def test_contact_trial_maps_rate_overrides_by_name_and_reports_model_order():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    overrides = [("right_knee_joint", 3.), ("left_knee_joint", "4")]
    row = trial("priority", steps=6, posture_rate=8., joint_rates=overrides)
    assert row["completed_steps"] == 6
    rates = dict(zip(row["joint_names"], row["posture_rate_per_s"], strict=True))
    assert rates.pop("right_knee_joint") == 3. and rates.pop("left_knee_joint") == 4.
    assert len(rates) == 17 and set(rates.values()) == {8.}
    json.dumps(row, allow_nan=False)
    for bad in (overrides*2, [("root_joint", 4.)], [("unknown", 4.)]):
        with pytest.raises(ValueError, match="actuated joint"):
            trial("priority", steps=1, posture_rate=8., joint_rates=bad)
    with pytest.raises(ValueError, match="scalar posture_rate"):
        trial("priority", steps=1, joint_rates=overrides)


def test_contact_trial_reports_only_complete_motion_cycles(monkeypatch):
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import DynamicsDemo, trial

    monkeypatch.setattr(DynamicsDemo, "duration", .25)
    frames = []
    report = trial("robust", amplitude=0., steps=105, push_start=.05, frames=frames)
    assert report["completed_steps"] == 105
    errors = np.array([frame["error"] for frame in frames[1:101]]).reshape(2, 50)
    np.testing.assert_allclose(report["cycle_com_rms_mm"],
                               np.sqrt((errors**2).mean(axis=1)), atol=1.e-5)


@pytest.mark.parametrize("epsilon, fallback", [(1., False), (1.5e-4, True), (1.e-5, True)])
def test_force_response_uses_rank_aware_fallback_near_dependent_contacts(monkeypatch, epsilon, fallback):
    from types import SimpleNamespace
    from wholebodyx.contact_wbc import _response

    jacobian = np.array([[0., 1., 0.], [0., 1., epsilon]])
    terms = SimpleNamespace(mass=np.eye(3), contact_jacobian=jacobian)
    system = np.block([[terms.mass, -jacobian.T], [jacobian, np.zeros((2, 2))]])
    expected, _, rank, _ = np.linalg.lstsq(system, np.eye(5, 3), rcond=1e-10)
    original = np.linalg.lstsq
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["rcond"])
        return original(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", record)
    if rank == 5:
        np.testing.assert_allclose(_response(terms, np.eye(3)), expected, atol=1.e-10)
    else:
        with pytest.raises(RuntimeError, match="unique"):
            _response(terms, np.eye(3))
    assert calls == ([1e-10] if fallback else [])


def test_force_response_checks_sum_of_residuals_across_all_directions(monkeypatch):
    from types import SimpleNamespace
    from wholebodyx import contact_wbc

    terms = SimpleNamespace(mass=np.eye(3), contact_jacobian=np.zeros((0, 3)))
    basis = np.eye(3)
    inaccurate = basis + .6e-8
    monkeypatch.setattr(contact_wbc, "_forward_full_rank_solution", lambda *_: inaccurate)
    np.testing.assert_array_equal(contact_wbc._response(terms, basis), basis)
    monkeypatch.setattr(np.linalg, "lstsq", lambda *args, **kwargs: (inaccurate, None, 3, None))
    with pytest.raises(RuntimeError, match="unreliable"):
        contact_wbc._response(terms, basis)


def test_contact_rate_sweep_pairs_the_same_forces_and_replays_profiles(monkeypatch, tmp_path):
    pytest.importorskip("pinocchio")
    import compare_contact_rates as sweep

    cases = list(sweep.scenarios())
    assert len(cases) == 96
    np.testing.assert_array_equal(cases[0]["push"], [-1., -5., -3.])
    assert cases[0]["push_start"] == pytest.approx(2.34)
    for scenario in cases:
        assert np.all(abs(scenario["push"]) <= scenario["budget"])
        assert .03 <= scenario["amplitude"] <= .05
        assert 0 <= scenario["push_start"] <= 7.8
    original = sweep.trial
    monkeypatch.setattr(sweep, "trial", lambda *a, **kw: original(*a, **kw, steps=3))
    page = tmp_path/"profiles.html"
    rows = list(sweep.compare(0, cases[0], page))
    assert [r["profile"] for r in rows] == ["uniform5", "uniform8", "knees", "tight"]
    assert [r["torque_step_limit_Nm"] for r in rows] == [.5, .5, .5, .25]
    assert all(r["case"] == 0 and r["completed_steps"] == 3 for r in rows)
    assert all(r["push_N"] == [-1., -5., -3.] for r in rows)
    assert all(r["posture_rate_per_s"].count(3.) == 2 for r in rows[2:])
    data = page.read_text(encoding="utf8").split('id="data">')[1].split("</script>")[0]
    assert [run["report"] for run in json.loads(data)["runs"]] == rows


def test_contact_trial_mpc_interval_and_guard():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    row = trial("robust", steps=42, reference="mpc", periodic_feedback=.1, replan_period=.05)
    assert row["replans"] == 5 and row["replan_period_s"] == .05
    with pytest.raises(ValueError, match="replan"):
        trial("robust", steps=2, reference="mpc", replan_period=0.)
    with pytest.raises(ValueError, match="requires the mpc reference"):
        trial("robust", steps=2, replan_period=.05)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_acceleration_bias_corrects_only_the_nominal_task(stance, kind):
    robot, initial = stance
    dt = .005
    target = robot.terms(initial).com
    caps = np.array([.02, .03, 0.])
    options = {"com_radius": .01} if kind is TubeContactWBC else {}
    directions = np.eye(robot.nv, 3)*.1
    options.update(force_basis=directions, posture_rate=8., posture_radius=.5)
    plain = kind(robot, initial, **options)
    controller = kind(robot, initial, com_bias_limit=caps, **options)
    caps.fill(0.)
    first = controller.solve(initial, target, dt)
    np.testing.assert_allclose(first.command.torque, plain.solve(initial, target, dt).command.torque)
    disturbance = np.r_[.35, -.25, .1, np.zeros(robot.nv-3)]
    measured = robot.integrate(initial, first.acceleration+disturbance, dt)
    regular = plain.formulate(measured, target, .01)
    expected = np.clip(regular.terms.com_jacobian @ disturbance, [-.02, -.03, 0.], [.02, .03, 0.])
    np.testing.assert_allclose(expected, [.02, -.03, 0.])
    corrected = controller.formulate(measured, target, .01)
    p, q = regular.problem, corrected.problem
    for field in ("constraint", "lower", "upper", "hessian"):
        np.testing.assert_array_equal(getattr(p, field), getattr(q, field))
    diff = np.zeros(len(p.gradient))
    diff[:robot.nv] = 1000.*regular.terms.com_jacobian.T @ expected
    np.testing.assert_allclose(q.gradient-p.gradient, diff, atol=1e-12)
    if kind is PriorityContactWBC:
        _, original = plain.formulate_levels(measured, target, .01)
        _, shifted = controller.formulate_levels(measured, target, .01)
        np.testing.assert_allclose(shifted, original-expected, atol=1e-12)
    # A missed tick must not be interpreted as an acceleration measurement.
    late = DynamicsState(measured.q, measured.v, measured.stamp+dt)
    np.testing.assert_allclose(controller.formulate(late, target, .01).problem.gradient, p.gradient)
    if kind is TubeContactWBC:
        with pytest.raises(RuntimeError):
            controller.solve(measured, target+[0., 1., 0.], .01)
    # Neither inspecting another time nor an unsuccessful solve advances history.
    near = DynamicsState(measured.q, measured.v, np.nextafter(dt, 1.))
    np.testing.assert_allclose(controller.formulate(near, target, .01).problem.gradient, q.gradient)
    controller.reset()
    np.testing.assert_allclose(controller.formulate(measured, target, .01).problem.gradient, p.gradient)


@pytest.mark.parametrize("bad", [-1., True, np.nan, np.inf, [1., 2.], [1., 2., -1.]])
def test_invalid_bias_caps(stance, bad):
    with pytest.raises(ValueError, match="com_bias_limit"):
        RobustContactWBC(*stance, com_bias_limit=bad)


def test_push_duration_and_bias_compensation_in_closed_loop():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    for value in (0., -.1, .006, 1.e-15, 9., np.inf, np.nan):
        with pytest.raises(ValueError, match="push_duration"):
            trial("priority", steps=1, push_duration=value)
    with pytest.raises(ValueError, match="push_duration"):
        trial("priority", steps=1, push_start=7.95, push_duration=.1)
    rows = [trial("priority", reference="mpc", amplitude=.05, steps=160, push=(0., 5., 0.),
                  push_start=0., push_duration=8., com_bias_limit=cap, periodic_feedback=.1,
                  torque_step_limit=.25, torque_step_weight=.1) for cap in (None, .2)]
    for row in rows:
        assert row["completed_steps"] == 160 and row["push_duration_s"] == 8.
        assert row["max_torque_change_Nm"] <= .25+1e-8
        assert row["max_forward_cone_violation"] < 1e-7
    assert rows[1]["com_bias_limit_m_s2"] == .2
    assert rows[1]["com_rms_mm"] < rows[0]["com_rms_mm"]*.2


def test_filtered_acceleration_bias_tracks_only_successful_intervals(stance):
    robot, state = stance
    target = robot.terms(state).com
    plain = PriorityContactWBC(robot, state)
    feedback = PriorityContactWBC(robot, state, com_bias_limit=.1, com_bias_alpha=.25)
    estimate = np.zeros(3)
    for i, step in enumerate((.005, .007, .005)):
        _, original = plain.formulate_levels(state, target, step)
        for _ in range(2):
            _, corrected = feedback.formulate_levels(state, target, step)
            np.testing.assert_allclose(original-corrected, estimate, atol=1e-12)
        command = feedback.solve(state, target, step)
        residual = np.zeros(robot.nv)
        residual[1] = .08 if i == 0 else 0.
        state = robot.integrate(state, command.acceleration+residual, step)
        estimate = .75*estimate + .25*robot.terms(state).com_jacobian @ residual
        assert estimate[1] > .01
    late = DynamicsState(state.q, state.v, state.stamp+.01)
    _, original = plain.formulate_levels(late, target)
    _, corrected = feedback.formulate_levels(late, target)
    np.testing.assert_array_equal(original, corrected)
    command = feedback.solve(late, target)
    next_state = robot.integrate(late, command.acceleration, .005)
    _, original = plain.formulate_levels(next_state, target)
    _, corrected = feedback.formulate_levels(next_state, target)
    np.testing.assert_allclose(original, corrected, atol=1e-12)


@pytest.mark.parametrize("alpha", [0., -1., 1.01, False, np.nan, np.inf, [.5]])
def test_invalid_acceleration_filter(stance, alpha):
    with pytest.raises(ValueError, match="com_bias_alpha"):
        RobustContactWBC(*stance, com_bias_limit=.2, com_bias_alpha=alpha)


def test_bias_filter_requires_explicit_cap(stance):
    with pytest.raises(ValueError, match="com_bias_limit"):
        TubeContactWBC(*stance, com_radius=.01, com_bias_alpha=.2)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
@pytest.mark.parametrize("rate", [None, 8.])
def test_joint_velocity_error_intersects_both_endpoints_without_changing_dynamics(stance, kind, rate):
    robot, initial = stance
    options = dict(posture_radius=.05, posture_rate=rate)
    if kind is TubeContactWBC:
        options["com_radius"] = .04
    nominal = kind(robot, initial, **options)
    error = np.linspace(.001, .015, robot.na)
    guarded = kind(robot, initial, joint_velocity_error=error.copy(), **options)
    q = initial.q.copy()
    q[7:9] += [.0499, -.0499]
    v = initial.v.copy()
    v[6:8] = [.011, -.012]
    state = DynamicsState(q, v)
    target = robot.terms(state).com
    base = nominal.formulate(state, target).problem
    bounded = guarded.formulate(state, target).problem
    start = guarded._bounds_start + 6
    joints = slice(start, start+robot.na)
    outside = np.r_[:start, start+robot.na:len(base.lower)]
    for field in ("constraint", "hessian", "gradient"):
        np.testing.assert_array_equal(getattr(base, field), getattr(bounded, field))
    for sign, field in ((-1, "lower"), (1, "upper")):
        endpoint = v.copy()
        endpoint[6:] += sign*error
        exact = nominal.formulate(DynamicsState(q, endpoint), target).problem
        limits = getattr(bounded, field)
        np.testing.assert_array_equal(limits[joints], getattr(exact, field)[joints])
        np.testing.assert_array_equal(limits[outside], getattr(base, field)[outside])
        assert np.any(limits[joints] != getattr(base, field)[joints])


def test_joint_velocity_error_reserves_next_speed_and_can_be_infeasible(stance):
    robot, initial = stance
    v = initial.v.copy()
    v[6:8] = [1.99, -1.99]
    state = DynamicsState(initial.q, v)
    target = robot.terms(state).com
    controller = PriorityContactWBC(robot, initial, joint_velocity_error=.015)
    problem = controller.formulate(state, target, .005).problem
    start = controller._bounds_start + 6
    assert problem.upper[start] == pytest.approx(-1.)
    assert problem.lower[start+1] == pytest.approx(1.)
    tight = PriorityContactWBC(robot, initial, posture_radius=.00001, joint_velocity_error=.015)
    with pytest.raises(RuntimeError, match="inconsistent"):
        tight.solve(initial, target)
    assert tight.previous is None


def test_joint_velocity_error_validation_and_reset(stance):
    robot, initial = stance
    for value in (np.inf, np.nan, -1., False, 1j, np.ones(robot.na+1)):
        with pytest.raises(ValueError, match="joint_velocity_error"):
            RobustContactWBC(robot, initial, joint_velocity_error=value)
    error = np.full(robot.na, .01)
    ctl = RobustContactWBC(robot, initial, joint_velocity_error=error)
    error.fill(0.)
    ctl.reset()
    np.testing.assert_array_equal(ctl.joint_velocity_error, .01)
    with pytest.raises(ValueError):
        ctl.joint_velocity_error.setflags(write=True)


def test_contact_velocity_noise_changes_observations_only(stance):
    from compare_contact_wbc import _JointMeasurements, trial

    robot, initial = stance
    plant = FixedContactSimulator(robot, initial, .005)
    noise = np.full((2, robot.na), .003)
    positions = np.full_like(noise, 1e-6)
    sensor = _JointMeasurements(plant, noise, 2, robot.na, positions)
    measured = sensor.read()
    np.testing.assert_array_equal(measured.q[:7], initial.q[:7])
    np.testing.assert_array_equal(measured.q[7:], initial.q[7:]+positions[0])
    np.testing.assert_array_equal(plant.read().q, initial.q)
    np.testing.assert_array_equal(measured.v[:6], initial.v[:6])
    np.testing.assert_array_equal(measured.v[6:], initial.v[6:]+noise[0])
    np.testing.assert_array_equal(plant.read().v, initial.v)
    for bad in (noise[:, :-1], noise[:1], noise*float("inf"), noise.astype(complex)):
        with pytest.raises(ValueError, match="joint_velocity_noise"):
            _JointMeasurements(plant, bad, 2, robot.na)
        with pytest.raises(ValueError, match="joint_position_noise"):
            _JointMeasurements(plant, None, 2, robot.na, bad)
    kwargs = dict(steps=2, posture_radius=.5, posture_rate=8.)
    base = trial("priority", **kwargs)
    zero = trial("priority", **kwargs, joint_velocity_noise=noise*0., joint_velocity_error=0.)
    assert zero.pop("joint_velocity_error_rad_s") == 0.
    assert base == zero


def test_noise_comparison_pairs_the_same_sensor_samples(monkeypatch):
    pytest.importorskip("pinocchio")
    import compare_contact_noise as script

    samples = []

    def record(backend, **kwargs):
        samples.append(kwargs["joint_velocity_noise"].copy())
        return dict(completed_steps=1, peak_joint_change_rad=.50001)

    monkeypatch.setattr(script, "trial", record)
    rows = list(script.compare(2))
    assert [x["joint_velocity_error_rad_s"] for x in rows] == [None, .015]*3
    assert all(x["posture_excess_rad"] == pytest.approx(.00001) for x in rows)
    assert all(np.array_equal(x, samples[0]) for x in samples)
    assert np.array_equal(samples[0], script.scenario(2)["joint_velocity_noise"])
    assert not np.array_equal(samples[0], script.scenario(3)["joint_velocity_noise"])


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_position_observer_updates_only_the_nominal_com_task(stance, kind):
    robot, state = stance
    dt, gain = .005, .4
    options = dict(posture_radius=.5, posture_rate=8., joint_velocity_error=.015,
                   force_basis=np.eye(robot.nv, 3)*.1)
    if kind is TubeContactWBC:
        options["com_radius"] = .01
    caps = np.array([0., .03, .2])
    plain = kind(robot, state, **options)
    observed = kind(robot, state, com_bias_limit=caps, com_observer_gain=gain, **options)
    target = robot.terms(state).com
    first = observed.solve(state, target, dt)
    raw = plain.solve(state, target, dt)
    np.testing.assert_array_equal(first.command.torque, raw.command.torque)
    # Force a position innovation and a separate velocity measurement error.
    following = robot.integrate(state, first.acceleration, dt)
    q, v = following.q.copy(), following.v.copy()
    q[:3] += [1.e-5, 5.e-5, -3.e-6]
    v[6:] += .003
    measured = DynamicsState(q, v, dt)
    terms = robot.terms(measured)
    prev = first.terms
    acc = prev.com_jacobian @ first.acceleration + prev.com_drift
    delta = terms.com - (prev.com + dt*prev.com_velocity + .5*dt**2*acc)
    est_v = prev.com_velocity + dt*acc + 1.5*gain**2*(2-gain)*delta/dt
    bias = np.clip(gain**3*delta/dt**2, -caps, caps)
    correction = np.clip(bias+16*(est_v-terms.com_velocity), -caps, caps)
    assert correction[0] == 0. and correction[1] == caps[1]
    assert 0. < abs(correction[2]) < caps[2]
    p = plain.formulate(measured, target, .008).problem
    for _ in range(2):
        r = observed.formulate(measured, target, .008).problem
        for field in ("hessian", "constraint", "lower", "upper"):
            np.testing.assert_array_equal(getattr(p, field), getattr(r, field))
        diff = np.zeros_like(p.gradient)
        diff[:robot.nv] = 1000.*terms.com_jacobian.T @ correction
        np.testing.assert_allclose(r.gradient-p.gradient, diff, atol=2.e-10)
    if kind is PriorityContactWBC:
        _, nominal = plain.formulate_levels(measured, target)
        _, adjusted = observed.formulate_levels(measured, target)
        np.testing.assert_allclose(adjusted, nominal-correction, atol=1.e-11)
    if kind is TubeContactWBC:
        with pytest.raises(RuntimeError):
            observed.solve(measured, target+[0., 1., 0.])
        np.testing.assert_array_equal(observed.formulate(measured, target, .008).problem.gradient,
                                      r.gradient)
    late = DynamicsState(q, v, 2*dt)
    np.testing.assert_array_equal(observed.formulate(late, target, .008).problem.gradient, p.gradient)
    observed.reset()
    np.testing.assert_array_equal(observed.formulate(measured, target, .008).problem.gradient, p.gradient)


def test_position_observer_tracks_constant_unmodelled_acceleration(stance):
    robot, initial = stance
    gain, h = .4, .005
    controller = PriorityContactWBC(robot, initial, com_bias_limit=.2, com_observer_gain=gain)
    target = robot.terms(initial).com
    state = initial
    for _ in range(40):
        outcome = controller.solve(state, target, h)
        # An independent unmodelled acceleration in the free flyer's lateral direction.
        a = outcome.acceleration.copy()
        a[1] += .06
        state = robot.integrate(state, a, h)
    _, v, bias = controller._observer_state(state, robot.terms(state))
    assert bias[1] == pytest.approx(.06, abs=1.e-3)
    np.testing.assert_allclose(v, robot.terms(state).com_velocity, atol=2.e-5)


def test_position_observer_requires_a_cap_and_excludes_velocity_differencing(stance):
    for invalid in (True, -1., 0., [1.], np.inf, np.nan, 1.01):
        with pytest.raises(ValueError, match="com_observer_gain"):
            RobustContactWBC(*stance, com_observer_gain=invalid, com_bias_limit=.1)
    with pytest.raises(ValueError, match="com_bias_limit"):
        PriorityContactWBC(*stance, com_observer_gain=.2)
    with pytest.raises(ValueError, match="com_bias_alpha"):
        TubeContactWBC(*stance, com_radius=.01, com_bias_limit=.2, com_bias_alpha=.5,
                       com_observer_gain=.25)


@pytest.mark.parametrize("study", ["observer", "preview", "kalman"])
def test_observer_comparison_pairs_sensor_data_and_preserves_the_plant(monkeypatch, study, tmp_path):
    pytest.importorskip("pinocchio")
    import compare_contact_observer as sweep

    samples = []
    original = sweep.trial

    def short(backend, **options):
        samples.append((options["joint_velocity_noise"], options["joint_position_noise"]))
        for key in ("joint_velocity_noise", "joint_position_noise"):
            options[key] = options[key][:22]
        return original(backend, **options, steps=22)

    monkeypatch.setattr(sweep, "trial", short)
    page = tmp_path/"observer.html"
    rows = list(sweep.compare(2, 1.e-6, preview=study == "preview", kalman=study == "kalman", html=page))
    content = page.read_text(encoding="utf8").split('id="data">')[1].split("</script>")[0]
    runs = json.loads(content)["runs"]
    assert [r["report"] for r in runs] == rows
    assert all(r["frames"][-1]["step"] == 22 for r in runs)
    profiles = {"observer": sweep.PROFILES, "preview": sweep.PREVIEW_PROFILES,
                "kalman": sweep.KALMAN_PROFILES}[study]
    assert [r["profile"] for r in rows] == list(profiles)
    for row, (velocity, position) in zip(rows, samples, strict=True):
        np.testing.assert_array_equal(velocity, samples[0][0])
        np.testing.assert_array_equal(position, samples[0][1])
        assert row["completed_steps"] == 22 and row["replans"] == 2
        assert row["posture_excess_rad"] == 0.
        assert 0. < row["peak_position_noise_rad"] < 1.e-5
        config = profiles[row["profile"]]
        assert row["study"] == study
        assert row.get("com_kalman_alpha") == config.kalman_alpha
        assert row.get("com_observer_gain") == config.gain
        assert row["periodic_velocity_feedback"] == config.velocity_feedback
        assert row["torque_step_weight"] == config.torque_weight
        assert row.get("com_tracking_rate_per_s") == config.tracking_rate
        assert row.get("jerk_preview", False) == config.jerk_preview
        if not config.velocity_feedback:
            assert row["max_replan_velocity_jump_mm_s"] == pytest.approx(0., abs=1.e-9)
        json.dumps(row, allow_nan=False)
    with pytest.raises(ValueError, match="requires the mpc reference"):
        original("priority", steps=2, periodic_velocity_feedback=.1)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_discrete_com_tracking_rate_changes_cost_only_and_reuses_velocity_gain(stance, kind):
    robot, initial = stance
    rate = 20.
    extras = dict(com_radius=.01, com_rate=8.) if kind is TubeContactWBC else {}
    observed = kind(*stance, com_tracking_rate=rate, com_observer_gain=.4, com_bias_limit=.2, **extras)
    original = kind(*stance, **extras)
    assert observed.com_tracking_rate == rate and original.com_tracking_rate is None
    p = robot.terms(initial).com
    first = observed.solve(initial, p, .005)
    following = robot.integrate(initial, first.acceleration, .005)
    v = following.v.copy()
    v[0] += .002
    state = DynamicsState(following.q, v, following.stamp)
    terms = robot.terms(state)
    target = p + [.002, -.001, 0.]
    velocity = np.array([0., .003, .001])
    for dt in (.005, .01):
        # Repeated discrete eigenvalue under a constant command over dt.
        pole = (2.-rate*dt)/(2.+rate*dt)
        kp = (1.-pole)**2/dt**2
        kd = (1.-pole**2)/dt+.5*dt*kp
        old = original.formulate(state, target, dt, target_velocity=velocity).problem
        new = observed.formulate(state, target, dt, target_velocity=velocity).problem
        for key in ("constraint", "lower", "upper", "hessian"):
            np.testing.assert_array_equal(getattr(new, key), getattr(old, key))
        _, estimated, bias = observed._observer_state(state, terms)
        correction = np.clip(bias+kd*(estimated-terms.com_velocity), -.2, .2)
        assert .05 < abs(correction[0]) < .2
        delta = ((kp-60.)*(target-terms.com)+(kd-16.)*(velocity-terms.com_velocity)-correction)
        np.testing.assert_allclose((new.gradient-old.gradient)[:robot.nv],
                                   -1000.*terms.com_jacobian.T @ delta, atol=1.e-9)
        if kind is PriorityContactWBC:
            _, rhs = observed.formulate_levels(state, target, dt, target_velocity=velocity)
            np.testing.assert_allclose(rhs, kp*(target-terms.com)+kd*(velocity-terms.com_velocity)
                                       -terms.com_drift-correction, atol=1.e-10)
    for bad in (False, .0, -1., [8.], np.inf, np.nan):
        with pytest.raises(ValueError, match="com_tracking_rate"):
            kind(*stance, com_tracking_rate=bad, **extras)
    with pytest.raises(ValueError, match="com_tracking_rate"):
        kind(*stance, com_tracking_rate=201., **extras).formulate(initial, p, .01)


@pytest.mark.parametrize("alpha", [.08, .34, .41, .55, .9])
def test_kalman_observer_matches_independent_riccati_solution_and_recovers_bias(stance, alpha):
    from scipy.linalg import solve_discrete_are

    robot, state = stance
    wbc = PriorityContactWBC(*stance, com_bias_limit=.2, com_kalman_alpha=alpha)
    # In units [p, h*v, h²*b], use unit measurement noise variance.
    F = np.array([[1., 1., .5], [0., 1., 1.], [0., 0., 1.]])
    H = np.array([[1., 0., 0.]])
    s = np.sqrt(1.-alpha)
    ratio = (2.*(1.-s)**3/(s*(1.+s)))**2
    P = solve_discrete_are(F.T, H.T, np.diag([0., 0., ratio]), np.eye(1))
    np.testing.assert_allclose(wbc._observer_gains, P[:, 0]/(1.+P[0, 0]), rtol=1.e-9)
    target = robot.terms(state).com
    for _ in range(180):
        result = wbc.solve(state, target)
        a = result.acceleration.copy()
        a[1] += .04
        state = robot.integrate(state, a, .005)
    _, _, bias = wbc._observer_state(state, robot.terms(state))
    assert bias[1] == pytest.approx(.04, abs=.003)
    wbc.reset()
    assert wbc._com_prediction is None


def test_kalman_observer_validation(stance):
    for bad in (False, [1.], -1., 0., 1., np.inf, np.nan):
        with pytest.raises(ValueError, match="com_kalman_alpha"):
            RobustContactWBC(*stance, com_bias_limit=.1, com_kalman_alpha=bad)
    with pytest.raises(ValueError, match="com_kalman_alpha"):
        RobustContactWBC(*stance, com_observer_gain=.4, com_bias_limit=.1, com_kalman_alpha=.34)
    with pytest.raises(ValueError, match="com_bias_alpha"):
        TubeContactWBC(*stance, com_radius=.02, com_bias_alpha=.4, com_bias_limit=.1, com_kalman_alpha=.34)
    with pytest.raises(ValueError, match="com_bias_limit"):
        RobustContactWBC(*stance, com_kalman_alpha=.34)


def test_crossed_projection_repairs_jointly_crossed_bounds_and_rechecks_conflicts(stance):
    from wholebodyx.contact_wbc import _crossed_start

    rows = np.array([[1., 0.], [0., 1.], [1., 1.]])
    room = np.array([-.2, -.1, -.3])
    guess = np.array([.8, .1])
    result = _crossed_start(rows, room, guess)
    np.testing.assert_allclose(result, [-.2, -.1], atol=1.e-12)
    np.testing.assert_array_equal(guess, [.8, .1])
    # A warm guess and inconsistent rows cannot manufacture feasibility.
    impossible = ScaledContactQP(np.eye(2), np.zeros(2), np.array([[1., 0.], [-1., 0.]]),
                                 np.full(2, -np.inf), np.array([-.1, -.1]))
    from wholebodyx.constrained_wbc import _Infeasible
    with pytest.raises(_Infeasible):
        _project_contact(impossible, None, None, (guess, None))
    for invalid in (None, True, "cold", ["active"]):
        with pytest.raises(ValueError, match="projection_start"):
            RobustContactWBC(*stance, projection_start=invalid)
    assert TubeContactWBC(*stance, com_radius=.01, projection_start="crossed").projection_start == "crossed"


def test_independent_tube_rates_validate_at_control_period(stance):
    robot, state = stance
    target = robot.terms(state).com
    with pytest.raises(ValueError, match="requires posture_rate"):
        RobustContactWBC(robot, state, posture_decay_rate=10.)
    for key in ("com_decay_rate", "posture_decay_rate"):
        for bad in (0., -1., True, [4.], np.nan, np.inf, 401., 1.e-30):
            with pytest.raises(ValueError, match=key):
                TubeContactWBC(robot, state, com_radius=.004, posture_rate=8.,
                               **{key: bad}).formulate(state, target, .005)


@pytest.mark.parametrize("dt", [.001, .005, .02])
def test_two_poles_preserve_position_and_filtered_velocity_bands(dt):
    from wholebodyx.contact_wbc import _contraction_gains

    rate = np.array([3., 8., 2./dt])
    for decay in (2., 24., 2./dt):
        kp, kd = _contraction_gains(rate, dt, "posture_rate", decay)
        rho = (1.-.5*decay*dt)/(1.+.5*decay*dt)
        for e, z, w in product((-.35, .35), repeat=3):
            v = rate*(z-e)
            dv = dt*(kp*(w-e)-kd*v)
            pos = e+dt*(v+.5*dv)
            filtered = pos+(v+dv)/rate
            np.testing.assert_allclose(filtered, rho*z+(1.-rho)*w, atol=1.e-12)
            assert np.max(np.abs(pos)) <= .35+1.e-12
            assert np.max(np.abs(filtered)) <= .35+1.e-12


def test_fixed_contact_velocity_estimator_respects_base_and_nullspace(stance):
    from wholebodyx import estimate_fixed_contact_velocity

    robot, initial = stance
    velocity = np.random.default_rng(8).normal(0., .01, robot.nv)
    state = DynamicsState(initial.q, velocity, .025)
    jac = robot.terms(state).contact_jacobian
    joints = jac[:, 6:]
    damping = .02
    fitted = estimate_fixed_contact_velocity(robot, state, damping=damping)
    assert fitted.stamp == state.stamp
    np.testing.assert_array_equal(fitted.q, state.q)
    np.testing.assert_array_equal(fitted.v[:6], velocity[:6])
    np.testing.assert_array_equal(state.v, velocity)
    correction = fitted.v[6:]-velocity[6:]
    # Independently check optimality and the unobservable joint directions.
    gradient = joints.T @ (jac @ fitted.v) + damping**2*correction
    np.testing.assert_allclose(gradient, 0., atol=1.e-12)
    null = np.linalg.svd(joints)[2][np.linalg.matrix_rank(joints):]
    np.testing.assert_allclose(null @ correction, 0., atol=1.e-12)
    assert np.linalg.norm(jac @ fitted.v) < np.linalg.norm(jac @ velocity)
    for bad in (0., -1., np.nan, np.inf, True, [1.]):
        with pytest.raises(ValueError, match="damping"):
            estimate_fixed_contact_velocity(robot, state, damping=bad)


def test_contact_velocity_estimator_uses_no_plant_velocity_or_future_noise(stance):
    from compare_contact_wbc import _JointMeasurements, trial

    robot, initial = stance
    noisy = np.full((3, robot.na), .003)
    plant = FixedContactSimulator(robot, initial)
    first = _JointMeasurements(plant, noisy, 3, robot.na, damping=.003).read()
    shifted = initial.v.copy()
    shifted[6:] += .001
    other = FixedContactSimulator(robot, DynamicsState(initial.q, shifted))
    changed = noisy.copy()
    changed[0] -= .001
    changed[1:] += .25
    second = _JointMeasurements(other, changed, 3, robot.na, damping=.003).read()
    np.testing.assert_allclose(second.v, first.v, atol=1.e-14)
    np.testing.assert_array_equal(plant.read().v, initial.v)
    row = trial("tube", steps=3, contact_velocity_damping=.003, joint_velocity_noise=noisy,
                posture_rate=8., posture_decay_rate=32., com_decay_rate=24.)
    assert row["status"] == "completed"
    assert row["posture_decay_rate_per_s"] == 32. and row["com_decay_rate_per_s"] == 24.
    assert row["contact_velocity_damping"] == .003
    assert 0. < row["peak_measured_velocity_error_rad_s"] < .015


def test_tube_comparison_pairs_cycles_and_measures_simulated_errors(monkeypatch, tmp_path):
    pytest.importorskip("pinocchio")
    import compare_contact_tube as study

    original = study.trial
    pairs = []

    def short(backend, **options):
        assert options["steps"] == 3200
        options["steps"] = 12
        if "joint_velocity_noise" in options:
            pairs.append((options["joint_velocity_noise"], options["joint_position_noise"]))
            for key in ("joint_velocity_noise", "joint_position_noise"):
                options[key] = options[key][:12]
        return original(backend, **options)

    monkeypatch.setattr(study, "trial", short)
    page = tmp_path/"tube.html"
    rows = list(study.compare(2, cycles=2, html=page))
    payload = page.read_text(encoding="utf8").split('id="data">')[1].split("</script>")[0]
    assert [run["report"] for run in json.loads(payload)["runs"]] == rows
    assert [row["profile"] for row in rows] == list(study.PROFILES)
    for row, pair in zip(rows, pairs, strict=True):
        for samples, reference in zip(pair, pairs[0], strict=True):
            np.testing.assert_array_equal(samples, reference)
            assert not np.array_equal(samples[:1600], samples[1600:])
        assert row["completed_steps"] == 12
        assert row["posture_radius_rad"] == .35 and row["posture_rate_per_s"].count(3.) == 2
        assert row["peak_filtered_joint_change_rad"] <= .35
        assert max(row["filtered_reference_axis_peak_mm"]) <= 4.
    clean = list(study.compare(2, cycles=2, clean=True))
    assert len(pairs) == len(rows)
    assert all("contact_velocity_damping" not in row for row in clean)
    for cycles in (True, 0, 1.5, 13):
        with pytest.raises(ValueError, match="cycles"):
            list(study.compare(2, cycles=cycles))
    validation = list(study.compare(2, cycles=2, validation=True))
    assert [r["profile"] for r in validation] == list(study.VALIDATION)
    assert validation[-1]["com_radius_m"] == .00398
    assert validation[-2]["com_radius_m"] == .004
    for j in range(2):
        assert not np.array_equal(pairs[0][j], pairs[-1][j])
        np.testing.assert_array_equal(pairs[-1][j], pairs[-2][j])
    with pytest.raises(ValueError, match="only one"):
        list(study.compare(2, validation=True, clean=True))
    tracking = list(study.compare(2, cycles=2, tracking=True))
    assert [r["profile"] for r in tracking] == list(study.TRACKING)
    for row in tracking:
        assert row["study"] == "tube_tracking" and row["com_radius_m"] == .00398
        short_period = row["profile"].startswith("half")
        assert row["replan_period_s"] == (.05 if short_period else .1)
        assert row["replans"] == (2 if short_period else 1)
        assert (1.-row["periodic_feedback"])**(2 if short_period else 1) == pytest.approx(.9)
        assert row["joint_velocity_error_rad_s"] == (.015 if row["profile"] == "buffered" else .018)
    sensors = list(study.compare(2, cycles=2, sensors=50))
    assert [r["profile"] for r in sensors] == list(study.SENSORS)
    for row in sensors:
        assert row["position_sigma_rad"] == pytest.approx(50.e-6)
        if row["profile"].startswith("pose"):
            assert row["contact_position_damping"] == .01
            assert row["peak_measured_position_error_rad"] > 0.
        else:
            assert "contact_position_damping" not in row
    np.testing.assert_array_equal(pairs[-1][1], pairs[-2][1])
    np.testing.assert_array_equal(pairs[-1][1], 5.*pairs[-5][1])
    with pytest.raises(ValueError, match="sensors"):
        list(study.compare(2, sensors=-1))
    margins = list(study.compare(2, cycles=2, margins=True))
    assert [r["profile"] for r in margins] == list(study.MARGINS)
    assert all(r["case"] == 194 and r["position_sigma_rad"] == pytest.approx(1.e-4) for r in margins)
    assert [r["contact_reserve"] for r in margins] == [.02, .02, .025, .025]
    np.testing.assert_array_equal(pairs[-1][1], pairs[-4][1])
    assert not np.array_equal(pairs[-1][1], pairs[-5][1])
    fused = list(study.compare(2, cycles=2, fusion=100))
    assert [r["profile"] for r in fused] == list(study.FUSION)
    assert [r["encoder_fusion"] for r in fused] == [False, True, False, True]
    for row, pair in zip(fused, pairs[-4:], strict=True):
        assert row["case"] == 290 and row["study"] == "encoder_fusion"
        assert row["completed_steps"] == 12
        assert 0. < row["rms_measured_position_error_rad"] <= row["peak_measured_position_error_rad"]
        assert 0. < row["rms_measured_velocity_error_rad_s"] <= row["peak_measured_velocity_error_rad_s"]
        for values, last in zip(pair, pairs[-1], strict=True):
            np.testing.assert_array_equal(values, last)
    transfer = list(study.compare(2, cycles=2, transfer=True))
    assert [r["profile"] for r in transfer] == list(study.TRANSFER)
    assert [r["com_reference_alpha"] for r in transfer] == [1., .2, .4, 1.]
    assert [r["replans"] for r in transfer] == [2, 2, 2, 6]
    for r in transfer:
        assert r["case"] == 386 and r["encoder_fusion"]
        assert (1.-r["periodic_feedback"])**(.1/r["replan_period_s"]) == pytest.approx(.9)
    adaptive = list(study.compare(2, cycles=2, adaptive=True))
    assert [r["profile"] for r in adaptive] == list(study.ADAPTIVE)
    for row in adaptive[1:]:
        assert row["case"] == 578 and row["study"] == "adaptive_replan"
        assert row["min_replan_period_s"] == .01
        assert 0 <= row["early_replans"] < row["replans"] <= 6
    for bad in (dict(transfer=True, fusion=10), dict(fusion=0), dict(fusion=100, margins=True), dict(fusion=10, sensors=10)):
        with pytest.raises(ValueError):
            list(study.compare(2, **bad))


def test_position_fit_uses_local_contact_errors_and_preserves_base(stance):
    from wholebodyx import estimate_fixed_contact_position

    robot, initial = stance
    anchors = robot.terms(initial).contact_poses
    rng = np.random.default_rng(8456)
    q = initial.q.copy()
    q[7:] += rng.normal(0., 1.e-4, robot.na)
    state = DynamicsState(q, rng.normal(0., .015, robot.nv), 1.25)

    def residual(measured):
        return np.concatenate([robot.pin.log6(pose.inverse()*anchor).vector
                               for pose, anchor in zip(robot.terms(measured).contact_poses, anchors)])

    damping = .01
    fitted = estimate_fixed_contact_position(robot, state, anchors, damping=damping)
    np.testing.assert_array_equal(fitted.q[:7], q[:7])
    np.testing.assert_array_equal(state.q, q)
    np.testing.assert_array_equal(fitted.v, state.v)
    assert fitted.stamp == state.stamp
    jac = robot.terms(state).contact_jacobian[:, 6:]
    correction = fitted.q[7:]-state.q[7:]
    gradient = jac.T @ (jac @ correction-residual(state))+damping**2*correction
    np.testing.assert_allclose(gradient, 0., atol=1.e-12)
    assert np.linalg.norm(residual(fitted)) < .1*np.linalg.norm(residual(state))
    np.testing.assert_allclose(residual(initial), 0., atol=1.e-14)
    reflection = robot.pin.SE3(np.diag([1., -1., 1.]), np.zeros(3))
    for invalid in (anchors[:1], [None, anchors[1]], [reflection, anchors[1]]):
        with pytest.raises(ValueError, match="anchor"):
            estimate_fixed_contact_position(robot, state, invalid, damping=damping)
    with pytest.raises(ValueError, match="damping"):
        estimate_fixed_contact_position(robot, state, anchors, damping=0.)


def test_measurement_kinematics_match_full_terms_and_own_snapshots(stance):
    robot, initial = stance
    rng = np.random.default_rng(1009)
    q = robot.pin.integrate(robot.model, initial.q, rng.normal(0., .08, robot.nv))
    state = DynamicsState(q, rng.normal(size=robot.nv), .01)
    expected = robot.terms(state)
    robot.terms(initial)
    jacobian, poses = robot.contact_kinematics(state)
    robot.contact_kinematics(initial)
    np.testing.assert_allclose(jacobian, expected.contact_jacobian, atol=1.e-14, rtol=0.)
    for actual, reference in zip(poses, expected.contact_poses):
        np.testing.assert_allclose(actual.homogeneous, reference.homogeneous, atol=1.e-14, rtol=0.)
    jacobian_only, skipped = robot.contact_kinematics(state, poses=False)
    np.testing.assert_array_equal(jacobian_only, jacobian)
    assert skipped is None


def test_soft_position_transfer_preserves_tube_and_commits_only_after_success(stance, monkeypatch):
    robot, state = stance
    dt, alpha = .005, .2
    position = robot.terms(state).com
    velocity = np.array([.002, -.001, 0.])
    acceleration = np.array([-.02, .01, 0.])
    options = dict(com_radius=.004, com_rate=8.)
    smooth = TubeContactWBC(robot, state, com_reference_alpha=alpha, **options)
    plain = TubeContactWBC(robot, state, **options)
    smooth.solve(state, position.tolist(), dt, target_velocity=velocity.tolist(),
                 target_acceleration=acceleration.tolist())
    predicted = position+dt*(velocity+.5*dt*acceleration)
    at_step = DynamicsState(state.q, state.v, dt)
    target = predicted + np.array([.0001, .0002, -.0001])
    raw = plain.formulate(at_step, target, dt)
    blended = smooth.formulate(at_step, target, dt)
    for key in ("hessian", "constraint", "lower", "upper"):
        np.testing.assert_array_equal(getattr(blended.problem, key), getattr(raw.problem, key))
    change = blended.problem.gradient-raw.problem.gradient
    kp, _ = smooth._com_task_gains(dt)
    expected = 1000.*kp*(1.-alpha)*raw.terms.com_jacobian.T @ (target-predicted)
    np.testing.assert_allclose(change[:robot.nv], expected, atol=1.e-12)
    np.testing.assert_array_equal(change[robot.nv:], 0.)

    def fail(*args):
        raise RuntimeError("rejected command")

    with monkeypatch.context() as patch:
        patch.setattr(smooth, "_solve_formulation", fail)
        with pytest.raises(RuntimeError, match="rejected"):
            smooth.solve(at_step, predicted, dt)
    np.testing.assert_array_equal(smooth.formulate(at_step, target, dt).problem.gradient,
                                  blended.problem.gradient)

    def immediate(current, goal):
        np.testing.assert_array_equal(smooth.formulate(current, goal, dt).problem.gradient,
                                      plain.formulate(current, goal, dt).problem.gradient)

    immediate(DynamicsState(state.q, state.v, 2*dt), target)
    immediate(at_step, target+[0., .01, 0.])
    immediate(at_step, predicted)
    smooth.reset()
    immediate(at_step, target)
    for bad in (True, 0., [-1.], 1.001, np.nan, np.inf):
        with pytest.raises(ValueError, match="com_reference_alpha"):
            TubeContactWBC(robot, state, com_reference_alpha=bad, **options)


def test_direct_com_measurement_matches_dynamics_and_owns_storage(stance):
    robot, initial = stance
    rng = np.random.default_rng(5567)
    q = robot.pin.integrate(robot.model, initial.q, rng.normal(0., .1, robot.nv))
    state = DynamicsState(q, rng.normal(size=robot.nv), .005)
    acceleration = rng.normal(size=robot.nv)
    actual = robot.com_state(state, acceleration)
    robot.terms(initial)
    reference = robot.terms(state)
    assert actual.stamp == state.stamp
    np.testing.assert_allclose(actual.position, reference.com, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(actual.velocity, reference.com_velocity, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(actual.acceleration, reference.com_jacobian @ acceleration+reference.com_drift,
                               atol=1.e-13, rtol=0.)
    for bad in (acceleration[:-1], acceleration[:, None], np.full(robot.nv, np.nan)):
        with pytest.raises(ValueError, match="acceleration"):
            robot.com_state(state, bad)


@pytest.mark.parametrize("motion,forward", [("stand", 0.), ("shift", 0.), ("shift", .015)])
def test_vectorized_preview_tracks_scalar_derivatives_and_initial_acceleration(stance, motion, forward):
    from compare_contact_wbc import DynamicsDemo, URDF
    demo = DynamicsDemo(URDF, motion=motion, amplitude=.049, controller="mpc", forward_amplitude=forward)
    stamps = 7.685+demo.planner.dt*np.arange(1, demo.planner.horizon+1)
    initial = np.array([.02, -.11, .04])
    positions, velocities, jerks = demo._preview_com_with_jerk(stamps, initial_acceleration=initial)
    derivatives = [demo.target_derivatives(t) for t in stamps]
    samples = np.vstack([initial]+[a for _, a in derivatives])
    np.testing.assert_allclose(positions, [demo.target(t)[:2] for t in stamps], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(velocities, [v[:2] for v, _ in derivatives], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(jerks, np.diff(samples[:, :2], axis=0)/demo.planner.dt, atol=1.e-14, rtol=0.)
    np.testing.assert_array_equal(demo._preview_com(stamps), (positions, velocities))


def test_jerk_preview_preserves_custom_target_callbacks():
    from types import SimpleNamespace
    from compare_contact_wbc import DynamicsDemo

    # The custom preview needs only the sampling period and the two callbacks.
    demo = SimpleNamespace(planner=SimpleNamespace(dt=.02))
    stamps = demo.planner.dt*np.arange(1, 6)
    calls = []
    demo.target = lambda t: np.array([t**3, -t, .9])

    def derivatives(t):
        calls.append(t)
        return np.array([3*t*t, -1., 0.]), np.array([6*t, 0., 0.])

    demo.target_derivatives = derivatives
    pos, vel, jerk = DynamicsDemo._preview_com_with_jerk(demo, stamps, initial_acceleration=np.zeros(3))
    np.testing.assert_array_equal(calls, stamps)
    np.testing.assert_allclose(pos, np.column_stack((stamps**3, -stamps)))
    np.testing.assert_allclose(vel, np.column_stack((3*stamps**2, -np.ones(5))))
    np.testing.assert_allclose(jerk, np.tile([6., 0.], (5, 1)))


def test_delay_study_keeps_fresh_rates_and_paired_noise(monkeypatch):
    import compare_contact_tube as study
    trials = []

    def record(backend, **options):
        trials.append(options)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(8, delay=4))
    assert [row["profile"] for row in rows] == list(study.DELAY)
    assert [row["position_lag_steps"] for row in rows] == [4, 4, 4, 0]
    assert all(row["case"] == 488 and row["study"] == "encoder_delay" for row in rows)
    for opts in trials:
        assert opts["replan_period"] == .01
        for name in ("joint_position_noise", "joint_velocity_noise"):
            np.testing.assert_array_equal(opts[name], trials[0][name])
    selected = list(study.compare(8, delay=4, selected=["predicted", "held"]))
    assert selected == [rows[0], rows[2]]
    for invalid in ([], ["fused48"], ["held", "unknown"]):
        with pytest.raises(ValueError, match="profiles"):
            list(study.compare(8, delay=4, selected=invalid))
    trials.clear()
    validation = list(study.compare(8, delay_validation=True))
    assert [row["profile"] for row in validation] == list(study.DELAY_VALIDATION)
    assert all(row["case"] == 680 and row["position_lag_steps"] == 10 for row in validation)
    assert [row["filter_position_sigma_rad"] for row in validation] == pytest.approx([1.e-4]*2+[2.e-4]*2)
    assert [opts["contact_reserve"] for opts in trials] == [.025, .035, .035, .035]
    assert trials[-1]["early_replan_error"] == .0005
    for options in trials[1:]:
        np.testing.assert_array_equal(options["joint_position_noise"], trials[0]["joint_position_noise"])
    for value in (True, -1, 0, 1.5, 9):
        with pytest.raises(ValueError, match="delay"):
            list(study.compare(8, delay=value))
    with pytest.raises(ValueError, match="only one"):
        list(study.compare(8, delay=1, transfer=True))


def test_tube_assessment_separates_completion_from_observed_outer_bounds():
    from compare_contact_tube import observed_excesses

    row = dict(status="completed", completed_steps=1600, requested_steps=1600,
               reference_axis_peak_mm=[0., 4., 0.], filtered_reference_axis_peak_mm=[3.99, 0., 0.],
               peak_joint_change_rad=.35, peak_filtered_joint_change_rad=.35, posture_radius_rad=.35,
               max_torque_change_Nm=.5+1.e-12, torque_step_limit_Nm=.5)
    assert observed_excesses(row) == []
    assert observed_excesses(dict(row, completed_steps=1500)) is None
    assert observed_excesses(dict(status="stopped")) is None
    row.update(peak_filtered_joint_change_rad=.351, max_torque_change_Nm=.501,
               reference_axis_peak_mm=[0., 0., 4.001])
    assert observed_excesses(row) == ["com", "filtered_posture", "torque_step"]


def test_joint_correction_agrees_with_svd_and_retains_rank_checks(monkeypatch):
    import wholebodyx.contact_wbc as mod

    rng = np.random.default_rng(6740)
    for rows, n in ((6, 1), (12, 19), (18, 6)):
        joints = rng.normal(size=(rows, n))
        joints[-1] = joints[0]
        joints[:, -1] = 0.
        error = rng.normal(0., .003, rows)
        before = (joints.copy(), error.copy())
        damping = .003
        matrix = np.vstack((joints, damping*np.eye(n)))
        reference = np.linalg.lstsq(matrix, np.r_[error, np.zeros(n)], rcond=None)[0]
        actual = mod._joint_correction(joints, error, damping)
        np.testing.assert_allclose(actual, reference, atol=1.e-12, rtol=0.)
        np.testing.assert_array_equal(joints, before[0])
        np.testing.assert_array_equal(error, before[1])
    with pytest.raises(ArithmeticError, match="nonfinite"):
        mod._joint_correction(joints, np.full(rows, np.nan), .01)
    monkeypatch.setattr(mod, "dgelsy", lambda *args, **kw: (None, None, None, 0, 1))
    with pytest.raises(ArithmeticError, match="QR solve failed"):
        mod._joint_correction(joints, error, .003)
    with pytest.raises(ArithmeticError, match="unreliable"):
        mod._joint_correction(joints, error, 1.e-20)


def test_encoder_spikes_are_identical_across_clipping_and_sensor_delay(monkeypatch):
    import compare_contact_tube as study
    samples = []

    def record(backend, **options):
        samples.append(options["joint_position_noise"])
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(1, spikes=True, cycles=2))
    assert [r["profile"] for r in rows] == list(study.SPIKES)
    assert [r["position_lag_steps"] for r in rows] == [0, 0, 4, 4]
    assert [r["innovation_limit"] for r in rows] == [None, 4., None, 4.]
    assert all(r["case"] == 769 for r in rows)
    for q in samples:
        np.testing.assert_array_equal(q, samples[0])
        np.testing.assert_array_equal((np.abs(q) > .002).reshape(16, -1).sum(axis=1), 1)


def test_multirate_study_ignores_angles_between_encoder_ticks(monkeypatch):
    import compare_contact_tube as study
    outputs = []

    def record(backend, **options):
        sensor = options["encoder_filter"]
        trace = []
        for i in range(11):
            # Invalid placeholders between position samples must never
            # influence the prediction or the next correction.
            angle = i*.005 if i % sensor.stride == 0 else 12.
            state = DynamicsState(np.r_[i, 0., 0., 0., 0., 0., 1., angle], np.r_[np.zeros(6), 1.], .005*i)
            result = sensor.update(state)
            assert result.q[0] == i and result.stamp == state.stamp
            assert result.v[-1] == pytest.approx(1.)
            trace.append(result.q[-1])
        outputs.append(trace)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(2, multirate=True))
    assert [r["profile"] for r in rows] == list(study.MULTIRATE)
    assert [r["position_stride"] for r in rows] == [10, 10, 10, 10, 4, 1]
    assert study.MULTIRATE["reserve20"].reserve == .035
    assert all(r["case"] == 866 for r in rows)
    np.testing.assert_allclose(outputs[0], [0.]*10+[.05])
    for trace in outputs[1:]:
        np.testing.assert_allclose(trace, .005*np.arange(11))


def test_long_lag_weights_pair_distinct_noise_sets_and_cover_force_corners(monkeypatch):
    import compare_contact_tube as study
    trials = []

    def record(backend, **options):
        trials.append(options)
        return {}

    monkeypatch.setattr(study, "trial", record)
    list(study.compare(2, delay_validation=True, selected=["adaptive35"]))
    reference = trials.pop()
    for dataset, start in (("repeat", 672), ("fresh", 960), ("confirm", 1056)):
        corners = set()
        for i in range(2, 96, 12):
            trials.clear()
            rows = list(study.compare(i, lag_weights=dataset))
            assert [r["profile"] for r in rows] == ["adaptive35", "step1", "step45", "knee2"]
            assert [k["torque_step_weight"] for k in trials] == [3., 1., 1., 3.]
            assert [k["contact_reserve"] for k in trials] == [.035, .035, .045, .035]
            assert [k["joint_rates"][0][1] for k in trials] == [3., 3., 3., 2.]
            assert all(k["torque_step_limit"] == .5 for k in trials)
            assert all(r["position_lag_steps"] == 10 for r in rows)
            for key in ("joint_position_noise", "joint_velocity_noise"):
                for other in trials[1:]:
                    np.testing.assert_array_equal(trials[0][key], other[key])
                if i == 2:
                    assert np.array_equal(reference[key], trials[0][key]) == (dataset == "repeat")
            assert rows[0]["case"] == start+i
            corners.add(tuple(trials[0]["push"]))
        if dataset != "repeat":
            assert len(corners) == 8
    with pytest.raises(ValueError, match="lag_weights"):
        list(study.compare(0, lag_weights="invalid"))


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_second_difference_uses_two_accepted_torques_at_secondary_level(stance, kind):
    robot, state = stance
    target = robot.terms(state).com
    options = dict(com_radius=.01) if kind is TubeContactWBC else {}
    weights = np.linspace(0., 2., robot.na)
    controller = kind(robot, state, torque_step_limit=.5, torque_step_weight=.2,
                      torque_curvature_weight=weights, **options)
    control = kind(robot, state, torque_step_limit=.5, torque_step_weight=.2, **options)
    cols = slice(robot.nv, robot.nv+robot.na)
    for goal in (target, target+[0., .001, 0.]):
        a, b = (c.solve(state, goal).command.torque for c in (controller, control))
        np.testing.assert_allclose(a, b)
        if goal is target:
            first = a.copy()
    assert np.max(abs(a-first)) > 1.e-6
    plain = control.formulate(state, target).problem
    for _ in range(2):
        curved = controller.formulate(state, target).problem
        np.testing.assert_allclose((curved.hessian-plain.hessian)[cols, cols], np.diag(weights))
        np.testing.assert_allclose((curved.gradient-plain.gradient)[cols], -weights*(2.*a-first))
        np.testing.assert_array_equal(curved.lower, plain.lower)
        np.testing.assert_array_equal(curved.upper, plain.upper)
    third = controller.solve(state, target).command.torque
    assert np.max(abs(third-a)) <= .5+1.e-8
    controller.reset()
    np.testing.assert_allclose(controller.solve(state, target).command.torque, first)


def test_curvature_cost_counts_initial_torque_and_ignores_failed_solve(stance):
    robot, state = stance
    target = robot.terms(state).com
    seed = RobustContactWBC(robot, state).solve(state, target).command.torque
    controller = TubeContactWBC(robot, state, com_radius=.001, initial_torque=seed, torque_curvature_weight=.5)
    control = TubeContactWBC(robot, state, com_radius=.001)
    first = controller.solve(state, target).command.torque
    with pytest.raises(RuntimeError):
        controller.solve(state, target+[0., 1., 0.])
    actual = controller.formulate(state, target).problem
    base = control.formulate(state, target).problem
    cols = slice(robot.nv, robot.nv+robot.na)
    np.testing.assert_allclose((actual.gradient-base.gradient)[cols], -.5*(2.*first-seed))
    for bad in (-.1, True, np.inf, [1.], np.finfo(float).max):
        with pytest.raises(ValueError, match="torque_curvature_weight"):
            RobustContactWBC(robot, state, torque_curvature_weight=bad)


def test_curvature_report_uses_all_steps_and_replay_retains_the_peak(stance, monkeypatch):
    import compare_contact_wbc as study
    trace = []
    original = study.TorqueControlLoop.step

    def record(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        trace.append(result.command.torque)
        return result

    monkeypatch.setattr(study.TorqueControlLoop, "step", record)
    frames = []
    row = study.trial("robust", steps=40, torque_curvature_weight=.25, frames=frames)
    assert row["completed_steps"] == 40
    diff = abs(np.diff(trace, n=2, axis=0))
    peak = diff.max(axis=1)
    assert row["max_torque_curvature_Nm"] == pytest.approx(peak.max())
    assert row["rms_torque_curvature_Nm"] == pytest.approx(np.sqrt(np.mean(peak**2)))
    step = int(peak.argmax())+3
    assert row["peak_steps"]["curvature"] == step
    assert frames[step]["joints"][3] == diff[step-3].argmax()
    assert frames[step]["curvature"] == pytest.approx(peak.max(), abs=5.e-6)
    assert all(f["curvature"] is None for f in frames[:3])


@pytest.mark.parametrize("mode,first", [("curvature", 1152), ("jitter", 1248), ("drift", 1344)])
def test_new_feedback_studies_keep_disturbance_inputs_paired(mode, first, monkeypatch):
    import compare_contact_tube as study
    calls = []

    def record(backend, **options):
        calls.append(options)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(8, **{mode: True}))
    assert len(rows) == 4
    assert all(row["case"] == first+8 for row in rows)
    for request in calls[1:]:
        for key in ("push", "joint_velocity_noise", "joint_position_noise"):
            np.testing.assert_array_equal(request[key], calls[0][key])
    if mode == "curvature":
        assert [c["torque_curvature_weight"] for c in calls] == [0., .25, .5, 1.]
        assert all(r["position_lag_steps"] == 10 for r in rows)
    elif mode == "jitter":
        assert [r["innovation_limit"] for r in rows] == [None, None, 4., 4.]
        for c in calls:
            schedule = c["encoder_filter"].schedule
            assert schedule[0] == 0 and schedule.min() == -1 and schedule.max() == 10
            np.testing.assert_array_equal(schedule, calls[0]["encoder_filter"].schedule)
    else:
        assert [c["early_replan_mode"] for c in calls] == ["absolute", "drift", "drift", "drift"]


def test_coordinated_study_changes_only_the_intended_feedback_factors(monkeypatch):
    import compare_contact_tube as study
    calls = []

    def record(backend, **options):
        calls.append(options)
        return {}

    monkeypatch.setattr(study, "trial", record)
    for mode in ("sync", "lag", "jitter"):
        rows = list(study.compare(2, coordinated=mode))
        assert [r["profile"] for r in rows] == ["absolute", "incremental", "softAbsolute", "softDrift"]
        assert all(r["case"] == 1442 and r["study"] == "coordinated_"+mode for r in rows)
        assert all(r["filter_position_sigma_rad"] == pytest.approx(.0002 if mode == "lag" else .0001)
                   for r in rows)
        assert [c["early_replan_mode"] for c in calls[-4:]] == ["absolute", "drift"]*2
        assert [c["early_replan_error"] for c in calls[-4:]] == [.0005, .0001]*2
        assert [c["com_reference_alpha"] for c in calls[-4:]] == [1., 1., .4, .4]
        assert all(c["contact_reserve"] == .045 and c["torque_step_weight"] == 1. for c in calls)
    for c in calls[1:]:
        np.testing.assert_array_equal(c["push"], calls[0]["push"])
        np.testing.assert_array_equal(c["joint_velocity_noise"], calls[0]["joint_velocity_noise"])
    with pytest.raises(ValueError, match="only one"):
        list(study.compare(2, coordinated="lag", drift=True))


def test_finite_position_correction_superposes_jumps_and_preserves_hard_rows(stance, monkeypatch):
    robot, initial = stance
    origin = robot.terms(initial).com
    dt = .005
    taps = np.array([.2, .3, .5])
    controller = TubeContactWBC(robot, initial, com_radius=.004, com_reference_kernel=taps)
    taps[:] = 0.
    assert not controller.com_reference_kernel.flags.writeable
    baseline = TubeContactWBC(robot, initial, com_radius=.004)
    # +100 µm position jump, then -40 µm.
    for k, (raw, expected) in enumerate([(0, 0), (100, 20), (60, 42), (60, 80), (60, 60)]):
        state = DynamicsState(initial.q, initial.v, k*dt)
        goal = origin+[0., raw*1.e-6, 0.]
        soft = origin+[0., expected*1.e-6, 0.]
        a = controller.formulate(state, goal).problem
        b = baseline.formulate(state, goal).problem
        for field in ("hessian", "constraint", "lower", "upper"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        np.testing.assert_allclose(controller._com_task_position(state, goal), soft, rtol=0., atol=1.e-15)
        if k == 2:
            with monkeypatch.context() as m:
                def fail(*args):
                    raise RuntimeError("failed solve")
                m.setattr(controller, "_solve_formulation", fail)
                with pytest.raises(RuntimeError, match="failed solve"):
                    controller.solve(state, goal)
            np.testing.assert_array_equal(controller.formulate(state, goal).problem.gradient, a.gradient)
        controller.solve(state, goal)
    controller.reset()
    assert controller._com_task_position(state, goal) is goal


def test_kernel_tracks_nominal_motion_and_drops_pending_corrections(stance):
    robot, initial = stance
    position = robot.terms(initial).com
    options = dict(com_radius=.004)
    for bad in ([1.], [True, False], [np.nan, 0.], [.2, .2], [1.1, -.1], [[.5, .5]]):
        with pytest.raises(ValueError, match="com_reference_kernel"):
            TubeContactWBC(robot, initial, com_reference_kernel=bad, **options)
    with pytest.raises(ValueError, match="com_reference_alpha"):
        TubeContactWBC(robot, initial, com_reference_kernel=[.5, .5], com_reference_alpha=.8, **options)
    c = TubeContactWBC(robot, initial, com_reference_kernel=[.5, .5], **options)
    v = np.array([.001, .002, 0.])
    a = np.array([.01, .03, 0.])
    c.solve(initial, position, target_velocity=v, target_acceleration=a)
    state = DynamicsState(initial.q, initial.v, .005)
    predicted = position+.005*(v+.0025*a)
    np.testing.assert_array_equal(c._com_task_position(state, predicted), predicted)
    jump = predicted+[.01, 0., 0.]
    assert c._com_task_position(state, jump) is jump
    late = DynamicsState(initial.q, initial.v, .01)
    assert c._com_task_position(late, position) is position


def test_window_study_keeps_the_same_disordered_stream_and_wbc_limits(monkeypatch):
    import compare_contact_tube as study
    calls = []

    def record(backend, **kw):
        calls.append(kw)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(2, window=True))
    assert [r["profile"] for r in rows] == list(study.WINDOW)
    assert all(r["case"] == 1538 and r["innovation_limit"] == 4. for r in rows)
    assert [c["com_reference_kernel"] for c in calls] == [None, None, (.25,)*4, (1./6.,)*6]
    for c in calls:
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
        assert c["torque_step_limit"] == .5 and c["contact_reserve"] == .045


@pytest.mark.parametrize("block", [0, 20, 80, 160])
def test_burst_study_holds_loss_count_and_latency_samples_fixed(monkeypatch, block):
    import compare_contact_tube as study

    streams = []

    def record(backend, **kw):
        streams.append(kw["encoder_filter"].schedule)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(2, loss_block=block, cycles=2))
    assert all(r["study"] == "burst" and r["loss_block_steps"] == block for r in rows)
    assert all(r["dropped_packets"] == 320 and r["case"] == 1538 for r in rows)
    lag = streams[0]
    for other in streams[1:]:
        np.testing.assert_array_equal(lag, other)
    kept = lag >= 0
    expected = np.random.default_rng(257461+1538).integers(0, 11, size=3200)
    expected[0] = 0
    assert lag[0] == 0 and np.sum(~kept) == 320
    np.testing.assert_array_equal(lag[kept], expected[kept])
    if block:
        edges = np.diff(np.r_[0, (~kept).astype(int), 0])
        assert np.all(np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1) == block)


def test_burst_study_rejects_invalid_or_mixed_loss_settings():
    import compare_contact_tube as study

    for block in (False, 2, -1, 20.):
        with pytest.raises(ValueError, match="loss block"):
            list(study.compare(2, loss_block=block))
    with pytest.raises(ValueError, match="only one"):
        list(study.compare(2, window=True, loss_block=0))


def test_outage_pairing_preserves_measurements_and_separates_validation(monkeypatch):
    import compare_contact_tube as study

    calls = []

    def record(backend, **kw):
        calls.append(kw)
        return {}

    monkeypatch.setattr(study, "trial", record)
    for group, case in (("screen", 1538), ("validation", 1634)):
        rows = list(study.compare(2, outage=group))
        assert [r["profile"] for r in rows] == ["window6", "fixed60", "ramp20", "inner"]
        assert all(r["case"] == case and r["loss_block_steps"] == 160 for r in rows)
        assert all(r["outer_posture_radius_rad"] == .35 for r in rows)
        batch = calls[-4:]
        assert [c["contact_reserve"] for c in batch] == [.045, .06, .045, .045]
        assert [c["posture_radius"] for c in batch] == [.35, .35, .35, .346]
        assert [c["reserve_schedule"] is None for c in batch] == [True, True, False, False]
        for c in batch:
            np.testing.assert_array_equal(c["encoder_filter"].schedule, batch[0]["encoder_filter"].schedule)
            if c["reserve_schedule"] is not None:
                assert c["reserve_schedule"].stream is c["encoder_filter"]
    assert not np.array_equal(calls[0]["encoder_filter"].schedule, calls[4]["encoder_filter"].schedule)
    with pytest.raises(ValueError, match="outage"):
        list(study.compare(2, outage="unknown"))


def test_packet_replay_aligns_angle_age_and_reserve_with_command(stance):
    import compare_contact_wbc as study
    from contact_packets import AgeReserve, PacketStream

    stream = PacketStream([0]+[-1]*31+[0]*20, discard_old=False,
                          position_sigma=.0001, velocity_sigma=.003, correlation_time=.1)
    frames = []
    row = study.trial("robust", steps=52, encoder_filter=stream, contact_reserve=.045,
                      reserve_schedule=AgeReserve(stream), frames=frames)
    assert row["completed_steps"] == 52
    assert row["peak_steps"]["age"] == 32 and row["peak_steps"]["reserve"] == 31
    assert frames[32]["age"] == 155 and frames[32]["reserve"] == 6.
    assert frames[33]["age"] == 0 and frames[33]["reserve"] == pytest.approx(5.925)
    assert frames[-1]["reserve"] == 4.5


def test_contact_tracker_static_path_matches_independent_fits_and_snapshots_anchors(stance):
    from dataclasses import replace
    from wholebodyx import (FixedContactTracker, estimate_fixed_contact_position,
                            estimate_fixed_contact_velocity)

    robot, state = stance
    anchors = robot.terms(state).contact_poses
    tracker = FixedContactTracker(robot, anchors, position_damping=.01, velocity_damping=.003)
    anchors[0].translation[0] += .1
    anchors = robot.terms(state).contact_poses
    for k in range(3):
        q, v = state.q.copy(), state.v.copy()
        q[7:] += .0002
        v[6:] -= .002
        measured = replace(state, q=q, v=v, stamp=.005*k)
        pose = estimate_fixed_contact_position(robot, measured, anchors, damping=.01)
        expected = estimate_fixed_contact_velocity(robot, pose, damping=.003)
        result = tracker.update(measured)
        np.testing.assert_array_equal(result.q, expected.q)
        np.testing.assert_array_equal(result.v, expected.v)


@pytest.mark.parametrize("rate", [None, 10.])
def test_contact_tracker_ignores_missing_angles_and_commits_only_valid_updates(stance, rate):
    from dataclasses import replace
    from wholebodyx import FixedContactTracker

    robot, state = stance
    anchors = robot.terms(state).contact_poses
    args = dict(position_damping=.003, velocity_damping=.003, stabilization_rate=rate)
    model, reference = (FixedContactTracker(robot, anchors, **args) for _ in range(2))
    with pytest.raises(ValueError, match="first"):
        model.update(state, propagate=True)
    for tracker in (model, reference):
        tracker.update(state)
    for stamp in (0., .03):
        with pytest.raises(ValueError, match="timestamps"):
            model.update(replace(state, stamp=stamp))
    with pytest.raises(ValueError, match="boolean"):
        model.update(state, propagate=1)
    for k in range(1, 12):
        q, v = state.q.copy(), state.v.copy()
        q[0] += .00001*k
        v[0], v[-1] = .002, .08
        current = replace(state, stamp=.005*k, q=q, v=v)
        q[7:] += 2.
        actual = model.update(replace(current, q=q), propagate=True)
        expected = reference.update(current, propagate=True)
        np.testing.assert_array_equal(actual.q, expected.q)
        np.testing.assert_array_equal(actual.v, expected.v)
        np.testing.assert_array_equal(actual.q[:7], current.q[:7])
        np.testing.assert_array_equal(actual.v[:6], current.v[:6])
        assert actual.q[-1] == pytest.approx(state.q[-1]+.005*(k-.5)*.08)
    model.reset()
    with pytest.raises(ValueError, match="first"):
        model.update(state, propagate=True)
    fresh = FixedContactTracker(robot, anchors, **args)
    np.testing.assert_array_equal(model.update(state).q, fresh.update(state).q)


def test_fixed_contact_tracker_checks_damping_anchors_and_discrete_stability(stance):
    from dataclasses import replace
    from wholebodyx import FixedContactTracker

    robot, state = stance
    anchors = robot.terms(state).contact_poses
    args = dict(position_damping=.01, velocity_damping=.003, stabilization_rate=50.)
    for key in args:
        for invalid in (0., np.nan, True, [.5]):
            with pytest.raises(ValueError, match=key):
                FixedContactTracker(robot, anchors, **{**args, key: invalid})
    for invalid in (None, anchors[:1], [None]*len(anchors)):
        with pytest.raises(ValueError, match="anchor"):
            FixedContactTracker(robot, invalid, **args)
    model = FixedContactTracker(robot, anchors, **args)
    model.update(state)
    with pytest.raises(ValueError, match="stabilization_rate"):
        model.update(replace(state, stamp=.02))
    model.update(replace(state, stamp=.005))


def test_recovery_studies_isolate_feedback_settings_and_keep_packets_paired(monkeypatch):
    import compare_contact_tube as study

    calls = []

    def record(backend, **kw):
        calls.append(kw)
        return {}

    monkeypatch.setattr(study, "trial", record)
    for mode, case in (("screen", 1538), ("repeat", 1634), ("fresh", 1730), ("jitter", 1730),
                       ("confirm", 1826), ("holdout", 1922)):
        rows = list(study.compare(2, recovery=mode))
        assert [r["profile"] for r in rows] == [
            "window6", "slow44", "carry44", "correct44", "correct48", "scheduled44", "guard44"
        ]
        assert all(r["study"] == "recovery_"+mode and r["case"] == case for r in rows)
        assert all(("loss_block_steps" in r) == (mode != "jitter") for r in rows)
        batch = calls[-7:]
        for c in batch:
            np.testing.assert_array_equal(c["encoder_filter"].schedule, batch[0]["encoder_filter"].schedule)
            assert c["torque_step_limit"] == .5 and c["posture_radius"] == .35
        assert [c["com_tracking_rate"] for c in batch] == [48., 44., 44., 44., 48., 48., 48.]
        assert [c["stabilization_rate"] for c in batch] == [None, None, None, 10., 10., 10., 10.]
        assert [c["propagate_after"] for c in batch] == [None, None, 10, 10, 10, 10, 10]
        assert [len(c["joint_radii"]) for c in batch] == [0, 0, 9, 9, 9, 9, 9]
        assert all(c["tracking_schedule"] is None for c in batch[:-2])
        for c, radius in zip(batch[-2:], (.3495, .349)):
            assert c["tracking_schedule"].stream is c["encoder_filter"]
            assert all(value == radius for _, value in c["joint_radii"])
    assert not np.array_equal(calls[-8]["encoder_filter"].schedule, calls[-1]["encoder_filter"].schedule)
    rows = list(study.compare(2, recovery="effort"))
    assert [r["profile"] for r in rows] == ["guard44", "step150", "curve50", "joint50", "bounded150"]
    assert all(r["case"] == 2018 for r in rows)
    batch = calls[-5:]
    assert [(c["torque_step_weight"], c["torque_curvature_weight"]) for c in batch] == [
        (1., 0.), (1.5, 0.), (1., .5), (1.5, .5), (1.5, 0.)
    ]
    for c in batch:
        assert c["torque_step_limit"] == .5 and c["joint_radii"] == batch[0]["joint_radii"]
        np.testing.assert_array_equal(c["encoder_filter"].schedule, batch[0]["encoder_filter"].schedule)
    list(study.compare(2, recovery="sensitivity"))
    assert [c["stabilization_rate"] for c in calls[-3:]] == [8., 10., 12.]
    with pytest.raises(ValueError, match="only one"):
        list(study.compare(2, recovery="fresh", window=True))


def test_contact_replay_reports_pre_command_sensor_error_and_post_command_posture(stance):
    import compare_contact_wbc as study
    from contact_packets import PacketStream

    robot, _ = stance
    stream = PacketStream([0]+[-1]*15+[0]*4, discard_old=False, position_sigma=.0001,
                          velocity_sigma=.003, correlation_time=.1)
    noise = np.zeros((20, robot.na))
    noise[4, -1] = .002
    frames = []
    row = study.trial("tube", steps=20, posture_radius=.35, posture_rate=8.,
                      joint_radii=(("left_elbow_joint", .3495),), encoder_filter=stream,
                      joint_velocity_noise=noise, contact_position_damping=.003,
                      contact_velocity_damping=.003, propagate_after=10, stabilization_rate=10.,
                      frames=frames)
    assert row["completed_steps"] == 20 and row["propagated_samples"] == 5
    assert row["joint_radii_rad"]["left_elbow_joint"] == .3495
    assert frames[5]["rateErrorJoint"] == robot.na-1
    for field, metric, factor in (("rateError", "peak_measured_velocity_error_rad_s", 1e3),
                                  ("angleError", "peak_measured_position_error_rad", 1e3),
                                  ("filtered", "peak_filtered_joint_change_rad", 1.)):
        peak = frames[row["peak_steps"][field]]
        assert peak[field] == pytest.approx(row[metric]*factor, abs=5.1e-8)
        assert 0 <= peak[field+"Joint"] < robot.na


def test_aligned_outages_repeat_without_changing_arrival_delays(monkeypatch):
    import compare_contact_tube as study
    from contact_packets import fixed_loss_schedule

    for i, start in enumerate((240, 240, 960, 960)):
        streams = []

        def record(backend, **kw):
            streams.append(kw["encoder_filter"].schedule)
            return {}

        monkeypatch.setattr(study, "trial", record)
        rows = [next(study.compare(i, recovery=mode, cycles=2)) for mode in ("aligned", "fresh")]
        assert rows[0]["loss_start_step"] == start and "loss_start_step" not in rows[1]
        assert rows[0]["case"] == rows[1]["case"]
        missing = np.flatnonzero(streams[0] < 0)
        np.testing.assert_array_equal(missing, start+np.r_[0:160, 1600:1760])
        both = (streams[0] >= 0) & (streams[1] >= 0)
        np.testing.assert_array_equal(streams[0][both], streams[1][both])
    for start in (0, 1441, True, 1.):
        with pytest.raises(ValueError, match="start_step"):
            fixed_loss_schedule(1600, 1, 160, start_step=start)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_tracking_rate_can_change_without_resetting_torque_history(stance, kind):
    robot, initial = stance
    extra = dict(com_radius=.01) if kind is TubeContactWBC else {}
    controller = kind(robot, initial, com_tracking_rate=48., torque_step_limit=.5, **extra)
    p = robot.terms(initial).com
    controller.solve(initial, p)
    target = p + [.001, 0., 0.]
    before = controller.formulate(initial, target).problem
    controller.com_tracking_rate = 44.
    after = controller.formulate(initial, target).problem
    for key in ("constraint", "lower", "upper", "hessian"):
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
    assert not np.allclose(before.gradient, after.gradient)
    for bad in (False, 0., np.nan, [2.]):
        with pytest.raises(ValueError, match="com_tracking_rate"):
            controller.com_tracking_rate = bad
        assert controller.com_tracking_rate == 44.
    controller.com_tracking_rate = None
    assert controller.com_tracking_rate is None


def test_tracker_matches_first_nonzero_defect_and_retries_after_failed_rate_fit(stance, monkeypatch):
    from dataclasses import replace
    from wholebodyx import FixedContactTracker
    import wholebodyx.contact_tracking as tracking

    robot, initial = stance
    anchors = robot.terms(initial).contact_poses
    dt, damping = .005, .003
    tracker = FixedContactTracker(robot, anchors, position_damping=damping,
                                  velocity_damping=damping, stabilization_rate=10.)
    start = tracker.update(initial)
    assert not np.any(start.v)
    sample = replace(initial, stamp=dt, v=np.linspace(-.3, .3, robot.nv))

    # With zero initial twist and drift, compute the first nonzero
    # integration error using full dynamics and independent SVD solves.
    def fit(j, rhs):
        matrix = np.vstack([j[:, 6:], damping*np.eye(robot.na)])
        return np.linalg.lstsq(matrix, np.r_[rhs, np.zeros(robot.na)], rcond=None)[0]

    j0 = robot.terms(start).contact_jacobian
    v = sample.v.copy()
    v[6:] += fit(j0, -j0@v)
    q = robot.pin.integrate(robot.model, start.q, .5*dt*v)
    predicted = robot.terms(replace(sample, q=q))
    j1 = predicted.contact_jacobian
    residual = np.concatenate([robot.pin.log6(a.inverse()*b).vector
                               for a, b in zip(anchors, predicted.contact_poses)])
    twist = (j1-j0)@v
    offset = residual-.5*dt*(j1@v)+.5*dt*twist
    assert np.linalg.norm(twist) > 1.e-7
    q[:7] = sample.q[:7]
    terms = robot.terms(replace(sample, q=q))
    delta = np.concatenate([robot.pin.log6(a.inverse()*b).vector
                            for a, b in zip(terms.contact_poses, anchors)])
    q[7:] += fit(terms.contact_jacobian, delta+offset)
    j = robot.terms(replace(sample, q=q)).contact_jacobian
    expected = sample.v.copy()
    expected[6:] += fit(j, twist-j@sample.v)

    correction = tracking._joint_correction
    calls = 0

    def fail_last(*args):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ArithmeticError("final rate fit")
        return correction(*args)

    with monkeypatch.context() as context:
        context.setattr(tracking, "_joint_correction", fail_last)
        with pytest.raises(ArithmeticError, match="final rate fit"):
            tracker.update(sample, propagate=True)
    result = tracker.update(sample, propagate=True)
    np.testing.assert_allclose(result.q, q, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(result.v, expected, atol=2.e-12, rtol=0.)


def test_restart_uses_the_first_resumed_sample_and_paired_glitches(monkeypatch):
    import compare_contact_tube as study

    calls = []

    def record(backend, **kw):
        calls.append(kw)
        return {}

    monkeypatch.setattr(study, "trial", record)
    rows = list(study.compare(2, recovery="restart", cycles=2))
    assert [row["profile"] for row in rows] == ["step150", "bounded150"]
    assert "bias_limit_rad_s" not in rows[0]
    assert rows[1]["bias_limit_rad_s"] == .009
    for row, kwargs in zip(rows, calls):
        assert row["case"] == 2114
        loss = kwargs["encoder_filter"].schedule < 0
        resumed = np.flatnonzero(loss[:-1] & ~loss[1:])+1
        assert len(resumed) == 2 and row["restart_spike_steps"] == resumed.tolist()
        angles = kwargs["joint_position_noise"]
        glitches = abs(angles) > .002
        assert glitches[resumed].any(axis=1).all()
        assert (glitches.reshape(16, -1).sum(axis=1) == 1).all()
        np.testing.assert_array_equal(angles, calls[0]["joint_position_noise"])


def test_cached_contact_gains_follow_interval_and_tracking_rate(stance, monkeypatch):
    import wholebodyx.contact_wbc as contact

    robot, state = stance
    target = robot.terms(state).com + .0001
    options = dict(com_radius=.004, com_rate=8., com_decay_rate=32.,
                   posture_rate=np.linspace(3., 8., robot.na), posture_decay_rate=32.,
                   posture_radius=.35, joint_velocity_error=.018)
    controller = TubeContactWBC(robot, state, com_tracking_rate=48., **options)
    calls = []
    original = contact._contraction_gains

    def record(rate, dt, name, decay=None):
        calls.append(name)
        return original(rate, dt, name, decay)

    monkeypatch.setattr(contact, "_contraction_gains", record)
    for dt, rate, expected in ((.005, 48., 3), (.005, 48., 0), (.005, 44., 1),
                               (.01, 44., 3), (.01, None, 0), (.005, 48., 3)):
        calls.clear()
        controller.com_tracking_rate = rate
        actual = controller.formulate(state, target, dt).problem
        assert len(calls) == expected
        reference = TubeContactWBC(robot, state, com_tracking_rate=rate, **options)
        fresh = reference.formulate(state, target, dt).problem
        for field in ("hessian", "gradient", "constraint", "lower", "upper"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(fresh, field))
    controller.com_tracking_rate = 250.
    controller.formulate(state, target, .005)
    with pytest.raises(ValueError, match="com_tracking_rate"):
        controller.formulate(state, target, .01)
    controller.formulate(state, target, .005)


def test_mpc_feedback_comparison_pairs_recovery_inputs_and_balances_phases(monkeypatch):
    from collections import Counter
    import compare_contact_tube as study

    calls = []

    def record(backend, **kw):
        calls.append(kw)
        return {}

    monkeypatch.setattr(study, "trial", record)
    counts = Counter()
    for i in range(96):
        rows = list(study.compare(i, recovery="feedback_stress", selected=list(study.FEEDBACK)))
        assert [r["profile"] for r in rows] == ["bounded150", "ramp4", "ramp5"]
        assert all(row["case"] == 2304+i for row in rows)
        start = rows[0]["loss_start_step"]
        counts[start, i % 2, i//2 % 2, i % 3] += 1
        assert all(r["restart_spike_steps"] == [start+160] for r in rows)
        assert [c["position_feedback_ramp"] for c in calls] == [None, .004, .005]
        for c in calls[1:]:
            assert c["periodic_feedback"] == 2*calls[0]["periodic_feedback"]
            assert c["periodic_velocity_feedback"] == 0.
            np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])
            np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
        calls.clear()
    assert len(counts) == 24 and set(counts.values()) == {4}
    rows = list(study.compare(0, recovery="feedback"))
    assert all(r["case"] == 2208 and "restart_spike_steps" not in r for r in rows)


@pytest.mark.parametrize("mode, block", [("feedback_stress", 24), ("reacquire", 26)])
def test_reacquisition_profiles_share_stress_inputs_and_keep_physical_limits(monkeypatch, mode, block):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    rows = list(study.compare(63, recovery=mode, selected=list(study.REACQUIRE)))
    assert [row["profile"] for row in rows] == ["bounded150", "smooth4", "capped4", "capped5"]
    assert all(row["case"] == 96*block+63 and row["restart_spike_steps"] == [1120] for row in rows)
    assert [r.get("innovation_cap_rad") for r in rows] == [None, None, .0006, .0006]
    for c in calls:
        np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
        assert c["contact_reserve"] == .045 and c["torque_step_limit"] == .5
        assert c["joint_velocity_error"] == .018 and c["com_radius"] == .00398


def test_shaping_pairs_feedback_with_a_longer_unit_sum_kernel(monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    rows = list(study.compare(2, recovery="shaping"))
    assert [r["profile"] for r in rows] == ["bounded150", "ramp4", "ramp5", "smooth4", "smooth5"]
    assert all(r["case"] == 2402 for r in rows)
    for short, long in zip(calls[1:3], calls[3:]):
        assert short["com_reference_kernel"] == (1./6.,)*6
        assert long["com_reference_kernel"] == (.1,)*10
        assert long["position_feedback_ramp"] == short["position_feedback_ramp"]
        assert long["periodic_feedback"] == short["periodic_feedback"]
        np.testing.assert_array_equal(long["joint_position_noise"], short["joint_position_noise"])
        np.testing.assert_array_equal(long["encoder_filter"].schedule, short["encoder_filter"].schedule)


def test_replay_tracks_error_before_refresh_and_actual_mpc_position_jump():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    frames = []
    row = trial("tube", steps=40, reference="mpc", replan_period=.05,
                periodic_feedback=.12, position_feedback_ramp=.005,
                periodic_velocity_feedback=0., frames=frames)
    assert row["completed_steps"] == 40
    assert row["position_feedback_ramp_m"] == .005
    assert frames[1]["refresh"] == "initial"
    assert frames[1]["residual"] == frames[1]["jump"] == 0.
    for f in frames[2:]:
        if f["refresh"] == "reused":
            assert f["jump"] == 0.
        else:
            assert f["refresh"] == "periodic"
            expected = 1000.*f["residual"]*.12*min(f["residual"] / 5., 1.)
            assert f["jump"] == pytest.approx(expected, abs=2.e-6)
    peak = frames[row["peak_steps"]["jump"]]
    assert peak["jump"] > 0.
    assert peak["jump"] == pytest.approx(1000.*row["max_replan_position_jump_mm"], abs=1.e-8)
    with pytest.raises(ValueError, match="mpc reference"):
        trial("tube", steps=1, position_feedback_ramp=.005)


def test_settling_requires_consecutive_fresh_ticks_but_keeps_fusing(stance):
    from compare_contact_wbc import trial
    from contact_packets import PacketStream

    robot, _ = stance
    # An isolated return cannot clear the wait. The second gap starts
    # a fresh countdown. Once settled, ordinary fresh ticks do not restart it.
    schedule = [0, -1, -1, 0, -1, -1, 0, 0, 0, 0]
    stream = PacketStream(schedule, discard_old=False, position_sigma=.0001,
                          velocity_sigma=.003, correlation_time=.1)
    frames = []
    row = trial("tube", steps=len(schedule), encoder_filter=stream,
                joint_velocity_noise=np.zeros((len(schedule), robot.na)),
                contact_position_damping=.003, contact_velocity_damping=.003,
                propagate_after=1, resume_delay=3, frames=frames)
    assert row["completed_steps"] == len(schedule)
    assert row["resume_delay_steps"] == 3 and row["waiting_steps"] == 5
    assert row["propagated_samples"] == 7
    assert [i for i, f in enumerate(frames[1:]) if f["waiting"]] == [3, 4, 6, 7, 8]
    assert stream.received == 6


@pytest.mark.parametrize("delay", [-1, 1., True, 1])
def test_resume_delay_requires_propagation_and_integer_ticks(delay):
    from compare_contact_wbc import trial

    with pytest.raises(ValueError, match="resume_delay"):
        trial("tube", steps=1, resume_delay=delay, propagate_after=None if type(delay) is int and delay > 0 else 10)


@pytest.mark.parametrize("mode, case", [("settle", 2606), ("reserve_check", 2702), ("cone_check", 2798)])
def test_settling_study_pairs_inputs_across_repeated_gaps(monkeypatch, mode, case):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    rows = list(study.compare(14, recovery=mode, cycles=2, selected=list(study.SETTLE)))
    assert [r["profile"] for r in rows] == ["bounded150", "capped4", "settled4", "margin4"]
    assert [c["resume_delay"] for c in calls] == [0, 0, study.MAX_DELAY, study.MAX_DELAY]
    assert dict(calls[3]["joint_radii"]) == {name: .348 for name, _ in study.UPPER_RADII}
    assert all(c["posture_radius"] == .35 for c in calls)
    assert all(row["case"] == case and row["restart_spike_steps"] == [1120, 2720] for row in rows)
    for c in calls[1:]:
        np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)


@pytest.mark.parametrize("mode", ["reserve_check", "cone_check"])
def test_larger_planning_cone_reserve_keeps_the_other_settings(mode):
    import compare_contact_tube as study
    from dataclasses import replace

    profiles = study.RECOVERY_PROFILES[mode]
    assert profiles["margin4"].reserve == .045
    assert profiles["cone75"] == replace(profiles["margin4"], reserve=.075)
    assert profiles["timed75"] == replace(profiles["margin4"], reserve_ceiling=.075)


def test_tube_template_separates_contact_cone_updates_from_task_rows(stance):
    robot, state = stance
    reference = robot.terms(state).com
    options = dict(posture_radius=.35, posture_rate=8., joint_velocity_error=.018)
    tube = TubeContactWBC(robot, state, com_radius=.004, **options)
    robust = RobustContactWBC(robot, state, **options)
    first = tube.formulate(state, reference).problem
    saved = first.constraint.copy()
    for reserve in (.045, .075, .045):
        tube.contact_reserve = robust.contact_reserve = reserve
        full = tube.formulate(state, reference).problem
        base = robust.formulate(state, reference).problem
        for field in ("constraint", "lower", "upper"):
            values = getattr(full, field)
            np.testing.assert_array_equal(values[:-3], getattr(base, field))
            np.testing.assert_array_equal(values[-3:], getattr(first, field)[-3:])
        np.testing.assert_array_equal(full.constraint[-3:, :robot.nv], robot.terms(state).com_jacobian)
        assert not full.constraint[-3:, robot.nv:].any()
        assert not np.array_equal(full.constraint, saved)
        np.testing.assert_array_equal(first.constraint, saved)


@pytest.mark.parametrize("mode, offset", [
    ("reserve_timing", 2880), ("reserve_random", 2976), ("reserve_validation", 3072),
    ("reserve_guard", 3168),
])
def test_reserve_timing_pairs_inputs_across_control_profiles(mode, offset, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    rows = list(study.compare(14, recovery=mode, cycles=2))
    assert all(r["case"] == offset+14 for r in rows)
    assert [r["profile"] for r in rows] == [
        "margin4", "timed75", "late75", "late70", "ramp3_70", "guard3_70",
    ]
    assert calls[0]["reserve_schedule"] is None
    assert rows[1]["reserve_start_age_steps"] == 10 and rows[1]["reserve_ramp_steps"] == 20
    assert rows[2]["reserve_start_age_steps"] == 100 and rows[2]["reserve_ramp_steps"] == 25
    assert len(rows[0]["restart_spike_steps"]) == 2
    for row, call in zip(rows, calls):
        assert row["restart_spike_steps"] == rows[0]["restart_spike_steps"]
        assert call["contact_reserve"] == .045
        np.testing.assert_array_equal(call["joint_position_noise"], calls[0]["joint_position_noise"])
        np.testing.assert_array_equal(call["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
    assert [c["position_feedback_ramp"] for c in calls] == [.004]*4 + [.003]*2
    assert dict(calls[-1]["joint_radii"]) == {name: .347 for name, _ in study.UPPER_RADII}
    assert all(c["posture_radius"] == .35 for c in calls)
    for c, ceiling in zip(calls[1:], (.075, .075, .07, .07, .07)):
        c["encoder_filter"].step = 200
        assert c["reserve_schedule"]() == pytest.approx(ceiling)
    if mode != "reserve_random":
        assert rows[0]["restart_spike_steps"] == [1120, 2720]
    else:
        assert "loss_start_step" not in rows[0]


def test_contact_trial_axis_radii_preserve_scalar_replay_and_outer_bounds():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial
    from compare_contact_tube import observed_excesses

    scalar = trial("tube", steps=4, com_radius=.004)
    vector = trial("tube", steps=4, com_radius=[.004]*3)
    assert vector.pop("com_axis_radii_m") == [.004]*3
    assert scalar.pop("com_radius_m") == .004
    assert vector == scalar
    radii = np.array([.00398, .00398, .0039])
    row = trial("tube", steps=4, com_radius=radii, torque_step_limit=.5,
                posture_radius=.35, posture_rate=8.)
    assert row["com_axis_radii_m"] == radii.tolist()
    assert "com_radius_m" not in row
    row["filtered_reference_axis_peak_mm"] = [0., 0., 3.99]
    assert observed_excesses(row) == []
    row["filtered_reference_axis_peak_mm"][2] = 4.01
    assert observed_excesses(row) == ["filtered_com"]


@pytest.mark.parametrize("bad", [True, "1", [1., 2.], [[1., 2., 3.]], [1., 1., -1.],
                                 [1., np.nan, 1.], [np.inf, 1., 1.]])
def test_contact_trial_rejects_invalid_axis_radii(bad):
    from compare_contact_wbc import trial

    with pytest.raises(ValueError, match="CoM radius"):
        trial("tube", steps=1, com_radius=bad)


@pytest.mark.parametrize("mode, offset", [("axis_random", 3264), ("axis_check", 3360),
                                          ("reserve_guard", 3168)])
def test_axis_studies_isolate_vertical_tube_and_mpc_gain(mode, offset, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    names = ["guard3_70", "z395", "z395_w2", "quad275"]
    rows = list(study.compare(14, recovery=mode, cycles=2, selected=names))
    assert [r["profile"] for r in rows] == names
    assert all(r["case"] == offset+14 for r in rows)
    assert all(r["restart_spike_steps"] == rows[0]["restart_spike_steps"] for r in rows)
    assert len(rows[0]["restart_spike_steps"]) == 2
    assert ("loss_start_step" in rows[0]) == (mode != "axis_random")
    assert calls[0]["com_radius"] == .00398
    assert [c["torque_step_weight"] for c in calls] == [1.5, 1.5, 2., 2.]
    assert [c["position_feedback_curve"] for c in calls] == ["linear"]*3 + ["quadratic"]
    assert [c["position_feedback_ramp"] for c in calls] == [.003]*3 + [.00275]
    for c in calls[1:]:
        assert c["com_radius"] == (.00398, .00398, .00395)
        assert c["periodic_feedback"] == calls[0]["periodic_feedback"]
        np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)


def test_contact_trial_distinguishes_quadratic_replans():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    options = dict(steps=4, position_feedback_curve="quadratic", position_feedback_ramp=.00275)
    row = trial("tube", reference="mpc", **options)
    assert row["position_feedback_curve"] == "quadratic"
    assert row["position_feedback_ramp_m"] == .00275
    with pytest.raises(ValueError, match="mpc reference"):
        trial("tube", **options)


def test_named_step_weights_follow_actuator_order_and_replay_keeps_axis_peaks(monkeypatch):
    pytest.importorskip("pinocchio")
    import compare_contact_wbc as demo

    controllers = []
    def capture(*args, **kwargs):
        controllers.append(TubeContactWBC(*args, **kwargs))
        return controllers[-1]

    monkeypatch.setattr(demo, "TubeContactWBC", capture)
    frames = []
    row = demo.trial("tube", steps=30, frames=frames, torque_step_weight=2.,
                     joint_step_weights=[("right_ankle_joint", "1.5"), ("left_elbow_joint", 4.)])
    assert row["joint_step_weights"] == {"right_ankle_joint": 1.5, "left_elbow_joint": 4.}
    assert row["torque_step_weight"] == 2.
    expected = [row["joint_step_weights"].get(k, 2.) for k in row["joint_names"]]
    np.testing.assert_array_equal(controllers[0].torque_step_weight, expected)
    for key, peak in zip(("tubeX", "tubeY", "tubeZ"), row["filtered_reference_axis_peak_mm"], strict=True):
        frame = next(f for f in frames if f["step"] == row["peak_steps"][key])
        assert frame[key] == max(f[key] for f in frames[1:])
        assert frame[key] == pytest.approx(peak, abs=5.01e-9)
    json.dumps(row, allow_nan=False)


def test_named_step_weights_reject_ambiguous_and_invalid_overrides():
    pytest.importorskip("pinocchio")
    from compare_contact_wbc import trial

    name = "left_ankle_joint"
    for bad in [[("root_joint", 1.)], [(name, 1.)]*2, [(name, -1.)], [(name, np.nan)],
                [(name, [1.])], [(name, True)]]:
        with pytest.raises(ValueError):
            trial("tube", steps=1, joint_step_weights=bad)
    with pytest.raises(ValueError, match="bounded controller"):
        trial("weighted", steps=1, joint_step_weights=[(name, 1.)])


@pytest.mark.parametrize("mode, offset", [("axis_validation", 3456), ("axis_holdout", 3552)])
def test_early_propagation_changes_only_age_threshold_on_new_inputs(monkeypatch, mode, offset):
    import compare_contact_tube as study
    from dataclasses import replace

    assert study.AXIS_PROFILES["early275"] == replace(study.AXIS_PROFILES["split275"], propagate_after=4)
    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    assert study.AXIS_PROFILES["prop30"] == replace(study.AXIS_PROFILES["split275"], propagate_after=6)
    names = ["split275", "early275", "prop30"]
    rows = list(study.compare(86, recovery=mode, selected=names, cycles=2))
    assert [r["case"] for r in rows] == [offset+86]*3
    assert [c["propagate_after"] for c in calls] == [10, 4, 6]
    assert all(c["resume_delay"] == 10 for c in calls)
    assert all(r["restart_spike_steps"] == [1120, 2720] for r in rows)
    expected = {name: 4. for name, _ in study.UPPER_RADII}
    expected.update(left_ankle_joint=1.5, right_ankle_joint=1.5)
    for call in calls:
        assert dict(call["joint_step_weights"]) == expected
        assert call["torque_step_weight"] == 2.
    np.testing.assert_array_equal(calls[0]["encoder_filter"].schedule, calls[1]["encoder_filter"].schedule)


def test_axis_cli_applies_only_supported_overrides_to_all_backends(monkeypatch, capsys, tmp_path):
    pytest.importorskip("pinocchio")
    import runpy
    import sys

    script = Path(__file__).parents[2] / "scripts" / "compare_contact_wbc.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--steps", "4", "--reference", "mpc",
        "--forward-amplitude", ".015", "--com-tracking-axes", "50", "48", "48",
        "--joint-speed-damping", ".45", "8",
        "--com-kalman-axes", ".18", ".25", ".41", "--com-bias-limit", ".2",
        "--position-feedback-ramp", ".00275", "--position-feedback-curve", "quadratic",
        "--com-axis-radii", ".00398", ".00398", ".00395",
        "--torque-step-weight", "2", "--joint-step-weight", "left_ankle_joint", "1.5",
        "--joint-step-pair", "left_hip_roll_joint", "right_hip_roll_joint", "-0.5",
        "--joint-limit-margin", "right_shoulder_roll_joint", "0.003",
        "--html", str(tmp_path / "pair.html"),
    ])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(str(script), run_name="__main__")
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r["backend"] for r in rows] == ["weighted", "robust", "priority", "tube"]
    assert all(r["position_feedback_curve"] == "quadratic" for r in rows)
    assert all(r["forward_amplitude_m"] == .015 for r in rows)
    assert "com_kalman_alpha" not in rows[0] and "com_tracking_rate_per_s" not in rows[0]
    assert "joint_speed_damping" not in rows[0]
    assert all(r["joint_speed_damping"] == [.45, 8.] for r in rows[1:])
    assert all(r["com_kalman_alpha"] == [.18, .25, .41] for r in rows[1:])
    assert all(r["com_tracking_rate_per_s"] == [50, 48, 48] for r in rows[1:])
    assert "joint_step_weights" not in rows[0]
    assert "joint_step_pairs" not in rows[0]
    assert "joint_limit_margins_rad" not in rows[0]
    assert all(r["joint_limit_margins_rad"] == {"right_shoulder_roll_joint": .003} for r in rows[1:])
    assert all(r["trace_pair"] == ["left_hip_roll_joint", "right_hip_roll_joint"] for r in rows)
    assert all({"pairSum", "pairDiff"} <= r["peak_steps"].keys() for r in rows)
    assert all(r["joint_step_pairs"] == [["left_hip_roll_joint", "right_hip_roll_joint", -.5]]
               for r in rows[1:])
    assert all(r["joint_step_weights"] == {"left_ankle_joint": 1.5} for r in rows[1:])
    assert all("com_axis_radii_m" not in r for r in rows[:-1])
    assert rows[-1]["com_axis_radii_m"] == [.00398, .00398, .00395]


@pytest.mark.parametrize("smoothing", [{"com_reference_alpha": .4}, {"com_reference_kernel": (.2, .3, .5)}])
def test_tube_solve_prepares_one_soft_reference_and_keeps_raw_bounds(stance, monkeypatch, smoothing):
    robot, state = stance
    goal = robot.terms(state).com
    controller = TubeContactWBC(robot, state, com_radius=.004, **smoothing)
    controller.solve(state, goal)
    state = DynamicsState(state.q, state.v, .005)
    shifted = goal + [0., .0001, 0.]
    velocity = np.array([.0002, 0., 0.])
    expected = controller.formulate(state, shifted, target_velocity=velocity).problem
    prepare = controller._soft_reference
    solve = controller._solve_formulation
    calls = []

    def track(*args):
        calls.append(args)
        return prepare(*args)

    def compare(s, dt, form):
        for field in ("hessian", "gradient", "constraint", "lower", "upper"):
            np.testing.assert_array_equal(getattr(form.problem, field), getattr(expected, field))
        return solve(s, dt, form)

    monkeypatch.setattr(controller, "_soft_reference", track)
    monkeypatch.setattr(controller, "_solve_formulation", compare)
    with pytest.raises(ValueError, match="feedforward"):
        controller.solve(state, shifted, target_velocity=[0.])
    controller.solve(state, shifted, target_velocity=velocity)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][1], shifted)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_torque_pairs_preserve_bounds_and_use_last_successful_command(stance, kind):
    robot, state = stance
    target = robot.terms(state).com
    weights = np.ones(robot.na)
    weights[1], weights[6] = 4., 9.
    pairs = [[1, 6, -.5], [0, 5, 1.], [2, 7, -1.]]
    kwargs = {"com_radius": .02} if kind is TubeContactWBC else {}
    plain = kind(robot, state, torque_step_limit=.2, **kwargs)
    coupled = kind(robot, state, torque_step_limit=.2, torque_step_weight=weights,
                   torque_step_pairs=pairs, torque_curvature_weight=.1, **kwargs)
    pairs[0][2] = 2.
    assert coupled.torque_step_pairs[0] == (1, 6, -.5)
    initial = coupled.solve(state, target).command.torque
    np.testing.assert_allclose(plain.solve(state, target).command.torque, initial)
    before = plain.formulate(state, target).problem
    after = coupled.formulate(state, target).problem
    for field in ("constraint", "lower", "upper"):
        np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
    block = slice(robot.nv, robot.nv+robot.na)
    metric = np.diag(weights)
    metric[1, 6] = metric[6, 1] = -3.
    metric[0, 5] = metric[5, 0] = 1.
    metric[2, 7] = metric[7, 2] = -1.
    np.testing.assert_allclose((after.hessian-before.hessian)[block, block], metric)
    np.testing.assert_allclose((after.gradient-before.gradient)[block], -metric @ initial)
    changed = coupled.solve(state, target+[0., .005, 0.]).command.torque
    assert np.max(abs(changed-initial)) <= .2+1e-8
    third = coupled.formulate(state, target).problem
    np.testing.assert_allclose((third.gradient-before.gradient)[block],
                               -metric @ changed-.1*(2.*changed-initial))
    coupled.reset()
    np.testing.assert_array_equal(coupled.formulate(state, target).problem.hessian, before.hessian)


def test_reject_invalid_torque_pairs(stance):
    bad = [None, [0], [(1, 2)], [(0, 0, .5)], [(0, 1, .1), (1, 2, .2)]]
    bad.extend([[(i, 1, .5)] for i in (False, -1, .1, 19, "0")])
    bad.extend([[(0, 1, rho)] for rho in (True, np.nan, np.inf, -1.01, 1.1, [.5], "1")])
    for pairs in bad:
        with pytest.raises(ValueError, match="torque_step_pairs"):
            RobustContactWBC(*stance, torque_step_weight=1., torque_step_pairs=pairs)
    with pytest.raises(ValueError, match="positive weights"):
        RobustContactWBC(*stance, torque_step_pairs=[(0, 1, .5)])


def test_named_torque_pairs_report_actual_joint_changes(monkeypatch):
    pytest.importorskip("pinocchio")
    import compare_contact_wbc as demo

    commands = []
    solve = TubeContactWBC.solve

    def capture(controller, *args, **kwargs):
        result = solve(controller, *args, **kwargs)
        commands.append(result.command.torque.copy())
        return result

    monkeypatch.setattr(TubeContactWBC, "solve", capture)
    pair = ["left_hip_roll_joint", "right_hip_roll_joint", "-0.5"]
    frames = []
    row = demo.trial("tube", steps=30, torque_step_weight=2., joint_step_pairs=[pair],
                     trace_pair=pair[:2], frames=frames)
    assert row["joint_step_pairs"] == [[*pair[:2], -.5]]
    changes = np.diff(commands, axis=0)
    assert row["trace_pair"] == pair[:2]
    left, right = (row["joint_names"].index(name) for name in pair[:2])
    for key, sign in (("pairSum", 1.), ("pairDiff", -1.)):
        signal = abs(changes[:, left]+sign*changes[:, right])/np.sqrt(2.)
        np.testing.assert_allclose([f[key] for f in frames[2:]], signal, atol=5.01e-9)
        assert row["peak_steps"][key] == int(signal.argmax())+2
    per_joint = np.sqrt(np.mean(changes**2, axis=0))
    assert row["rms_joint_torque_change_Nm"] == pytest.approx(dict(zip(row["joint_names"], per_joint)))
    assert row["rms_all_torque_change_Nm"] == pytest.approx(np.sqrt(np.mean(changes**2)))
    assert row["rms_torque_change_Nm"] == pytest.approx(np.sqrt(np.mean(np.max(abs(changes), axis=1)**2)))
    assert "rms_all_torque_change_Nm" not in demo.trial("tube", steps=1)
    with pytest.raises(ValueError, match="actuated joint"):
        demo.trial("tube", steps=1, joint_step_pairs=[("root_joint", pair[1], .2)])
    with pytest.raises(ValueError, match="bounded controller"):
        demo.trial("weighted", steps=1, joint_step_pairs=[pair])


@pytest.mark.parametrize("mode, offset", [
    ("pair_random", 3648), ("pair_check", 3744), ("pair_holdout", 3840), ("axis_check", 3360),
])
def test_bilateral_profiles_pair_noise_and_isolate_feedback_distance(mode, offset, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    names = ["prop30", "roll50", "plain260", "roll260"]
    rows = list(study.compare(14, cycles=2, recovery=mode, selected=names))
    assert [r["profile"] for r in rows] == names
    pair = (("left_hip_roll_joint", "right_hip_roll_joint", -.5),)
    assert [c["joint_step_pairs"] for c in calls] == [(), pair, (), pair]
    assert [c["position_feedback_ramp"] for c in calls] == [.00275]*2+[.0026]*2
    for row, c in zip(rows, calls):
        assert row["case"] == offset+14
        assert row["restart_spike_steps"] == rows[0]["restart_spike_steps"]
        assert ("loss_start_step" in row) == (mode not in ("pair_random", "pair_holdout"))
        assert c["torque_step_limit"] == .5
        assert c["propagate_after"] == 6
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
        np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])


def test_shoulder_profile_tightens_only_roll_radii_and_delays_reacquisition(monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    rows = list(study.compare(74, cycles=2, recovery="pair_validation", selected=["roll260", "shoulder337"]))
    base, guard = calls
    assert [r["case"] for r in rows] == [4010, 4010]
    assert "loss_start_step" not in rows[0]
    assert rows[0]["restart_spike_steps"] == rows[1]["restart_spike_steps"]
    assert (base["resume_delay"], guard["resume_delay"]) == (10, 20)
    assert dict(guard["joint_radii"]) == dict(base["joint_radii"],
                                              left_shoulder_roll_joint=.337, right_shoulder_roll_joint=.337)
    assert guard["joint_step_pairs"] == base["joint_step_pairs"]
    assert guard["posture_radius"] == base["posture_radius"] == .35


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
@pytest.mark.parametrize("rate", [None, 8.])
def test_joint_limit_margin_respects_asymmetric_model_limits_and_posture_band(stance, kind, rate):
    robot, initial = stance
    model = robot.model
    idx = [model.joints[model.getJointId(f"{side}_shoulder_roll_joint")].idx_v-6
           for side in ("left", "right")]
    left, right = idx
    margin = np.zeros(robot.na)
    margin[idx] = .003
    opts = dict(posture_radius=.347, posture_rate=rate)
    if kind is TubeContactWBC:
        opts["com_radius"] = .04
    nominal = kind(robot, initial, **opts)
    guarded = kind(robot, initial, joint_limit_margin=margin, **opts)
    margin[:] = 0.
    guarded.reset()
    with pytest.raises(ValueError):
        guarded.joint_limit_margin.setflags(write=True)
    assert guarded.joint_limit_margin[left] == .003
    start = guarded._bounds_start+6
    # At the near physical stops only the inward-facing endpoints move.
    q = initial.q.copy()
    q[7+left], q[7+right] = -.3369, .3369
    state = DynamicsState(q, initial.v)
    target = robot.terms(state).com
    a = nominal.formulate(state, target).problem
    b = guarded.formulate(state, target).problem
    assert np.flatnonzero(a.lower != b.lower).tolist() == [start+left]
    assert np.flatnonzero(a.upper != b.upper).tolist() == [start+right]
    assert a.lower[start+left] < b.lower[start+left]
    assert a.upper[start+right] > b.upper[start+right]
    if rate is None:
        assert b.lower[start+left] == pytest.approx(-4.)
        assert b.upper[start+right] == pytest.approx(4.)
    q[7+left], q[7+right] = .3469, -.3469
    state = DynamicsState(q, initial.v)
    target = robot.terms(state).com
    a = nominal.formulate(state, target).problem
    b = guarded.formulate(state, target).problem
    for field in ("lower", "upper"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_joint_limit_margin_validation_and_zero_equivalence(stance):
    robot, state = stance
    for bad in (True, -1., np.nan, np.inf, 1j, np.zeros(robot.na+1), .341):
        with pytest.raises(ValueError, match="joint_limit_margin"):
            RobustContactWBC(robot, state, joint_limit_margin=bad)
    target = robot.terms(state).com
    a = RobustContactWBC(robot, state).formulate(state, target).problem
    b = RobustContactWBC(robot, state, joint_limit_margin=0.).formulate(state, target).problem
    for field in ("lower", "upper", "constraint", "gradient", "hessian"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("mode,offset,fixed", [
    ("limit_random", 4032, False), ("limit_check", 4128, True), ("limit_validation", 4224, False),
    ("pair_holdout", 3840, False), ("axis_check", 3360, True),
])
def test_limit_profiles_share_inputs_and_keep_the_physical_model_unchanged(mode, offset, fixed, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    names = ["shoulder337", "edge3", "bias60", "s340", "s380", "s420"]
    rows = list(study.compare(74, cycles=2, recovery=mode, selected=names))
    assert [r["profile"] for r in rows] == names
    assert all(r["case"] == offset+74 and ("loss_start_step" in r) == fixed for r in rows)
    assert calls[0]["joint_limit_margins"] == ()
    assert dict(calls[0]["joint_radii"])["right_shoulder_roll_joint"] == .337
    for c in calls[1:]:
        assert dict(c["joint_radii"])["right_shoulder_roll_joint"] == .347
        assert dict(c["joint_limit_margins"]) == dict(left_shoulder_roll_joint=.003,
                                                      right_shoulder_roll_joint=.003)
        assert c["joint_velocity_error"] == .018
        assert c["resume_delay"] == 20
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)
        np.testing.assert_array_equal(c["joint_velocity_noise"], calls[0]["joint_velocity_noise"])
        np.testing.assert_array_equal(c["joint_position_noise"], calls[0]["joint_position_noise"])
    assert [r["bias_limit_rad_s"] for r in rows] == [.009]*2+[.006]*4
    assert [c["position_feedback_curve"] for c in calls] == ["quadratic"]*3+["smoothstep"]*3
    assert [c["position_feedback_ramp"] for c in calls] == [.0026]*3+[.0034, .0038, .0042]


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_axis_tracking_and_kalman_use_independent_world_axes(stance, kind):
    robot, state = stance
    rates = np.array([24., 48., 44.])
    alpha = np.array([.18, .25, .41])
    opts = dict(com_radius=.01) if kind is TubeContactWBC else {}
    wbc = kind(robot, state, com_tracking_rate=rates.copy(), com_kalman_alpha=alpha.copy(),
               com_bias_limit=.2, **opts)
    base = kind(robot, state, **opts)
    for i, (r, a) in enumerate(zip(rates, alpha)):
        scalar = kind(robot, state, com_tracking_rate=r, com_kalman_alpha=a, com_bias_limit=.2, **opts)
        np.testing.assert_array_equal(np.array(wbc._observer_gains)[:, i], scalar._observer_gains)
    for arr in (wbc.com_tracking_rate, wbc.com_kalman_alpha, *wbc._observer_gains):
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    dt = .005
    target = robot.terms(state).com
    first = wbc.solve(state, target, dt)
    following = robot.integrate(state, first.acceleration, dt)
    q = following.q.copy()
    q[:3] += [1.e-6, -2.e-6, 3.e-6]
    now = DynamicsState(q, following.v, following.stamp)
    terms = robot.terms(now)
    v = np.array([.002, .004, -.003])
    p = target + [.001, -.002, .003]
    old = base.formulate(now, p, dt, target_velocity=v).problem
    new = wbc.formulate(now, p, dt, target_velocity=v).problem
    for key in ("constraint", "lower", "upper", "hessian"):
        np.testing.assert_array_equal(getattr(new, key), getattr(old, key))
    pole = (2.-rates*dt)/(2.+rates*dt)
    kp = (1.-pole)**2/dt**2
    kd = (1.-pole**2)/dt+.5*dt*kp
    prior = wbc._com_prediction
    residual = terms.com-prior.position
    _, beta, gamma = wbc._observer_gains
    velocity = prior.velocity+beta*residual/dt
    bias = np.clip(prior.bias+gamma*residual/dt**2, -.2, .2)
    correction = np.clip(bias+kd*(velocity-terms.com_velocity), -.2, .2)
    delta = (kp-60.)*(p-terms.com)+(kd-16.)*(v-terms.com_velocity)-correction
    np.testing.assert_allclose((new.gradient-old.gradient)[:robot.nv],
                               -1000.*terms.com_jacobian.T @ delta, atol=1.e-9)
    wbc.com_tracking_rate = [30., 40., 50.]
    assert wbc._com_prediction is prior
    wbc.reset()
    assert wbc._com_prediction is None


def test_axis_gain_validation_and_tracking_schedule(stance):
    from types import SimpleNamespace
    from contact_packets import AgeTrackingRate

    for key in ("com_kalman_alpha", "com_tracking_rate"):
        for bad in ([.2, .3], [0., .2, .3], [.1, np.inf, .3], [True]*3, [[.1, .2, .3]]):
            with pytest.raises(ValueError, match=key):
                RobustContactWBC(*stance, com_bias_limit=.2, **{key: bad})
    with pytest.raises(ValueError, match="com_kalman_alpha"):
        RobustContactWBC(*stance, com_kalman_alpha=[.2, 1., .3], com_bias_limit=.2)
    robot, state = stance
    wbc = RobustContactWBC(*stance, com_tracking_rate=[32., 401., 48.])
    with pytest.raises(ValueError, match="com_tracking_rate"):
        wbc.formulate(state, robot.terms(state).com, .005)
    stream = SimpleNamespace(age_steps=11)
    for invalid in (4., [48., 4., 48.], [np.nan]*3, [20., 30.]):
        with pytest.raises(ValueError, match="nominal"):
            AgeTrackingRate(stream, invalid)
    schedule = AgeTrackingRate(stream, [32., 48., 48.])
    for _ in range(40):
        rate = schedule()
    np.testing.assert_array_equal(rate, [28., 44., 44.])
    stream.age_steps = 1
    for _ in range(80):
        rate = schedule()
    np.testing.assert_array_equal(rate, [32., 48., 48.])
    assert schedule.minimum == [28., 44., 44.]


def test_figure_eight_derivatives_and_axis_telemetry(stance):
    from compare_contact_wbc import DynamicsDemo, URDF, trial

    demo = DynamicsDemo(URDF, forward_amplitude=.015)
    for t in (.33, 1., 3., 7.97):
        h = 1.e-5
        v, a = demo.target_derivatives(t)
        np.testing.assert_allclose(v, (demo.target(t+h)-demo.target(t-h))/(2*h), atol=1.e-10)
        dv = demo.target_derivatives(t+h)[0]-demo.target_derivatives(t-h)[0]
        np.testing.assert_allclose(a, dv/(2*h), atol=1.e-10)
    for bad in (True, -.01, .051, np.nan, [.01]):
        with pytest.raises(ValueError, match="forward_amplitude"):
            DynamicsDemo(URDF, forward_amplitude=bad)
    with pytest.raises(ValueError, match="forward_amplitude"):
        DynamicsDemo(URDF, motion="stand", forward_amplitude=.01)
    frames = []
    row = trial("tube", reference="mpc", steps=35, forward_amplitude=.01, frames=frames,
                com_tracking_rate=(50., 48., 48.), com_kalman_alpha=(.18, .25, .41), com_bias_limit=.2)
    assert row["completed_steps"] == 35
    assert row["forward_amplitude_m"] == .01
    assert row["com_tracking_rate_per_s"] == [50., 48., 48.]
    assert row["com_kalman_alpha"] == [.18, .25, .41]
    assert np.linalg.norm(row["com_axis_rms_mm"]) == pytest.approx(row["com_rms_mm"])
    for axis, rms in zip(("errorX", "errorY", "errorZ"), row["com_axis_rms_mm"]):
        series = [f[axis] for f in frames[1:]]
        assert np.sqrt(np.mean(np.square(series))) == pytest.approx(rms, abs=6.e-9)
        assert frames[row["peak_steps"][axis]][axis] == max(series)


@pytest.mark.parametrize("mode,offset,fixed", [
    ("response_random", 4320, False), ("response_check", 4416, True),
    ("response_validation", 4512, False), ("axis_check", 3360, True),
])
def test_response_sweep_preserves_matching_inputs_and_schedule(mode, offset, fixed, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    profiles = ["bias60", "kf18", "xyz", "xyz280", "x32", "x50"]
    reports = list(study.compare(14, recovery=mode, cycles=2, selected=profiles, forward_amplitude=.015))
    assert [r["profile"] for r in reports] == profiles
    assert [c["com_kalman_alpha"] for c in calls] == [.41, .18]+[(.18, .25, .41)]*4
    assert [c["position_feedback_ramp"] for c in calls] == [.0026]*3+[.0028]*3
    assert [c["com_tracking_rate"] for c in calls] == [48.]*4+[(32., 48., 48.), (50., 48., 48.)]
    for r, c in zip(reports, calls):
        assert r["case"] == offset+14 and ("loss_start_step" in r) == fixed
        assert c["forward_amplitude"] == .015
        assert c["joint_velocity_error"] == .018
        assert c["encoder_filter"] is c["tracking_schedule"].stream
        np.testing.assert_array_equal(c["tracking_schedule"].nominal, c["com_tracking_rate"])
        for key in ("joint_velocity_noise", "joint_position_noise", "push"):
            np.testing.assert_array_equal(c[key], calls[0][key])
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)


@pytest.mark.parametrize("kind", [RobustContactWBC, PriorityContactWBC, TubeContactWBC])
def test_joint_speed_damping_only_changes_posture_gradient(stance, kind):
    robot, initial = stance
    options = dict(com_radius=.004) if kind is TubeContactWBC else {}
    plain = kind(robot, initial, **options)
    setting = np.array([.75, 6.])
    damped = kind(robot, initial, joint_speed_damping=setting, **options)
    setting[:] = 0.
    damped.reset()
    assert damped.joint_speed_damping == (.75, 6.)
    velocity = initial.v.copy()
    velocity[-6:] = [1., -.75, .5, -1.25, .75, 0.]
    state = DynamicsState(initial.q, velocity)
    goal = robot.terms(state).com
    before = plain.formulate(state, goal).problem
    after = damped.formulate(state, goal).problem
    delta = np.zeros_like(before.gradient)
    delta[robot.nv-6:robot.nv] = [1.5, 0., 0., -3., 0., 0.]
    np.testing.assert_allclose(after.gradient-before.gradient, delta, atol=1.e-12)
    for field in ("hessian", "constraint", "lower", "upper"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field))


def test_joint_speed_damping_validation(stance):
    for bad in (1., [1.], [.1, 1., 2.], [-.1, 1.], [0., 0.], [1., -1.],
                [np.inf, 1.], [.4, np.nan], ["0", "1"], [True, True]):
        with pytest.raises(ValueError, match="joint_speed_damping"):
            RobustContactWBC(*stance, joint_speed_damping=bad)
    assert RobustContactWBC(*stance, joint_speed_damping=(0, 1)).joint_speed_damping == (0., 1.)


def test_joint_speed_telemetry_uses_accepted_plant_states(stance, monkeypatch):
    import compare_contact_wbc as study
    velocities, frames = [], []
    advance = study.FixedContactSimulator.write

    def record(self, *args, **kwargs):
        result = advance(self, *args, **kwargs)
        velocities.append(self.read().v[6:].copy())
        return result

    monkeypatch.setattr(study.FixedContactSimulator, "write", record)
    row = study.trial("tube", steps=60, joint_speed_damping=(.001, 10.), frames=frames)
    speed = np.abs(velocities)
    i, j = np.unravel_index(speed.argmax(), speed.shape)
    assert row["joint_speed_damping"] == [.001, 10.]
    assert row["peak_joint_speed_rad_s"] == speed.max()
    assert row["rms_joint_speed_rad_s"] == pytest.approx(np.sqrt(np.mean(speed**2)))
    assert row["fastest_joint"] == row["joint_names"][j]
    assert row["peak_steps"]["jointSpeed"] == i+1
    assert frames[i+1]["jointSpeedJoint"] == j
    assert frames[i+1]["jointSpeed"] == pytest.approx(speed.max(), abs=5.1e-9)


@pytest.mark.parametrize("mode,offset", [("speed_random", 4608), ("speed_validation", 4704),
                                         ("speed_holdout", 4800), ("speed_check", 4896)])
def test_speed_sweep_preserves_disturbances_and_damping(mode, offset, monkeypatch):
    import compare_contact_tube as study

    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    reports = list(study.compare(14, recovery=mode, cycles=2))
    if mode == "speed_check":
        assert [r["profile"] for r in reports] == ["kf18", "kf45", "d285", "d30"]
        assert [c["position_feedback_ramp"] for c in calls] == [.0026, .0026, .00285, .003]
        assert [c["joint_speed_damping"] for c in calls] == [None]+[(.45, 8.)]*3
        assert all(r["loss_start_step"] == 960 for r in reports)
    elif mode == "speed_holdout":
        assert [r["profile"] for r in reports] == ["kf18", "kf45", "r30", "d30"]
        assert [c["position_feedback_ramp"] for c in calls] == [.0026]*2+[.003]*2
        assert [c["joint_speed_damping"] for c in calls] == [None, (.45, 8.)]*2
    else:
        assert [c["joint_speed_damping"] for c in calls] == [None]*2+[(.8, 10.)]*2+[(.45, 8.)]*2
    for r, c in zip(reports, calls):
        assert r["case"] == offset+14
        assert r["restart_spike_steps"] == reports[0]["restart_spike_steps"]
        assert r["dropped_packets"] == 320
        for key in ("joint_velocity_noise", "joint_position_noise", "push"):
            np.testing.assert_array_equal(c[key], calls[0][key])
        np.testing.assert_array_equal(c["encoder_filter"].schedule, calls[0]["encoder_filter"].schedule)


def test_speed_holdout_can_recheck_d285_without_altering_original_sweep(monkeypatch):
    import compare_contact_tube as study
    calls = []
    monkeypatch.setattr(study, "trial", lambda backend, **kw: calls.append(kw) or {})
    report, = study.compare(2, recovery="speed_holdout", selected=["d285"], forward_amplitude=.025)
    assert report["case"] == 4802 and report["profile"] == "d285"
    assert calls[0]["joint_speed_damping"] == (.45, 8.)
    assert calls[0]["position_feedback_ramp"] == .00285
