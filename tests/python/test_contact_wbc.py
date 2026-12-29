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


def test_exact_com_and_projected_requests_have_no_feasible_descent(stance, serial_linprog):
    robot, state = stance
    basis = np.zeros((robot.nv, 2))
    basis[0, 0], basis[1, 1] = 1., 5.
    controller = PriorityContactWBC(robot, state, force_basis=basis)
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


def test_contact_projection_rechecks_the_warm_start_and_retries_cold(stance, monkeypatch):
    import wholebodyx.contact_wbc as contact

    robot, state = stance
    target = robot.terms(state).com
    controller = PriorityContactWBC(robot, state)
    attempts = []

    def solve(acceleration):
        return controller.solve(state, target, target_acceleration=[0., acceleration, 0.])

    def project(*args):
        attempts.append(args[-1] is not None)
        if attempts == [True]:
            raise ArithmeticError("stale projection")
        return _project_contact(*args)

    first = solve(5.)
    monkeypatch.setattr(contact, "_project_contact", project)
    retry = solve(5.)
    assert attempts == [True, False]
    np.testing.assert_allclose(retry.solver.x, first.solver.x, atol=1.e-8)
    warm = solve(5.)
    assert attempts[-1] is True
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


def test_posture_rate_bounds_trapezoidal_motion_toward_each_limit(stance):
    robot, initial = stance
    dt, rate, radius = .005, 8., .2
    q, v = initial.q.copy(), initial.v.copy()
    q[7:9] += [.16, -.16]
    v[6:8] = [.2, -.2]
    state = DynamicsState(q, v)
    target = robot.terms(state).com
    controller = PriorityContactWBC(robot, initial, posture_radius=radius, posture_rate=rate)
    problem, terms, _ = controller.formulate(state, target, dt)
    start = robot.nv + len(terms.contact_jacobian) + 6
    acc = np.array([problem.upper[start], problem.lower[start+1]])
    assert acc[0] < 0. and acc[1] > 0.
    # Saturation must give equality in the filtered position bound, even
    # when the current speed would fit the discrete stopping constraint.
    e = q[7:9]-initial.q[7:9]
    z = e+v[6:8]/rate
    next_v = v[6:8]+dt*acc
    next_z = e+.5*dt*(v[6:8]+next_v)+next_v/rate
    rho = (1.-.5*rate*dt)/(1.+.5*rate*dt)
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
def test_tube_invariance_for_every_forward_force_corner(stance, dt, rate):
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
                                force_basis=basis)
    ref = CoMReference(terms.com-e, 0., dt, terms.com_velocity-v, feedforward)
    control = controller.step(state, ref, dt)
    assert visits == [state.stamp]
    rho = (1.-.5*rate*dt)/(1.+.5*rate*dt)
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
