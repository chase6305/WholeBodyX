"""Gauss-Newton MPC for translations of fixed-base robot frames."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np

from ._frame_qp import _FrameQP
from .mpc import (
    PlanResult, _JointMPC, _MPCSettings, _joint_plan_violation, _preview_positions, _time_window,
)
from .qp import QPResult, _real_qp_array
from .types import array


@dataclass(frozen=True)
class _Rollout:
    v: np.ndarray
    q: np.ndarray
    error: np.ndarray
    cost: float


class FrameTrackingMPC(_JointMPC):
    """Track world-frame positions under a discrete joint integrator.

    Supply a fixed-base RobotModel with world-aligned frame Jacobians (linear
    rows first). solve and solve_trajectory map joint references through the
    model. solve_positions accepts Cartesian targets directly. At each knot
    tracking_weight (terminal_weight at the last knot) multiplies the weighted
    frame errors and posture error. control_weight penalizes joint velocities.

    Each iteration solves a constrained Gauss-Newton QP and checks the true
    tracking cost. A successful plan is feasible within the prediction window.
    Neither global optimality nor reaching a target is guaranteed.
    """

    def __init__(
        self, model, frames, *, limits=None, horizon=10, dt=0.05, tracking_weight=10.,
        terminal_weight=30., control_weight=0.01, posture_weight=0.005, frame_weights=None,
        max_iterations=4, solver=None,
    ):
        limits = model.limits if limits is None else limits
        self._settings = _MPCSettings(
            limits, horizon, dt, tracking_weight, control_weight, terminal_weight
        )
        joints = self.limits.lower.size
        if len(model.joint_names) != joints:
            raise ValueError("model and limit dimensions differ")
        frames = (frames,) if isinstance(frames, str) else tuple(frames)
        if (not frames or any(not isinstance(f, str) or not f for f in frames)
                or len(set(frames)) != len(frames)):
            raise ValueError("frames must be distinct nonempty names")
        if (isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer))
                or max_iterations < 1):
            raise ValueError("max_iterations must be a positive integer")
        if (isinstance(posture_weight, bool) or not isinstance(posture_weight, Real)
                or not 0. <= posture_weight < float("inf")):
            raise ValueError("posture_weight must be finite and nonnegative")
        weights = np.ones(len(frames)) if frame_weights is None else frame_weights
        weights = _real_qp_array(weights, 1, "frame_weights")
        if weights.shape != (len(frames),) or np.any(weights <= 0):
            raise ValueError("one positive weight is required per frame")
        self._model = model
        self._frames = frames
        self._steps = int(max_iterations)
        self._last_plan = None
        self._costs = ()
        self.solver = solver
        w = np.full((self.horizon, 1), self.tracking_weight)
        w[-1] = self.terminal_weight
        with np.errstate(over="ignore"):
            self._wp = w * float(posture_weight)
            self._wf = w * np.repeat(weights, 3)
        if not np.isfinite(self._wp).all() or not np.isfinite(self._wf).all():
            raise ValueError("combined tracking weights must be finite")
        self._qp = _FrameQP(self.horizon, joints, self.control_weight, self.limits.acceleration is not None)

    frames = property(lambda self: self._frames)

    @property
    def last_costs(self):
        """True cost of the start and each accepted step of the last successful solve."""
        return self._costs

    def reset(self):
        if self.solver is not None:
            self.solver.reset()
        self._last_plan = None
        self._costs = ()

    def solve(self, state, goal):
        """Track the frame positions and posture of one joint configuration."""
        self._validate_state(state)
        point = _real_qp_array(goal, 1, "goal")
        if point.shape != state.q.shape:
            raise ValueError("goal and state dimensions differ")
        posture = np.broadcast_to(point, (self.horizon, state.q.size))
        return self._solve(state, posture, self._positions(point[None]))

    def solve_trajectory(self, state, targets):
        """Track a JointTrajectory or a joint sequence with N or N+1 rows."""
        self._validate_state(state)
        knots = _preview_positions(state, targets, self.dt, self.horizon, include_current=False)
        posture = knots[-self.horizon:]
        return self._solve(state, posture, self._positions(posture))

    def solve_positions(self, state, positions, *, posture=None):
        """Track (frames, 3) or (horizon, frames, 3) positions in metres.

        Row zero of a sequence is the first future knot. posture is a fixed
        joint reference, defaulting to the measured configuration.
        """
        self._validate_state(state)
        points = np.asarray(positions)
        if points.shape == (len(self.frames), 3):
            points = points[None]
        elif points.shape != (self.horizon, len(self.frames), 3):
            raise ValueError("expected one 3-D position per frame, fixed or at every future knot")
        points = _real_qp_array(points, 3, "frame targets")
        posture = state.q if posture is None else _real_qp_array(posture, 1, "posture")
        if posture.shape != state.q.shape:
            raise ValueError("posture and state dimensions differ")
        return self._solve(state, np.broadcast_to(posture, (self.horizon, state.q.size)),
                           points.reshape(len(points), -1))

    def _validate_state(self, state):
        self.limits.check_state(state)
        _time_window(state.stamp, self.dt, self.horizon)

    def _positions(self, q):
        batch = getattr(self._model, "frame_translations", None)
        if callable(batch):
            points = batch(q, self.frames)
        else:
            points = [[np.copy(self._model.pose(qi, f).translation) for f in self.frames] for qi in q]
        result = _real_qp_array(points, 3, "frame positions")
        if result.shape != (len(q), len(self.frames), 3):
            raise ValueError("invalid frame position dimensions")
        return result.reshape(len(q), -1)

    def _jacobians(self, q):
        batch = getattr(self._model, "translation_jacobians", None)
        if callable(batch):
            result = _real_qp_array(batch(q, self.frames), 4, "translation Jacobians")
            if result.shape != (len(q), len(self.frames), 3, q.shape[1]):
                raise ValueError("invalid translation Jacobian dimensions")
        else:
            jac = [[np.copy(self._model.jacobian(qi, f)) for f in self.frames] for qi in q]
            result = _real_qp_array(jac, 4, "frame Jacobians")
            if result.shape != (len(q), len(self.frames), 6, q.shape[1]):
                raise ValueError("frame Jacobian must be 6 by joints")
            result = result[:, :, :3]
        return result.reshape(len(q), -1, q.shape[1])

    def _bounds(self, state):
        limits, n = self.limits, self.horizon
        speed = np.tile(limits.velocity, (n, 1))
        lo = [np.tile((limits.lower - state.q)/self.dt, (n, 1)), -speed]
        hi = [np.tile((limits.upper - state.q)/self.dt, (n, 1)), speed]
        if limits.acceleration is not None:
            delta = np.tile(self.dt*limits.acceleration, (n, 1))
            lo.append(-delta)
            hi.append(delta)
            lo[-1][0] += state.v
            hi[-1][0] += state.v
        return np.vstack(lo).ravel(), np.vstack(hi).ravel()

    def _linearize(self, state, posture, plan):
        # Unknowns x = (q - q_measured) / dt. Approximate each frame error
        # by e(x0) + dt*J*(x - x0). Only the effort cost couples knots.
        jac = self._jacobians(plan.q)
        x0 = np.cumsum(plan.v, axis=0)
        intercept = plan.error - self.dt*np.einsum("ijk,ik->ij", jac, x0)
        jt = jac.transpose(0, 2, 1) * self._wf[:, None, :]
        blocks = jt @ jac + self._wp[:, :, None]*np.eye(state.q.size)
        blocks = .5*blocks + .5*blocks.transpose(0, 2, 1)
        g = self._wp*(state.q - posture) + np.einsum("ijk,ik->ij", jt, intercept)
        return blocks*self.dt*self.dt, g.ravel()*self.dt, x0.ravel()

    def _evaluate(self, state, v, posture, target):
        q = state.q + self.dt*np.cumsum(v, axis=0)
        error = self._positions(q) - target
        cost = .5 * (np.sum(self._wf * error**2) + np.sum(self._wp * (q - posture)**2)
                     + self.control_weight * np.sum(v**2))
        if not np.isfinite(cost):
            raise ValueError("nonfinite frame objective")
        return _Rollout(v, q, error, float(cost))

    def _initial(self, state, posture, target):
        # The feasible first command closest to zero followed by maximal
        # braking minimizes forced travel. Braking can end after the horizon.
        lo = np.maximum(-self.limits.velocity, (self.limits.lower - state.q)/self.dt)
        hi = np.minimum(self.limits.velocity, (self.limits.upper - state.q)/self.dt)
        v = np.zeros_like(posture)
        if self.limits.acceleration is None:
            v[0] = np.clip(0., lo, hi)
        else:
            slew = self.dt*self.limits.acceleration
            lo = np.maximum(lo, state.v - slew)
            hi = np.minimum(hi, state.v + slew)
            first = np.clip(0., lo, hi)
            v = np.sign(first)*np.maximum(0., abs(first) - np.arange(self.horizon)[:, None]*slew)
        line = np.clip((posture[-1] - state.q)/(self.horizon*self.dt), lo, hi)
        best = None
        for seed in (v, self._warm_velocities(state), np.broadcast_to(line, v.shape)):
            if seed is None:
                continue
            nodes = np.vstack((state.q, state.q + self.dt*np.cumsum(seed, axis=0)))
            if _joint_plan_violation(self.limits, nodes, seed, state.v, self.dt) > 1e-7:
                continue
            trial = self._evaluate(state, seed, posture, target)
            if best is None or trial.cost < best.cost:
                best = trial
        return best

    def _bend(self, state, posture, target, start, bounds):
        # At full extension radial targets have zero first-order gradient.
        # Try acceleration ramps projected into the translation null space.
        # Keep improvements cumulatively so two straight arms can both move.
        if np.any(start.v) or np.max(np.abs(start.error)) < 1e-8:
            return start
        j = self._jacobians(start.q[:1])[0]
        e = np.sum(self._wf * start.error, axis=0).reshape(-1, 3)
        gradient = np.einsum("ijk,ij->ik", j.reshape(-1, 3, state.q.size), e)
        if not np.any(np.linalg.norm(gradient, axis=1) < 1e-9*np.linalg.norm(e, axis=1)):
            return start
        projector = np.eye(state.q.size) - np.linalg.pinv(j, rcond=1e-9) @ j
        best = start
        lo, hi = bounds
        for direction in projector.T:
            if np.max(abs(direction)) < 1e-8:
                continue
            direction[abs(direction) < 1e-10] = 0.
            ramp = np.arange(1, self.horizon + 1)[:, None]*direction
            change = self._qp.constraint @ np.cumsum(ramp, axis=0).ravel()
            current = best.v
            values = self._qp.constraint @ np.cumsum(current, axis=0).ravel()
            active = change != 0.
            for sign in (1., -1.):
                delta = sign*change
                room = np.where(delta > 0., hi, lo) - values
                step = np.min(room[active] / delta[active])
                if step <= 0.:
                    continue
                for fraction in (1., .25):
                    trial = self._evaluate(state, current + sign*step*fraction*ramp, posture, target)
                    if trial.cost < best.cost:
                        best = trial
                        break
        return best

    def _solve(self, state, posture, target):
        start = self._initial(state, posture, target)
        if start is None:
            return PlanResult(QPResult("infeasible", detail="no feasible braking rollout"))
        bounds = self._bounds(state)
        plan = self._bend(state, posture, target, start, bounds)
        trace = [plan.cost]
        iterations = 0
        for _ in range(self._steps):
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    blocks, g, x0 = self._linearize(state, posture, plan)
                    result = self._qp.solve(blocks, g, *bounds, x0, self.solver)
            except (np.linalg.LinAlgError, FloatingPointError) as exc:
                return PlanResult(QPResult("error", iterations=iterations, detail=str(exc)))
            iterations += result.iterations
            if not result.success:
                return PlanResult(replace(result, iterations=iterations))
            dv = (self._qp.difference @ result.x).reshape(plan.v.shape) - plan.v
            slope = float((self._qp.multiply(blocks, x0) + g) @ (result.x - x0))
            scale = max(plan.cost, self.control_weight)
            if slope > 1e-6*scale:
                return PlanResult(QPResult("error", iterations=iterations, detail="non-descent QP step"))
            if slope >= -1e-11*scale or np.max(np.abs(dv)) < 1e-8:
                break
            # Convex combinations preserve all affine joint constraints.
            # Evaluate true forward kinematics at each backtracking trial.
            for n in range(15):
                step = .5**n
                trial = self._evaluate(state, plan.v + step*dv, posture, target)
                if trial.cost < plan.cost and trial.cost <= plan.cost + 1e-4*step*slope:
                    plan = trial
                    trace.append(plan.cost)
                    break
            else:
                return PlanResult(QPResult("error", iterations=iterations, detail="frame line search failed"))
        nodes = np.vstack((state.q, plan.q))
        violation = _joint_plan_violation(self.limits, nodes, plan.v, state.v, self.dt)
        decision = array(plan.v.ravel(), 1, "frame velocities")
        result = QPResult("solved", decision, iterations, violation, f"{len(trace)-1} frame steps")
        reply = self._plan_result(state, result, kind="frame MPC")
        if reply.plan is not None:
            self._costs = tuple(trace)
        return reply
