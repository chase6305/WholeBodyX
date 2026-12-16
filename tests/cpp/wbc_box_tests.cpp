#include "wholebodyx/control.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace wholebodyx;

namespace {
void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void check_optimum(const QuadraticProgram& p, const ControlResult& result, double tol = 1e-12) {
  check(result.command && result.solver.success(), "missing WBC command");
  check(result.solver.detail == "WBC box optimum", "unexpected fallback");
  const auto& x = result.solver.x;
  check((x.array() == result.command->velocity.array()).all(), "different command and solution");
  check(result.solver.violation == 0. && (x.array() >= p.lower.array()).all() &&
            (x.array() <= p.upper.array()).all(), "inexact velocity bounds");
  // Independently evaluate stationarity and both one-sided derivatives.
  const Vector gradient = p.hessian * x + p.gradient;
  for (Eigen::Index i = 0; i < x.size(); ++i) {
    if (x[i] < p.upper[i]) check(gradient[i] >= -tol, "can improve by increasing velocity");
    if (x[i] > p.lower[i]) check(gradient[i] <= tol, "can improve by decreasing velocity");
  }
}

void check_all_faces() {
  // Construct solutions with prescribed KKT signs for all 3^4 combinations
  // of lower, interior and upper velocities, independent of either solver.
  const JointLimits limits{Vector::Constant(4, -1.), Vector::Ones(4), Vector::Ones(4),
                           Vector::Constant(4, 2.)};
  const RobotState state{Vector::Zero(4), (Vector(4) << .2, -.3, .1, -.1).finished(), 0.};
  const auto bounds = limits.velocity_bounds(state, .1);
  KinematicWBC wbc(limits, .25, .5);
  const Matrix identity = Matrix::Identity(4, 4);
  const Matrix j = (Matrix(2, 4) << 1., -1., 2., .5, 2., .5, -1., -1.).finished();
  const Vector weights = (Vector(2) << .25, 1.5).finished();
  const Matrix h = 1.75 * identity + j.transpose() * weights.asDiagonal() * j;
  for (int code = 0; code < 81; ++code) {
    int digits = code;
    Vector expected(4), gradient(4);
    for (int i = 0; i < 4; ++i, digits /= 3) {
      const int face = digits % 3 - 1;
      expected[i] = face < 0 ? bounds.first[i] : face > 0 ? bounds.second[i] : state.v[i];
      gradient[i] = -face * (.1 + .2 * i);
    }
    const Vector target = h * expected - .5 * state.v - gradient;
    const std::vector<LinearTask> tasks{{identity, target, Vector::Ones(4)},
                                        {j, Vector::Zero(2), weights}};
    const auto result = wbc.step(state, tasks, .1);
    check_optimum(wbc.formulate(state, tasks, .1), result);
    check((result.solver.x - expected).cwiseAbs().maxCoeff() < 1e-12,
          "incorrect optimum on prescribed box face");
  }
}

void check_diagonal() {
  const JointLimits limits{Vector::Constant(2, -2.), Vector::Constant(2, 2.), Vector::Ones(2), {}};
  const RobotState state{Vector::Zero(2), (Vector(2) << .5, -.5).finished(), 0.};
  KinematicWBC wbc(limits, .25, .5);
  LinearTask task{Matrix::Identity(2, 2), (Vector(2) << .2, -4.).finished(),
                  (Vector(2) << 2., 3.).finished()};
  const auto result = wbc.step(state, {task}, .1);
  check_optimum(wbc.formulate(state, {task}, .1), result);
  check(result.solver.iterations == 0 && std::abs(result.solver.x[0] - .65 / 2.75) < 1e-14 &&
            result.solver.x[1] == -1., "incorrect weighted posture solution");
  check_optimum(wbc.formulate(state, {}, .1), wbc.step(state, {}, .1));

  // Tiny off-diagonal entries can make observable contributions to J' W v.
  task.jacobian(0, 1) = 1e-14;
  task.target_velocity[0] = 1e12;
  const auto p = wbc.formulate(state, {task}, .1);
  check(p.hessian(0, 1) == 2e-14 && std::abs(p.gradient[1] - 12.23) < 1e-14,
        "nearly diagonal posture task lost its coupling");
}

void check_identity_detection() {
  constexpr int n = 9;
  const JointLimits limits{Vector::Constant(n, -2.), Vector::Constant(n, 2.), Vector::Ones(n), {}};
  const RobotState state{Vector::Zero(n), Vector::Zero(n), 0.};
  KinematicWBC wbc(limits, 1.);
  LinearTask task{Matrix::Identity(n, n), Vector::Zero(n), Vector::Ones(n)};
  // Cover both sides of every diagonal entry, including vectorization tails.
  // The square of this coupling underflows, but its gradient contribution is 1.
  for (int i = 0; i < n; ++i) {
    task.target_velocity[i] = 1e200;
    for (int j = 0; j < n; ++j) {
      if (i == j) continue;
      task.jacobian(i, j) = 1e-200;
      const auto p = wbc.formulate(state, {task}, .1);
      check(std::abs(p.gradient[j] + 1.) < 1e-14, "small off-diagonal entry was ignored");
      task.jacobian(i, j) = 0.;
    }
    task.target_velocity[i] = 0.;
  }
  task.jacobian(8, 8) = std::nextafter(1., 0.);
  task.target_velocity[8] = 1.;
  check(wbc.formulate(state, {task}, .1).gradient[8] == -task.jacobian(8, 8),
        "rounded a nonunit diagonal entry to one");
  task.jacobian(8, 8) = 1.;
  task.jacobian(7, 0) = std::numeric_limits<double>::quiet_NaN();
  bool rejected = false;
  try {
    wbc.step(state, {task}, .1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "nonfinite matrix passed as an identity");
}

void check_dense_handoff() {
  struct Capture final : QPSolver {
    QuadraticProgram last;
    int calls = 0;
    void reset() override { calls = 0; }
    QPResult solve(const QuadraticProgram& p, const Vector&) override {
      p.validate();
      last = p;
      ++calls;
      return {"solved", Vector::Zero(p.gradient.size()), 1, 0., "captured"};
    }
  };
  const auto capture = std::make_shared<Capture>();
  const JointLimits limits{Vector::Constant(2, -2.), Vector::Constant(2, 2.), Vector::Ones(2), {}};
  const RobotState state{Vector::Zero(2), (Vector(2) << .25, -.5).finished(), 0.};
  KinematicWBC injected(limits, .25, .5, capture), direct(limits, .25, .5);
  const Matrix identity = Matrix::Identity(2, 2);
  const LinearTask posture{identity, (Vector(2) << 1., -2.).finished(),
                           (Vector(2) << .5, 2.).finished()};
  const LinearTask coupled{(Matrix(1, 2) << 2., -1.).finished(), Vector::Ones(1), Vector::Ones(1)};
  const std::vector<std::vector<LinearTask>> cases{
      {}, {posture, posture}, {posture, coupled, posture}, {coupled, posture}, {posture}};
  for (const auto& tasks : cases) {
    Matrix h = .75 * identity;
    Vector g = -.5 * state.v;
    for (const auto& task : tasks) {
      h += task.jacobian.transpose() * task.weight.asDiagonal() * task.jacobian;
      g -= task.jacobian.transpose() * task.weight.asDiagonal() * task.target_velocity;
    }
    const auto p = direct.formulate(state, tasks, .1);
    check_optimum(p, direct.step(state, tasks, .1));
    const auto result = injected.step(state, tasks, .1);
    check(result.command && result.solver.detail == "captured", "custom solver was bypassed");
    for (const QuadraticProgram& problem : {p, capture->last}) {
      check(problem.constraint == identity && problem.hessian == h && problem.gradient == g &&
                problem.lower == -Vector::Ones(2) && problem.upper == Vector::Ones(2),
            "missing or incorrect dense WBC data");
    }
  }
  check(capture->calls == static_cast<int>(cases.size()), "incorrect number of custom solves");
  injected.reset();
  check(capture->calls == 0, "custom reset was bypassed");
}

void check_repeated_corner() {
  const JointLimits limits{Vector::Constant(4, -2.), Vector::Constant(4, 2.), Vector::Ones(4), {}};
  const RobotState state{Vector::Zero(4), Vector::Zero(4), 0.};
  KinematicWBC wbc(limits, .01);
  // Clamping all three overshoots repeatedly visits (-1, 1, 1, 1).
  // Only joints 0 and 2 belong on the boundary. Test both directions.
  const Matrix j = (Matrix(3, 4) << 0., -2., 0., 1., 1., 2., -2., 3.,
                    -1., -3., 1., -3.).finished();
  const Vector target = (Vector(3) << -1., -6., 2.).finished();
  for (double sign : {1., -1.}) {
    const LinearTask task{j, sign * target, Vector::Ones(3)};
    const auto p = wbc.formulate(state, {task}, .1);
    const auto actual = wbc.step(state, {task}, .1);
    check_optimum(p, actual);
    const auto& x = actual.solver.x;
    check(x[0] == -sign && x[2] == sign && std::abs(x[1]) < 1. && std::abs(x[3]) < 1.,
          "incorrect active bounds after leaving a corner");
  }
}

void check_correlated_columns() {
  // Scalar coordinate sweeps exhausted the update budget on these pairs.
  constexpr int n = 20;
  const JointLimits limits{Vector::Constant(n, -2.), Vector::Constant(n, 2.), Vector::Ones(n), {}};
  const RobotState state{Vector::Zero(n), Vector::Zero(n), 0.};
  KinematicWBC wbc(limits, 1e-6);
  LinearTask task{Matrix(n - 1, n), Vector(n - 1), Vector::Ones(n - 1)};
  for (int i = 0; i < n - 1; ++i) {
    const auto value = [i](int k) { return (i + 1) * k % 37 - 18.; };
    for (int j = 0; j < n; j += 2) {
      task.jacobian(i, j) = value(j + 1);
      task.jacobian(i, j + 1) = value(j + 1) + .01 * value(j + 2);
    }
    task.target_velocity[i] = 2. * value(10);
  }
  const auto result = wbc.step(state, {task}, .1);
  check_optimum(wbc.formulate(state, {task}, .1), result, 1e-10);

  // Separate the partners in joint order and negate every other column.
  // Neither operation should change the physical solution.
  auto permuted = task;
  Vector expected(n);
  for (int i = 0; i < n / 2; ++i) {
    permuted.jacobian.col(i) = task.jacobian.col(2 * i);
    permuted.jacobian.col(n - 1 - i) = -task.jacobian.col(2 * i + 1);
    expected[i] = result.solver.x[2 * i];
    expected[n - 1 - i] = -result.solver.x[2 * i + 1];
  }
  const auto reversed = wbc.step(state, {permuted}, .1);
  check_optimum(wbc.formulate(state, {permuted}, .1), reversed, 1e-10);
  check((reversed.solver.x - expected).cwiseAbs().maxCoeff() < 1e-8,
        "velocity changed under signed permutation");
}

void check_restart() {
  // Prescribe the optimum on a low-rank task whose dependent directions
  // involve more than two joints. The small posture term makes it unique.
  constexpr int n = 18;
  constexpr double dt = .125, reg = 1e-6, weight = 1e-4;
  JointLimits limits{Vector::Constant(n, -2.), Vector::Constant(n, 2.), Vector::Ones(n),
                     Vector::Constant(n, 8.)};
  RobotState state{Vector::Zero(n), Vector::Zero(n), 0.};
  // At the last joint the position and slew constraints meet at zero.
  limits.acceleration[n - 1] = 1.;
  state.q[n - 1] = 2.;
  state.v[n - 1] = dt;
  Matrix j(n / 2, n);
  Vector expected(n), gradient(n);
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < j.rows(); ++r) j(r, i) = ((i + 1) * (r + 1) % 47 - 23.) / 47.;
    expected[i] = ((i + 1) * 7 % 11 - 5.) / 8.;
    if (i % 3 == 0) expected[i] = 1.;
    if (i % 4 == 1) expected[i] = -1.;
    gradient[i] = std::abs(expected[i]) == 1. ? -.001 * expected[i] : 0.;
  }
  expected[n - 1] = 0.;
  gradient[n - 1] = -1.;
  const Vector target =
      expected + (j.transpose() * (j * expected) + reg * expected - gradient) / weight;
  const std::vector<LinearTask> tasks{{j, Vector::Zero(j.rows()), Vector::Ones(j.rows())},
                                      {Matrix::Identity(n, n), target, Vector::Constant(n, weight)}};
  KinematicWBC wbc(limits, reg);
  const auto p = wbc.formulate(state, tasks, dt);
  check(p.lower[n - 1] == 0. && p.upper[n - 1] == 0., "expected a fixed coordinate");
  const auto result = wbc.step(state, tasks, dt);
  check_optimum(p, result);
  check(result.solver.iterations > 12 && result.solver.iterations <= 16,
        "expected a restart within the working-set budget");
  check((result.solver.x - expected).cwiseAbs().maxCoeff() < 1e-9,
        "restart missed the prescribed solution");
}

void check_nearly_active_joints(double weight, bool mixed = false) {
  // Proportional triples with free velocities very close to the box.
  // The smaller task has rank two. The larger one also has free joints
  // well inside the box, coupled to the near-boundary joints.
  const int n = mixed ? 60 : 15;
  const int period = mixed ? 29 : 53;
  const double slack = mixed ? 1e-9 : 1e-10;
  const JointLimits limits{Vector::Constant(n, -2.), Vector::Constant(n, 2.), Vector::Ones(n), {}};
  const RobotState state{Vector::Zero(n), Vector::Zero(n), 0.};
  Matrix j(n / 2, n);
  Vector expected(n), gradient(n);
  for (int i = 0; i < n; ++i) {
    for (int r = 0; r < j.rows(); ++r) {
      const double value = (r + 1) * (i / 3 + 1) % period - period / 2;
      j(r, i) = value / period * (1. + .25 * (i % 3));
    }
    expected[i] = (i % 2 ? 1. : -1.) * (1. - slack);
    if (mixed && i % 4 == 3) expected[i] = .25;
    if (i % 5 == 0) expected[i] = 1.;
    if (i % 7 == 4) expected[i] = -1.;
    gradient[i] = std::abs(expected[i]) == 1. ? -.001 * expected[i] : 0.;
  }
  const Vector target =
      expected + (j.transpose() * (j * expected) + weight * expected - gradient) / weight;
  const std::vector<LinearTask> tasks{{j, Vector::Zero(j.rows()), Vector::Ones(j.rows())},
                                      {Matrix::Identity(n, n), target, Vector::Constant(n, weight)}};
  KinematicWBC wbc(limits, weight);
  const auto result = wbc.step(state, tasks, .1);
  check_optimum(wbc.formulate(state, tasks, .1), result, 1e-10);
  check(result.solver.iterations <= 16 &&
            (result.solver.x - expected).cwiseAbs().maxCoeff() < (mixed ? 1e-6 : 1e-8),
        "near-bound solution lost accuracy");
}

void check_bounded_search() {
  // With the first velocity pinned at 1, the second stationarity equation
  // contains two terms near 2^28 and a linear term of -0.1. Rounding alone
  // exceeds the absolute KKT tolerance. Hand off the entire original box.
  constexpr double scale = 0x1p28;
  const JointLimits limits{Vector::Constant(2, -2.), Vector::Constant(2, 2.), Vector::Ones(2), {}};
  const RobotState state{Vector::Zero(2), Vector::Zero(2), 0.};
  KinematicWBC wbc(limits, 1.);
  const LinearTask task{(Matrix(3, 2) << 1., 1., 1., 0., 0., 1.).finished(),
                        (Vector(3) << 0., 4., .1 / scale).finished(), Vector::Constant(3, scale)};
  const auto p = wbc.formulate(state, {task}, .1);
  const auto expected = OSQPSolver().solve(p);
  const auto actual = wbc.step(state, {task}, .1);
  check(expected.success() && actual.command && actual.solver.detail == expected.detail &&
            (actual.solver.x - expected.x).cwiseAbs().maxCoeff() < 1e-6,
        "bounded search did not fall back to the original QP");
  check_optimum(wbc.formulate(state, {}, .1), wbc.step(state, {}, .1));
}
}  // namespace

int main() {
  try {
    check_all_faces();
    check_diagonal();
    check_identity_detection();
    check_dense_handoff();
    check_repeated_corner();
    check_correlated_columns();
    check_restart();
    check_nearly_active_joints(1e-6);
    // Stopping on mean complementarity alone misses this face.
    check_nearly_active_joints(1e-5);
    // At very low curvature the last interior point can lose accuracy
    // before the final projected sweeps, particularly with fused operations.
    check_nearly_active_joints(1e-8, true);
    check_bounded_search();
    const JointLimits limits{Vector::Constant(2, -2.), Vector::Constant(2, 2.), Vector::Ones(2), {}};
    const RobotState origin{Vector::Zero(2), Vector::Zero(2), 0.};
    KinematicWBC controller(limits, 1.);
    LinearTask task{(Matrix(2, 2) << 1., -1., 0., 1.).finished(),
                    (Vector(2) << 4.75, 5.5).finished(), Vector::Ones(2)};
    for (double scale : {1., -.1, -1., .1}) {
      // The unconstrained solution is scale * (3, 1.25). For unit scale
      // both joints violate the box, but only the first should stay fixed.
      auto scaled = task;
      scaled.target_velocity *= scale;
      const auto p = controller.formulate(origin, {scaled}, .1);
      const auto result = controller.step(origin, {scaled}, .1);
      check_optimum(p, result);
      if (std::abs(scale) == 1.) {
        check(result.solver.x[0] == scale && std::abs(result.solver.x[1] - scale * 7. / 12.) < 1e-13,
              "coupled bound was not released");
      } else {
        check(result.solver.iterations == 0, "interior optimum used working-set updates");
      }
    }
    // The first joint has an equality from position and slew constraints.
    // Its gradient is unrestricted. The second joint must be reoptimized.
    auto braking = limits;
    braking.acceleration = (Vector(2) << 1., 8.).finished();
    KinematicWBC bounded(braking, 1.);
    const RobotState at_stop{(Vector(2) << 2., 0.).finished(), (Vector(2) << .125, 0.).finished(), 1.};
    const auto p = bounded.formulate(at_stop, {task}, .125);
    check(p.lower[0] == 0. && p.upper[0] == 0., "missing fixed velocity");
    check_optimum(p, bounded.step(at_stop, {task}, .125));

    // An explicitly supplied OSQP instance must not be bypassed.
    KinematicWBC injected(limits, 1., 0., std::make_shared<OSQPSolver>());
    const auto ordinary = injected.step(origin, {task}, .1);
    check(ordinary.command && ordinary.solver.iterations > 0 &&
              ordinary.solver.detail != "WBC box optimum", "injected OSQP was bypassed");

    // The regularizer rounds away here. The resulting PSD problem must
    // still go through the original validation and generic solver.
    KinematicWBC singular(limits, 1e-30);
    const LinearTask rank_one{Matrix::Ones(1, 2), Vector::Ones(1), Vector::Ones(1)};
    const auto fallback = singular.step(origin, {rank_one}, .1);
    check(fallback.command && fallback.solver.iterations > 0 &&
              fallback.solver.detail != "WBC box optimum" &&
              std::abs(fallback.solver.x.sum() - 1.) < 1e-6, "singular fallback failed");
    singular.reset();
    check_optimum(singular.formulate(origin, {task}, .1), singular.step(origin, {task}, .1));

    // Finite task inputs can still overflow during assembly.
    auto huge = task;
    huge.jacobian *= 1e200;
    bool rejected = false;
    try {
      controller.step(origin, {huge}, .1);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "invalid Hessian escaped validation");
    check_optimum(controller.formulate(origin, {task}, .1), controller.step(origin, {task}, .1));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
