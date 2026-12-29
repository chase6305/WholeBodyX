#include "wholebodyx/minimax_mpc.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace wholebodyx;

namespace {
void check(bool ok, const char* detail) {
  if (!ok) throw std::runtime_error(detail);
}

template <typename Function>
void rejected(Function function) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid minimax input was accepted");
}

JointLimits limits() {
  return {-Vector::Ones(1), Vector::Ones(1), Vector::Ones(1), Vector::Constant(1, 4.)};
}

void deadline() {
  Matrix lower = Matrix::Constant(6, 1, -1.);
  lower(2, 0) = .19;
  RobotState state{Vector::Zero(1), Vector::Zero(1), 3.};
  JointCorridor corridor(limits(), lower, Matrix::Ones(6, 1), .1, 3., Vector::Constant(1, .001));
  lower.setZero();
  const auto bounds = corridor.velocity_bounds(state);
  check(std::abs(bounds.first[0]-.265) < 1e-11 && std::abs(bounds.second[0]-.4) < 1e-11,
        "incorrect future reach interval");
  for (int t = 0; t < 6; ++t) {
    state.v = corridor.velocity_bounds(state).first;
    state.q[0] += .1*state.v[0]-.001;
    state.stamp += .1;
    if (t == 2) check(std::abs(state.q[0]-.19) < 1e-10, "missed third interval");
  }
  check(state.v[0] == 0., "did not stop");
  rejected([&] { corridor.velocity_bounds(state); });
  state.stamp = 3.05;
  rejected([&] { corridor.velocity_bounds(state); });
}

void tracking() {
  MinimaxJointMPC mpc(limits(), 6, .1, Vector::Constant(1, .001));
  const RobotState start{Vector::Zero(1), Vector::Zero(1), 4.};
  Matrix targets(7, 1);
  targets << 11., 0., 0., .19, .19, .19, .19;
  const auto result = mpc.solve_trajectory(start, targets);
  check(result.solver.success() && result.plan.has_value(), "no minimax plan");
  result.plan->validate();
  const double radius = mpc.error_bounds()[0];
  check(std::abs(radius-.0538) < 2e-9, "incorrect tracking radius");
  for (int path = 0; path < 64; ++path) {
    RobotState state = start;
    for (int t = 0; t < 6; ++t) {
      const auto v = mpc.command(state);
      const auto box = limits().velocity_bounds(state, .1);
      check(v.velocity[0] >= box.first[0]-1e-10 && v.velocity[0] <= box.second[0]+1e-10,
            "feedback violates limits");
      state.v = v.velocity;
      state.q[0] += .1*state.v[0] + ((path >> t) & 1 ? .001 : -.001);
      state.stamp += .1;
      check(std::abs(state.q[0]-targets(t+1,0)) <= radius+1e-10, "outside tracking window");
    }
    check(state.v[0] == 0., "nonzero terminal velocity");
  }
  const auto corridor = mpc.corridor();
  mpc.reset();
  check(!mpc.corridor() && mpc.error_bounds().size() == 0, "reset left stale feedback");
  check(corridor->velocity_bounds(start).first[0] > .06, "snapshot expired on reset");
  rejected([&] { mpc.command(start); });
  rejected([&] { mpc.solve_trajectory(start, Matrix::Ones(3, 1)); });
  RobotState trapped = start;
  trapped.q[0] = 1.;
  trapped.v[0] = 1.;
  check(mpc.solve(trapped, Vector::Zero(1)).solver.status == "infeasible",
        "ignored a mandatory stop at a limit");
}

void unconstrained_slew() {
  auto lim = limits();
  lim.acceleration.resize(0);
  MinimaxJointMPC mpc(lim, 2, .1, Vector::Constant(1, .02));
  RobotState state{Vector::Zero(1), Vector::Zero(1)};
  auto out = mpc.solve(state, Vector::Constant(1, .1));
  check(out.solver.success() && std::abs(mpc.error_bounds()[0]-.04) < 2e-9,
        "terminal offset must cover two disturbances");
  check(out.solver.x[1] == 0., "terminal decision is not zero");
  rejected([&] { MinimaxJointMPC bad(lim, 2, .1, Vector::Zero(1), Matrix::Zero(2, 1)); });
}

void hard_limits() {
  const RobotState start{Vector::Zero(1), Vector::Zero(1)};
  Matrix targets(6, 1);
  targets << 0., 0., .19, .19, .19, .19;
  Matrix limit = Matrix::Constant(6, 1, INFINITY);
  limit(2, 0) = .01;
  MinimaxJointMPC mpc(limits(), 6, .1, Vector::Constant(1, .001), Matrix(), limit);
  auto out = mpc.solve_trajectory(start, targets);
  check(out.solver.success() && std::abs(mpc.error_bounds()[0]-.08325) < 2e-9,
        "incorrect constrained minimax optimum");
  check(std::abs(mpc.corridor()->lower()(2,0)-.18) < 1e-10, "missed hard lower bound");
  limit(2, 0) = 0.;
  MinimaxJointMPC impossible(limits(), 6, .1, Vector::Constant(1, .001), Matrix(), limit);
  check(impossible.solve_trajectory(start, targets).solver.status == "infeasible",
        "ignored infeasible deadline");
  limit(2, 0) = -1.;
  rejected([&] { MinimaxJointMPC bad(limits(), 6, .1, Vector(), Matrix(), limit); });
}
}  // namespace

int main() {
  try {
    deadline();
    tracking();
    unconstrained_slew();
    hard_limits();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
