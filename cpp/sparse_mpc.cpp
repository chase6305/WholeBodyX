#include "wholebodyx/sparse_mpc.hpp"
#include "fixed_qp.hpp"
#include "time_utils.hpp"
#include "plan_validation.hpp"
#include "osqp_execution.hpp"

#include <osqp/osqp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wholebodyx {
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

struct CscStorage {
  std::vector<c_int> column_offsets, row_indices;
  std::vector<c_float> values;
  csc matrix{};

  // The C view points into these buffers; a memberwise copy would leave it stale.
  CscStorage(const CscStorage&) = delete;
  CscStorage& operator=(const CscStorage&) = delete;

  explicit CscStorage(const Eigen::SparseMatrix<double>& input)
      : column_offsets(input.outerIndexPtr(), input.outerIndexPtr() + input.cols() + 1),
        row_indices(input.innerIndexPtr(), input.innerIndexPtr() + input.nonZeros()),
        values(input.valuePtr(), input.valuePtr() + input.nonZeros()) {
    matrix.nzmax = values.size();
    matrix.m = input.rows();
    matrix.n = input.cols();
    matrix.p = column_offsets.data();
    matrix.i = row_indices.data();
    matrix.x = values.data();
    matrix.nz = -1;
  }
};
}  // namespace

struct SparseJointMPC::Impl {
  struct PrefixTrial {
    int horizon = 0;
    double terminal_weight = 0.;
    Vector travel;
    std::unique_ptr<SparseJointMPC> planner;
  };

  struct PrefixGroup {
    std::vector<Eigen::Index> axes;
    std::unique_ptr<SparseJointMPC> planner;
  };

  JointLimits limits;
  int horizon;
  double dt, tracking_weight, control_weight, terminal_weight, position_scale;
  Eigen::Index joint_count, trajectory_size;
  Eigen::SparseMatrix<double> hessian, constraint;
  Eigen::SparseMatrix<double> scaled_hessian, scaled_constraint;
  Eigen::SparseMatrix<double> slew_hessian, slew_constraint;
  Vector lower, upper, position_weights, position_origin;
  Vector unconstrained_feedback, continuation_weights, deferred_setup_goal, prefix_dual_goal;
  std::array<PrefixTrial, 3> prefixes;
  std::vector<Eigen::Index> constrained_axes;
  std::unique_ptr<SparseJointMPC> constrained_planner;
  std::map<int, PrefixGroup> grouped_prefixes;
  std::optional<JointPlan> last_plan;
  OSQPWorkspace* workspace = nullptr;
  bool workspace_has_slew_variables = false;
  int speculative_iterations_limit = 0;
  bool allow_joint_reduction = true;
  bool solver_matrices_ready = false;
  static constexpr double slew_scale = .1;
  static constexpr int minimum_suffix_horizon = 96;
  static constexpr int prefix_iterations_limit = 6000;
  static constexpr int grouped_prefix_iterations_limit = 12000;
  static constexpr int wide_group_iterations_limit = 4000;
  static constexpr int wide_group_min_joints = 32;
  static constexpr int wide_group_min_single_prefix = 64;
  static constexpr int grouped_prefix_margin = 3;
  static constexpr std::array<int, 9> grouped_horizons{32, 40, 48, 56, 64, 72, 80, 88, 95};

  Impl(JointLimits bounds, int count, double step, double tracking, double control, double terminal)
      : limits(std::move(bounds)),
        horizon(count),
        dt(step),
        tracking_weight(tracking),
        control_weight(control),
        terminal_weight(terminal),
        joint_count(limits.lower.size()) {
    limits.validate();
    require(horizon > 0, "invalid horizon");
    for (double value : {dt, tracking_weight, control_weight, terminal_weight})
      require(std::isfinite(value) && value > 0,
              "MPC time step and weights must be positive and finite");
    detail::time_window(0, dt, horizon);
    position_scale = std::clamp(dt, .01, 1.);
    // Eigen's default sparse storage indices are int. Check before any product
    // or allocation, including the maximum number of constraint nonzeros.
    require(joint_count <= std::numeric_limits<int>::max() / (8LL * horizon),
            "sparse MPC dimensions exceed index capacity");
    trajectory_size = joint_count * horizon;
    position_origin = Vector::Zero(joint_count);
    bool center_positions = false;
    for (Eigen::Index joint = 0; joint < joint_count; ++joint) {
      const double half_lower = .5 * limits.lower[joint], half_upper = .5 * limits.upper[joint];
      const double midpoint = half_lower + half_upper;
      // A distant, narrow range can spend OSQP's relative tolerance on the
      // coordinate offset. Move the origin before the internal solve.
      if (.125 * std::abs(midpoint) > half_upper - half_lower) {
        position_origin[joint] = midpoint;
        center_positions = center_positions || std::abs(midpoint) > 100.;
      }
    }
    if (!center_positions) position_origin.resize(0);
    const bool slew = limits.acceleration.size() != 0;
    const auto rows = (slew ? 4 : 3) * trajectory_size;
    lower = Vector::Zero(rows);
    upper = Vector::Zero(rows);
    position_weights = Vector::Constant(trajectory_size, tracking_weight);
    position_weights.tail(joint_count).setConstant(terminal_weight);
    for (Eigen::Index i = 0; i < trajectory_size; ++i) {
      const auto joint = i % joint_count;
      lower[trajectory_size + i] = limits.lower[joint];
      upper[trajectory_size + i] = limits.upper[joint];
      lower[2 * trajectory_size + i] = -limits.velocity[joint];
      upper[2 * trajectory_size + i] = limits.velocity[joint];
      if (slew) {
        upper[3 * trajectory_size + i] = dt * limits.acceleration[joint];
        lower[3 * trajectory_size + i] = -upper[3 * trajectory_size + i];
      }
    }
    require(lower.allFinite() && upper.allFinite(), "nonfinite MPC bounds");
    hessian.resize(2 * trajectory_size, 2 * trajectory_size);
    hessian.reserve(2 * trajectory_size);
    constraint.resize(rows, 2 * trajectory_size);
    constraint.reserve((slew ? 7 : 5) * trajectory_size - (slew ? 2 : 1) * joint_count);
    // Every column is already known in increasing row order. Append directly
    // to compressed storage and reserve the exact number of entries.
    for (Eigen::Index i = 0; i < trajectory_size; ++i) {
      hessian.startVec(i);
      hessian.insertBack(i, i) = position_weights[i];
      constraint.startVec(i);
      constraint.insertBack(i, i) = 1.;
      if (i + joint_count < trajectory_size)
        constraint.insertBack(i + joint_count, i) = -1.;
      constraint.insertBack(trajectory_size + i, i) = 1.;
    }
    for (Eigen::Index i = 0; i < trajectory_size; ++i) {
      const auto column = trajectory_size + i;
      hessian.startVec(column);
      hessian.insertBack(column, column) = control_weight;
      constraint.startVec(column);
      constraint.insertBack(i, column) = -dt;
      constraint.insertBack(2 * trajectory_size + i, column) = 1.;
      if (slew) {
        constraint.insertBack(3 * trajectory_size + i, column) = 1.;
        if (i + joint_count < trajectory_size)
          constraint.insertBack(3 * trajectory_size + i + joint_count, column) = -1.;
      }
    }
    hessian.finalize();
    constraint.finalize();
    prepare_unconstrained_feedback();
  }

  void prepare_solver_matrices() {
    if (solver_matrices_ready) return;
    // Internal x = D*z conditioning; public diagnostics and results retain x.
    scaled_hessian = hessian;
    scaled_constraint = constraint;
    for (Eigen::Index j = 0; j < trajectory_size; ++j) {
      scaled_hessian.coeffRef(j, j) *= position_scale * position_scale;
      for (Eigen::SparseMatrix<double>::InnerIterator it(scaled_constraint, j); it; ++it)
        it.valueRef() *= position_scale;
    }
    if (trajectory_size <= std::numeric_limits<int>::max() / 10 &&
        detail::prefer_slew_variables(limits, dt, horizon)) {
      // Keep the public position/velocity problem. Internally add one
      // decision per velocity difference and separate its box from dynamics.
      slew_hessian = scaled_hessian;
      slew_hessian.conservativeResize(3 * trajectory_size, 3 * trajectory_size);
      slew_constraint.resize(5 * trajectory_size, 3 * trajectory_size);
      slew_constraint.reserve(scaled_constraint.nonZeros() + 2 * trajectory_size);
      for (Eigen::Index column = 0; column < scaled_constraint.cols(); ++column) {
        slew_constraint.startVec(column);
        for (Eigen::SparseMatrix<double>::InnerIterator it(scaled_constraint, column); it; ++it)
          slew_constraint.insertBack(it.row(), column) = it.value();
      }
      for (Eigen::Index i = 0; i < trajectory_size; ++i) {
        const auto column = 2 * trajectory_size + i;
        slew_constraint.startVec(column);
        slew_constraint.insertBack(3 * trajectory_size + i, column) = -slew_scale;
        slew_constraint.insertBack(4 * trajectory_size + i, column) = slew_scale;
      }
      slew_constraint.finalize();
    }
    solver_matrices_ready = true;
  }

  void prepare_unconstrained_feedback() {
    if (position_origin.size()) return;
    const bool use_prefix = horizon >= minimum_suffix_horizon;
    if (use_prefix) {
      prefixes[0].horizon = 32;
      prefixes[1].horizon = std::clamp(horizon / 5, 40, 64);
      // Keep subsidiary solves below the threshold that creates their own prefix.
      prefixes[2].horizon = std::min(horizon / 2, minimum_suffix_horizon - 1);
    }
    Vector feedback(horizon);
    if (use_prefix && joint_count >= 4 && dt <= .02) {
      const int largest_prefix = prefixes.back().horizon;
      const bool small_group = largest_prefix < grouped_horizons.back() - grouped_prefix_margin;
      const bool wide_group = joint_count >= wide_group_min_joints && largest_prefix > wide_group_min_single_prefix;
      if (small_group || wide_group) continuation_weights.resize(horizon);
    }
    const long double step = dt, effort = control_weight;
    long double value = terminal_weight;
    // Eliminating one unconstrained interval leaves a scalar quadratic
    // value in the position error at its origin.
    for (Eigen::Index i = feedback.size(); i-- > 0;) {
      const long double denominator = effort + step * step * value;
      const long double gain = step * value / denominator;
      if (!std::isfinite(denominator) || !(gain > 0.) ||
          gain > std::numeric_limits<double>::max()) return;
      feedback[i] = static_cast<double>(gain);
      if (!(feedback[i] > 0. && dt * feedback[i] <= 1.)) return;
      value = tracking_weight + value * (effort / denominator);
      if (!std::isfinite(value) || value > std::numeric_limits<double>::max()) return;
      if (continuation_weights.size()) continuation_weights[i] = static_cast<double>(value);
      if (use_prefix)
        for (auto& trial : prefixes)
          if (i == trial.horizon) trial.terminal_weight = static_cast<double>(value);
    }
    if (use_prefix)
      for (auto& trial : prefixes) trial.travel = travel_estimate(trial.horizon);
    unconstrained_feedback = std::move(feedback);
  }

  ~Impl() {
    if (workspace) osqp_cleanup(workspace);
  }

  void reset() {
    if (workspace) osqp_cleanup(workspace);
    workspace = nullptr;
    last_plan.reset();
    deferred_setup_goal.resize(0);
    prefix_dual_goal.resize(0);
    if (constrained_planner) constrained_planner->reset();
    for (auto& group : grouped_prefixes) group.second.planner->reset();
    for (auto& prefix : prefixes)
      if (prefix.planner) prefix.planner->reset();
  }

  void write_position_gradient(const Vector& goal, Vector& gradient) const {
    for (int step = 0; step < horizon; ++step) {
      const auto row = step * joint_count;
      gradient.segment(row, joint_count) = -position_weights.segment(row, joint_count).cwiseProduct(goal);
    }
  }

  void vectors(const RobotState& state, const Vector& goal, Vector& gradient, Vector& lower_bounds,
               Vector& upper_bounds) const {
    state.validate();
    detail::time_window(state.stamp, dt, horizon);
    require(state.q.size() == joint_count && goal.size() == joint_count && goal.allFinite(),
            "invalid MPC dimensions or goal");
    lower_bounds = lower;
    upper_bounds = upper;
    lower_bounds.head(joint_count) = upper_bounds.head(joint_count) = state.q;
    gradient = Vector::Zero(2 * trajectory_size);
    write_position_gradient(goal, gradient);
    if (limits.acceleration.size()) {
      lower_bounds.segment(3 * trajectory_size, joint_count) += state.v;
      upper_bounds.segment(3 * trajectory_size, joint_count) += state.v;
    }
    require(gradient.allFinite() && lower_bounds.allFinite() && upper_bounds.allFinite(),
            "nonfinite MPC vectors");
  }

  void center_vectors(const Vector& goal, Vector& gradient, Vector& lower_bounds,
                      Vector& upper_bounds) const {
    const Vector centered_goal = goal - position_origin;
    lower_bounds.head(joint_count) -= position_origin;
    upper_bounds.head(joint_count) -= position_origin;
    for (int k = 0; k < horizon; ++k) {
      const auto row = k * joint_count;
      gradient.segment(row, joint_count) =
          -position_weights.segment(row, joint_count).cwiseProduct(centered_goal);
      lower_bounds.segment(trajectory_size + row, joint_count) -= position_origin;
      upper_bounds.segment(trajectory_size + row, joint_count) -= position_origin;
    }
    require(gradient.allFinite() && lower_bounds.allFinite() && upper_bounds.allFinite(),
            "nonfinite centered MPC vectors");
  }

  void validate_solution(QPResult& result, const Vector& lower_bound,
                         const Vector& upper_bound) const {
    result.status = "error";
    result.violation = INFINITY;
    if (!result.x.allFinite()) {
      result.x.resize(0);
      result.detail = "nonfinite solution";
      return;
    }
    const Vector values = constraint * result.x;
    if (!values.allFinite()) {
      result.x.resize(0);
      result.detail = "nonfinite constraint evaluation";
      return;
    }
    result.violation = 0.;
    for (Eigen::Index i = 0; i < values.size(); ++i)
      result.violation = std::max({result.violation, lower_bound[i] - values[i],
                                   values[i] - upper_bound[i]});
    if (result.violation > 1e-6) {
      result.x.resize(0);
      result.detail = "solution exceeds absolute constraint tolerance";
      return;
    }
    result.status = "solved";
  }

  PlanResult make_plan(const RobotState& state, QPResult result) {
    if (!result.success()) return {std::move(result), std::nullopt};
    JointPlan plan{Matrix(horizon + 1, joint_count), Matrix(horizon, joint_count), state.stamp, dt};
    plan.positions.row(0) = state.q.transpose();
    for (int k = 0; k < horizon; ++k) {
      const auto velocity = result.x.segment(trajectory_size + k * joint_count, joint_count);
      plan.velocities.row(k) = velocity.transpose();
      plan.positions.row(k + 1) = plan.positions.row(k) + dt * velocity.transpose();
    }
    const double violation = detail::joint_plan_violation(plan, limits, state);
    if (violation > 1e-6)
      return {{"error", {}, result.iterations, violation,
               "reconstructed sparse MPC plan violates joint bounds"}, std::nullopt};
    last_plan = plan;
    return {std::move(result), std::move(plan)};
  }

  Vector travel_estimate(int steps, const Vector& braking_time = {}) const {
    const long double duration = static_cast<long double>(dt) * steps;
    Vector travel(joint_count);
    for (Eigen::Index j = 0; j < joint_count; ++j) {
      long double speed = limits.velocity[j], time = duration;
      if (braking_time.size()) time = std::max(0.L, time - braking_time[j]);
      if (limits.acceleration.size()) {
        const long double acceleration = limits.acceleration[j];
        speed = std::min(speed, .5L * time * acceleration);
        time -= speed / acceleration;
      }
      const long double range = speed * time;
      travel[j] = range <= std::numeric_limits<double>::max() ? static_cast<double>(range) : INFINITY;
    }
    return travel;
  }

  bool write_unconstrained_axis(const RobotState& state, double goal, Eigen::Index joint,
                                Vector& decision, int start = 0) const {
    const double lower_limit = limits.lower[joint], upper_limit = limits.upper[joint];
    const double speed_limit = limits.velocity[joint];
    const double slew_limit = limits.acceleration.size() ? dt * limits.acceleration[joint] : INFINITY;
    double position = state.q[joint], previous = state.v[joint];
    if (start) {
      const auto preceding = (start - 1) * joint_count + joint;
      position = decision[preceding];
      previous = decision[trajectory_size + preceding];
    }
    for (int step = start; step < horizon; ++step) {
      const double velocity = unconstrained_feedback[step] * (goal - position);
      position += dt * velocity;
      if (!(std::abs(velocity) <= speed_limit && lower_limit <= position && position <= upper_limit &&
            std::abs(velocity - previous) <= slew_limit))
        return false;
      const auto index = step * joint_count + joint;
      decision[index] = position;
      decision[trajectory_size + index] = velocity;
      previous = velocity;
    }
    return true;
  }

  JointLimits joint_subset(const std::vector<Eigen::Index>& axes) const {
    JointLimits subset{limits.lower(axes), limits.upper(axes), limits.velocity(axes), {}};
    if (limits.acceleration.size()) subset.acceleration = limits.acceleration(axes);
    return subset;
  }

  void restore_axes(Vector& destination, const std::vector<Eigen::Index>& axes,
                    const Vector& source, int steps) const {
    const auto count = static_cast<Eigen::Index>(axes.size());
    const auto source_size = count * steps;
    for (int step = 0; step < steps; ++step) {
      const auto row = step * joint_count;
      for (Eigen::Index index = 0; index < count; ++index) {
        const auto axis = axes[index];
        const auto origin = step * count + index;
        destination[row + axis] = source[origin];
        destination[trajectory_size + row + axis] = source[source_size + origin];
      }
    }
  }

  bool complete_prefix_groups(const RobotState& state, const Vector& goal,
                              const std::vector<Eigen::Index>& active, Vector& decision,
                              int& iterations, int single_prefix_steps = 0) {
    if (active.size() < 2 || !continuation_weights.size()) return false;
    if (!single_prefix_steps &&
        (active.size() > 8 || prefixes.back().horizon >= grouped_horizons.back() - grouped_prefix_margin))
      return false;
    Vector distance = (goal - state.q).cwiseAbs();
    Vector braking_time;
    if (single_prefix_steps && limits.acceleration.size()) {
      braking_time.resize(joint_count);
      for (Eigen::Index joint = 0; joint < joint_count; ++joint) {
        const double displacement = goal[joint] - state.q[joint];
        const double velocity = state.v[joint];
        const double opposing = displacement == 0. ? std::abs(velocity) :
            std::max(0., -std::copysign(1., displacement) * velocity);
        braking_time[joint] = opposing / limits.acceleration[joint];
        // Stop motion away from the target before the rest-to-rest estimate.
        distance[joint] += .5 * opposing * braking_time[joint];
      }
      if (!braking_time.allFinite() || !distance.allFinite()) return false;
    }
    // Keep the ordinary short solve when its largest prefix covers the small set.
    if (!single_prefix_steps && std::all_of(active.begin(), active.end(), [&](Eigen::Index axis) {
          return distance[axis] <= prefixes.back().travel[axis];
        })) return false;

    std::map<int, std::vector<Eigen::Index>> assignments;
    std::vector<Eigen::Index> waiting = active;
    for (int steps : grouped_horizons) {
      // Allow three steps beyond the rest-to-rest estimate before completing
      // the remaining motion with the same exact unconstrained feedback.
      const Vector travel = travel_estimate(steps - grouped_prefix_margin, braking_time);
      auto split = std::stable_partition(waiting.begin(), waiting.end(), [&](Eigen::Index axis) {
        return goal[axis] >= limits.lower[axis] && goal[axis] <= limits.upper[axis] &&
               distance[axis] <= travel[axis] && std::isfinite(goal[axis] * continuation_weights[steps]);
      });
      if (split != waiting.begin()) assignments[steps].assign(waiting.begin(), split);
      waiting.erase(waiting.begin(), split);
      if (waiting.empty()) break;
    }
    if (!waiting.empty() || assignments.size() < 2) return false;
    int iterations_limit = grouped_prefix_iterations_limit;
    if (single_prefix_steps) {
      const int longest_steps = grouped_horizons.back();
      const int preceding_steps = grouped_horizons[grouped_horizons.size() - 2];
      const auto longest = assignments.find(longest_steps);
      // Leave strongly opposing motion to the regular prefix when a group
      // has reached the longest available horizon.
      if (braking_time.size() && longest != assignments.end() &&
          std::any_of(longest->second.begin(), longest->second.end(), [&](Eigen::Index axis) {
            return braking_time[axis] > (longest_steps - preceding_steps) * dt;
          })) return false;
      // The smaller combined model pays for multiple workspaces.
      std::size_t joint_steps = 0;
      for (const auto& [steps, axes] : assignments) joint_steps += steps * axes.size();
      if (4 * joint_steps > 3 * single_prefix_steps * active.size()) return false;
      iterations_limit = wide_group_iterations_limit;
    }

    const bool same_groups = assignments.size() == grouped_prefixes.size() &&
        std::all_of(assignments.begin(), assignments.end(), [&](const auto& assignment) {
          const auto existing = grouped_prefixes.find(assignment.first);
          return existing != grouped_prefixes.end() && existing->second.axes == assignment.second;
        });
    if (!same_groups) {
      std::map<int, PrefixGroup> next;
      for (const auto& [steps, axes] : assignments) {
        auto planner = std::make_unique<SparseJointMPC>(
            joint_subset(axes), steps, dt, tracking_weight, control_weight, continuation_weights[steps]);
        planner->impl_->speculative_iterations_limit = iterations_limit;
        next.emplace(steps, PrefixGroup{axes, std::move(planner)});
      }
      grouped_prefixes = std::move(next);
    }

    for (auto& [steps, group] : grouped_prefixes) {
      const auto& axes = group.axes;
      const RobotState measured{state.q(axes), state.v(axes), state.stamp};
      auto first = group.planner->solve(measured, goal(axes));
      iterations += first.solver.iterations;
      if (!first.plan) {
        group.planner->reset();
        return false;
      }
      restore_axes(decision, axes, first.solver.x, steps);
      for (auto axis : axes)
        if (!write_unconstrained_axis(state, goal[axis], axis, decision, steps))
          return false;
    }
    return true;
  }

  std::optional<PlanResult> solve_constrained_axes(
      const RobotState& state, const Vector& goal, const Vector& lower_bound,
      const Vector& upper_bound, int& iterations) {
    if (!allow_joint_reduction || horizon < minimum_suffix_horizon || joint_count < 4 ||
        !unconstrained_feedback.size())
      return std::nullopt;
    const auto maximum_active = joint_count / 2;
    const Vector first = unconstrained_feedback[0] * (goal - state.q);
    Eigen::Index first_active = 0;
    for (Eigen::Index joint = 0; joint < joint_count; ++joint) {
      const bool feasible = std::abs(first[joint]) <= limits.velocity[joint] &&
                            (!limits.acceleration.size() ||
                             std::abs(first[joint] - state.v[joint]) <= dt * limits.acceleration[joint]);
      if (!feasible && ++first_active > maximum_active) return std::nullopt;
    }

    // The axes are independent. An unconstrained optimum that satisfies
    // every limit can be removed from the constrained problem.
    QPResult result{"solved", Vector(2 * trajectory_size), 0, INFINITY, {}};
    std::vector<Eigen::Index> active;
    for (Eigen::Index joint = 0; joint < joint_count; ++joint) {
      if (write_unconstrained_axis(state, goal[joint], joint, result.x)) continue;
      active.push_back(joint);
      if (static_cast<Eigen::Index>(active.size()) > maximum_active) return std::nullopt;
    }
    if (active.empty()) return std::nullopt;
    if (complete_prefix_groups(state, goal, active, result.x, iterations)) {
      result.detail = "unconstrained axes, grouped unconstrained suffix";
    } else {
      if (active != constrained_axes) {
        constrained_planner = std::make_unique<SparseJointMPC>(
            joint_subset(active), horizon, dt, tracking_weight, control_weight, terminal_weight);
        constrained_planner->impl_->allow_joint_reduction = false;
        constrained_axes = std::move(active);
      }
      const RobotState measured{state.q(constrained_axes), state.v(constrained_axes), state.stamp};
      auto reduced = constrained_planner->solve(measured, goal(constrained_axes));
      iterations += reduced.solver.iterations;
      if (!reduced.plan) {
        constrained_planner->reset();
        return std::nullopt;
      }
      restore_axes(result.x, constrained_axes, reduced.solver.x, horizon);
      result.detail = "unconstrained axes, " + reduced.solver.detail;
    }
    result.iterations = iterations;
    validate_solution(result, lower_bound, upper_bound);
    auto completed = make_plan(state, std::move(result));
    if (!completed.plan) return std::nullopt;
    return completed;
  }

  std::optional<PlanResult> solve_prefix(const RobotState& state, const Vector& goal,
                                        const Vector& lower_bound, const Vector& upper_bound,
                                        int& iterations) {
    if (horizon < minimum_suffix_horizon || !unconstrained_feedback.size()) return std::nullopt;
    if ((goal.array() < limits.lower.array()).any() ||
        (goal.array() > limits.upper.array()).any())
      return std::nullopt;
    const Vector distance = (goal - state.q).cwiseAbs();
    // Choose one speculative workspace using the distance that a
    // rest-to-rest motion can cover at the speed and acceleration limits.
    auto prefix = std::find_if(prefixes.begin(), prefixes.end(), [&](const PrefixTrial& trial) {
      return (distance.array() <= trial.travel.array()).all() &&
             (trial.terminal_weight * goal).allFinite();
    });
    if (prefix == prefixes.end())
      return std::nullopt;
    const int steps = prefix->horizon;
    if (joint_count >= wide_group_min_joints && steps > wide_group_min_single_prefix && continuation_weights.size()) {
      std::vector<Eigen::Index> axes(joint_count);
      std::iota(axes.begin(), axes.end(), Eigen::Index{0});
      QPResult grouped{"solved", Vector(2 * trajectory_size), 0, INFINITY, "grouped unconstrained suffix"};
      if (complete_prefix_groups(state, goal, axes, grouped.x, iterations, steps)) {
        grouped.iterations = iterations;
        validate_solution(grouped, lower_bound, upper_bound);
        auto candidate = make_plan(state, std::move(grouped));
        if (candidate.plan) return candidate;
      }
    }
    if (!prefix->planner) {
      prefix->planner = std::make_unique<SparseJointMPC>(limits, steps, dt, tracking_weight,
                                                        control_weight, prefix->terminal_weight);
      prefix->planner->impl_->speculative_iterations_limit = prefix_iterations_limit;
    }
    auto first = prefix->planner->solve(state, goal);
    iterations += first.solver.iterations;
    if (!first.solver.success()) {
      prefix->planner->reset();
      return std::nullopt;
    }
    const Eigen::Index prefix_size = steps * joint_count;
    QPResult result{"solved", Vector(2 * trajectory_size), iterations, INFINITY,
                    "unconstrained suffix"};
    result.x.head(prefix_size) = first.solver.x.head(prefix_size);
    result.x.segment(trajectory_size, prefix_size) = first.solver.x.tail(prefix_size);
    return complete_unconstrained(state, goal, lower_bound, upper_bound, std::move(result), steps);
  }

  std::optional<PlanResult> solve_unconstrained(const RobotState& state, const Vector& goal,
                                               const Vector& lower_bound,
                                               const Vector& upper_bound) {
    if (!unconstrained_feedback.size()) return std::nullopt;
    const Vector first = unconstrained_feedback[0] * (goal - state.q);
    if (!(first.cwiseAbs().array() <= limits.velocity.array()).all() ||
        (limits.acceleration.size() &&
         !((first - state.v).cwiseAbs().array() <= dt * limits.acceleration.array()).all()))
      return std::nullopt;
    QPResult result{"solved", Vector(2 * trajectory_size), 0, INFINITY, "unconstrained optimum"};
    return complete_unconstrained(state, goal, lower_bound, upper_bound, std::move(result), 0);
  }

  std::optional<PlanResult> complete_unconstrained(const RobotState& state, const Vector& goal,
                                                  const Vector& lower_bound,
                                                  const Vector& upper_bound,
                                                  QPResult result, int steps) {
    Vector position = state.q, previous_velocity = state.v;
    if (steps) {
      position = result.x.segment((steps - 1) * joint_count, joint_count);
      previous_velocity = result.x.segment(trajectory_size + (steps - 1) * joint_count, joint_count);
    }
    for (int k = steps; k < horizon; ++k) {
      const auto row = k * joint_count;
      auto velocity = result.x.segment(trajectory_size + row, joint_count);
      velocity = unconstrained_feedback[k] * (goal - position);
      position += dt * velocity;
      if (!(velocity.cwiseAbs().array() <= limits.velocity.array()).all() ||
          !(position.array() >= limits.lower.array()).all() ||
          !(position.array() <= limits.upper.array()).all())
        return std::nullopt;
      if (limits.acceleration.size() &&
          !((velocity - previous_velocity).cwiseAbs().array() <=
            dt * limits.acceleration.array()).all())
        return std::nullopt;
      result.x.segment(row, joint_count) = position;
      previous_velocity = velocity;
    }
    validate_solution(result, lower_bound, upper_bound);
    auto complete = make_plan(state, std::move(result));
    if (!complete.plan) return std::nullopt;
    return complete;
  }

  Vector shift_prefix_dual(const RobotState& state, const Vector& goal, Eigen::Index offset) const {
    if (!workspace || !prefix_dual_goal.size() || offset <= 0 || offset >= horizon ||
        !(goal.array() == prefix_dual_goal.array()).all())
      return {};
    const auto& previous = *last_plan;
    if (std::abs((state.stamp - previous.stamp) - offset * dt) > 1e-9 * dt ||
        (state.q - previous.positions.row(offset).transpose()).cwiseAbs().maxCoeff() > 1e-6 ||
        (state.v - previous.velocities.row(offset - 1).transpose()).cwiseAbs().maxCoeff() > 1e-6)
      return {};
    // The integrator, box and slew multipliers use the primal time axis.
    // Keep the overlap and leave new stages with zero multipliers.
    const Eigen::Map<const Vector> previous_dual(workspace->solution->y, lower.size());
    Vector shifted = Vector::Zero(lower.size());
    const Eigen::Index row_offset = offset * joint_count;
    const Eigen::Index retained = trajectory_size - row_offset;
    for (Eigen::Index block = 0; block < lower.size(); block += trajectory_size)
      shifted.segment(block, retained) = previous_dual.segment(block + row_offset, retained);
    if (!shifted.allFinite()) return {};
    return shifted;
  }

  QPResult solve_qp(const Vector& gradient, const Vector& lower_bound, const Vector& upper_bound,
                    const Vector& warm, const Vector& warm_dual, const Vector& measured_velocity,
                    bool slew_variables, bool* retryable = nullptr) {
    if (retryable) *retryable = false;
    if (warm.size() && !warm.allFinite())
      return {"error", {}, 0, INFINITY, "nonfinite sparse MPC warm start"};
    for (Eigen::Index i = 0; i < lower_bound.size(); ++i)
      if (lower_bound[i] > upper_bound[i])
        return {"infeasible", {}, 0, INFINITY, "inconsistent constraint bounds"};
    Vector lower_bounds = lower_bound.cwiseMax(-OSQP_INFTY),
           upper_bounds = upper_bound.cwiseMin(OSQP_INFTY);
    Vector scaled_gradient = gradient, scaled_warm = warm;
    scaled_gradient.head(trajectory_size) *= position_scale;
    if (scaled_warm.size()) scaled_warm.head(trajectory_size) /= position_scale;
    if (slew_variables) {
      scaled_gradient.conservativeResize(3 * trajectory_size);
      scaled_gradient.tail(trajectory_size).setZero();
      lower_bounds.conservativeResize(5 * trajectory_size);
      upper_bounds.conservativeResize(5 * trajectory_size);
      lower_bounds.tail(trajectory_size) = lower.tail(trajectory_size).cwiseMax(-OSQP_INFTY);
      upper_bounds.tail(trajectory_size) = upper.tail(trajectory_size).cwiseMin(OSQP_INFTY);
      lower_bounds.segment(3 * trajectory_size, trajectory_size).setZero();
      upper_bounds.segment(3 * trajectory_size, trajectory_size).setZero();
      lower_bounds.segment(3 * trajectory_size, joint_count) = measured_velocity.cwiseMax(-OSQP_INFTY);
      upper_bounds.segment(3 * trajectory_size, joint_count) = measured_velocity.cwiseMin(OSQP_INFTY);
      if (scaled_warm.size()) {
        scaled_warm.conservativeResize(3 * trajectory_size);
        auto differences = scaled_warm.tail(trajectory_size);
        const auto velocities = warm.tail(trajectory_size);
        differences.head(joint_count) = (velocities.head(joint_count) - measured_velocity) / slew_scale;
        differences.tail(trajectory_size - joint_count) =
            (velocities.tail(trajectory_size - joint_count) -
             velocities.head(trajectory_size - joint_count)) / slew_scale;
        if (!differences.allFinite()) scaled_warm.resize(0);
      }
    }
    if (!scaled_gradient.allFinite() || !scaled_warm.allFinite())
      return {"error", {}, 0, INFINITY, "nonfinite scaled MPC vectors"};
    if (workspace && workspace_has_slew_variables != slew_variables) {
      osqp_cleanup(workspace);
      workspace = nullptr;
    }
    c_int error = 0;
    if (!workspace) {
      CscStorage hessian_csc(slew_variables ? slew_hessian : scaled_hessian);
      CscStorage constraint_csc(slew_variables ? slew_constraint : scaled_constraint);
      OSQPData data{};
      data.n = scaled_gradient.size();
      data.m = lower_bounds.size();
      data.P = &hessian_csc.matrix;
      data.A = &constraint_csc.matrix;
      Vector setup_gradient;
      if (deferred_setup_goal.size()) {
        // Keep the first request's cost equilibration when an analytic plan
        // let that request skip workspace setup.
        setup_gradient = Vector::Zero(scaled_gradient.size());
        write_position_gradient(deferred_setup_goal, setup_gradient);
        setup_gradient.head(trajectory_size) *= position_scale;
      }
      data.q = setup_gradient.size() ? setup_gradient.data() : scaled_gradient.data();
      data.l = lower_bounds.data();
      data.u = upper_bounds.data();
      auto settings = detail::osqp_settings();
      settings.adaptive_rho_interval = 100;
      if (speculative_iterations_limit) settings.max_iter = speculative_iterations_limit;
      error = osqp_setup(&workspace, &data, &settings);
      if (!error && setup_gradient.size()) error = osqp_update_lin_cost(workspace, scaled_gradient.data());
      deferred_setup_goal.resize(0);
      workspace_has_slew_variables = slew_variables;
    } else {
      error = osqp_update_lin_cost(workspace, scaled_gradient.data());
      if (!error) error = osqp_update_bounds(workspace, lower_bounds.data(), upper_bounds.data());
    }
    if (error) {
      reset();
      return {"error", {}, 0, INFINITY, "OSQP setup/update failed"};
    }
    if (scaled_warm.size()) {
      error = warm_dual.size() ? osqp_warm_start(workspace, scaled_warm.data(), warm_dual.data()) :
                                osqp_warm_start_x(workspace, scaled_warm.data());
      if (error) {
        reset();
        return {"error", {}, 0, INFINITY, "OSQP warm start failed"};
      }
    }
    error = detail::execute_osqp(workspace);
    QPResult result;
    result.iterations = static_cast<int>(workspace->info->iter);
    result.detail = workspace->info->status;
    const auto status = workspace->info->status_val;
    if (error || status != OSQP_SOLVED) {
      if (retryable && !error)
        *retryable = status == OSQP_SOLVED_INACCURATE || status == OSQP_MAX_ITER_REACHED;
      result.status = detail::rejected_osqp_status(status);
      return result;
    }
    const Eigen::Map<const Vector> solution(workspace->solution->x, scaled_gradient.size());
    if (slew_variables && !solution.tail(trajectory_size).allFinite()) {
      result.detail = "nonfinite solution";
      return result;
    }
    result.x = solution.head(2 * trajectory_size);
    result.x.head(trajectory_size) *= position_scale;
    validate_solution(result, lower_bound, upper_bound);
    return result;
  }
};

SparseJointMPC::SparseJointMPC(JointLimits limits, int horizon, double dt, double tracking_weight,
                               double control_weight, double terminal_weight)
    : impl_(std::make_unique<Impl>(std::move(limits), horizon, dt, tracking_weight, control_weight,
                                   terminal_weight)) {}
SparseJointMPC::~SparseJointMPC() = default;
void SparseJointMPC::reset() { impl_->reset(); }

std::size_t SparseJointMPC::fixed_matrix_bytes() const {
  const auto& planner = *impl_;
  std::size_t subproblem_bytes = 0;
  if (planner.constrained_planner) subproblem_bytes += planner.constrained_planner->fixed_matrix_bytes();
  for (const auto& group : planner.grouped_prefixes)
    subproblem_bytes += group.second.planner->fixed_matrix_bytes();
  for (const auto& prefix : planner.prefixes)
    if (prefix.planner) subproblem_bytes += prefix.planner->fixed_matrix_bytes();
  return subproblem_bytes + detail::sparse_matrix_bytes(planner.hessian) +
         detail::sparse_matrix_bytes(planner.constraint) +
         detail::sparse_matrix_bytes(planner.scaled_hessian) +
         detail::sparse_matrix_bytes(planner.scaled_constraint) +
         detail::sparse_matrix_bytes(planner.slew_hessian) +
         detail::sparse_matrix_bytes(planner.slew_constraint);
}

SparseMPCProblem SparseJointMPC::formulate(const RobotState& state, const Vector& goal) const {
  Vector gradient, lower_bounds, upper_bounds;
  impl_->vectors(state, goal, gradient, lower_bounds, upper_bounds);
  return {impl_->hessian, impl_->constraint, std::move(gradient), std::move(lower_bounds),
          std::move(upper_bounds)};
}

PlanResult SparseJointMPC::solve(const RobotState& state, const Vector& goal) {
  auto& planner = *impl_;
  Vector gradient, lower_bounds, upper_bounds;
  planner.vectors(state, goal, gradient, lower_bounds, upper_bounds);
  if (auto result = planner.solve_unconstrained(state, goal, lower_bounds, upper_bounds)) {
    if (planner.horizon < planner.minimum_suffix_horizon && !planner.workspace &&
        !planner.deferred_setup_goal.size())
      planner.deferred_setup_goal = goal;
    planner.prefix_dual_goal.resize(0);
    return std::move(*result);
  }
  int axis_iterations = 0, prefix_iterations = 0;
  if (auto result = planner.solve_constrained_axes(state, goal, lower_bounds, upper_bounds, axis_iterations))
    return std::move(*result);
  if (auto result = planner.solve_prefix(state, goal, lower_bounds, upper_bounds, prefix_iterations)) {
    result->solver.iterations += axis_iterations;
    return std::move(*result);
  }
  planner.prepare_solver_matrices();
  const bool centered = planner.position_origin.size() != 0;
  Vector physical_lower, physical_upper;
  if (centered) {
    physical_lower = lower_bounds;
    physical_upper = upper_bounds;
    planner.center_vectors(goal, gradient, lower_bounds, upper_bounds);
  }
  const bool slew_variables = planner.slew_hessian.rows() != 0;
  const bool retain_prefix_dual = planner.speculative_iterations_limit == planner.prefix_iterations_limit &&
                                  !slew_variables;
  Vector warm, warm_dual;
  if (planner.last_plan && state.stamp >= planner.last_plan->stamp) {
    const auto offset =
        detail::interval(state.stamp, planner.last_plan->stamp, planner.dt, planner.horizon);
    warm.resize(2 * planner.trajectory_size);
    Vector position = state.q;
    if (centered) position -= planner.position_origin;
    for (int k = 0; k < planner.horizon; ++k) {
      const auto velocity =
          planner.last_plan->velocities.row(std::min<Eigen::Index>(k + offset, planner.horizon - 1))
              .transpose();
      position += planner.dt * velocity;
      warm.segment(k * planner.joint_count, planner.joint_count) = position;
      warm.segment(planner.trajectory_size + k * planner.joint_count, planner.joint_count) =
          velocity;
    }
    if (retain_prefix_dual) warm_dual = planner.shift_prefix_dual(state, goal, offset);
  }
  const bool reused_workspace = planner.workspace != nullptr &&
                                planner.workspace_has_slew_variables == slew_variables;
  const auto solve = [&](const Vector& guess, const Vector& dual, bool use_slew_variables,
                         bool* retryable = nullptr) {
    auto result = planner.solve_qp(
        gradient, lower_bounds, upper_bounds, guess, dual, state.v, use_slew_variables, retryable);
    if (centered && result.success()) {
      for (int k = 0; k < planner.horizon; ++k)
        result.x.segment(k * planner.joint_count, planner.joint_count) += planner.position_origin;
      planner.validate_solution(result, physical_lower, physical_upper);
    }
    return result;
  };
  bool retryable = false;
  auto result = solve(warm, warm_dual, slew_variables, &retryable);
  const bool speculative = planner.speculative_iterations_limit != 0;
  if (!speculative && reused_workspace && retryable) {
    // Keep the same formulation for the cold retry. A poor warm start
    // can fail even when the velocity-difference model converges cold.
    const auto first_iterations = result.iterations;
    const auto first_status = result.detail;
    planner.reset();
    result = solve(Vector(), Vector(), slew_variables);
    result.iterations += first_iterations;
    result.detail = "cold retry after " + first_status + "; " + result.detail;
  }
  const bool retry_original = !speculative && slew_variables &&
                              !result.success() && result.status != "infeasible";
  if (retry_original) {
    const auto first_iterations = result.iterations;
    planner.reset();
    result = solve(Vector(), Vector(), false);
    result.iterations += first_iterations;
    result.detail = "retry after velocity-difference solve: " + result.detail;
  }
  result.iterations += axis_iterations + prefix_iterations;
  auto outcome = planner.make_plan(state, std::move(result));
  if (retain_prefix_dual) {
    if (outcome.plan) planner.prefix_dual_goal = goal;
    else planner.prefix_dual_goal.resize(0);
  }
  return outcome;
}

}  // namespace wholebodyx
