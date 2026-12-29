#include "wholebodyx/minimax_mpc.hpp"
#include "braking_speed.hpp"
#include "plan_validation.hpp"
#include "time_utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wholebodyx {
namespace {

constexpr double eps = std::numeric_limits<double>::epsilon();

void require(bool valid, const char* detail) {
  if (!valid) throw std::invalid_argument(detail);
}

Vector allowance(Vector d, Eigen::Index n) {
  if (!d.size()) return Vector::Zero(n);
  require(d.size() == n && d.allFinite() && (d.array() >= 0.).all(),
          "invalid joint disturbance bounds");
  return d;
}

struct Interval {
  double lo, hi;
};

// Backward projection in displacement units, one joint at a time.
// For displacement x = dt*v, a row requires x in speed and
//   max_k(lo[k] - k*x) <= q <= min_k(hi[k] - k*x).
// The kth intercept is the unit-slope intercept k-1 steps ahead,
// shifted for disturbances and maximum slew. Only O(N) storage is needed.
struct Axis {
  struct Row {
    Interval position, speed;
  };
  std::vector<Row> rows;
  std::vector<double> offset;
  double dt, cap, slew, d, tol;
  int depth, blocked = -1;

  Axis(const JointLimits& limits, Eigen::Index j, double noise, int n, double step)
      : rows(n), dt(step), cap(step * limits.velocity[j]),
        slew(limits.acceleration.size() ? step * (step * limits.acceleration[j]) : 0.),
        d(noise), tol(128. * eps * std::max({1., std::abs(limits.lower[j]),
                                           std::abs(limits.upper[j])})) {
    require(std::isfinite(cap) && cap > 0. && std::isfinite(slew) &&
                (slew > 0. || !limits.acceleration.size()), "unrepresentable corridor dynamics");
    const int width = slew == 0. ? 1 : 1 + static_cast<int>(std::min(n-1., 2.*cap/slew));
    depth = slew == 0. ? 1 : std::max(1, static_cast<int>(std::min(4., std::ceil(d/slew))));
    offset.resize(width);
    for (int i = 0; i < width; ++i) {
      offset[i] = i * (.5 * (i+1) * slew - d);
      require(std::isfinite(offset[i]), "nonfinite corridor shift");
    }
  }

  int width(int t) const {
    return static_cast<int>(std::min(rows.size()-t, offset.size()));
  }

  Interval curve(int t, int i) const {
    const auto& c = rows[t+i].position;
    return {c.lo-offset[i], c.hi+offset[i]};
  }

  // For large displacement uncertainty, cut each end of the interval
  // directly at the intersection of the active lower and upper lines.
  bool cut(int t, int h, bool left, double& x) const {
    for (int pass = 0; pass <= h; ++pass) {
      double low = -INFINITY, high = INFINITY;
      int a = 0, b = 0;
      for (int i = 0; i < h; ++i) {
        const auto c = curve(t, i);
        const double travel = (i+1)*x;
        if (c.lo-travel > low) {
          low = c.lo-travel;
          a = i;
        }
        if (c.hi-travel < high) {
          high = c.hi-travel;
          b = i;
        }
      }
      if (low <= high) return true;
      if (left ? a <= b : a >= b) return low-high <= tol;
      const double value = (curve(t, a).lo-curve(t, b).hi)/(a-b);
      if (left ? value <= x : value >= x) return low-high <= tol;
      x = value;
    }
    throw std::runtime_error("corridor projection did not converge");
  }

  bool project(int t, int h, Interval& v) const {
    if (depth > 3) {
      return cut(t, h, true, v.lo) && cut(t, h, false, v.hi) && v.lo <= v.hi + tol;
    }
    // Old slopes k, i still overlap if min(k,i)*slew >= d. Only a few
    // new pairs remain when the disturbance is small.
    for (int i = 0; i < std::min(depth, h); ++i) {
      const auto base = curve(t, i);
      if (base.lo > base.hi + tol) return false;
      for (int k = i+1; k < h; ++k) {
        const auto later = curve(t, k);
        v.lo = std::max(v.lo, (later.lo-base.hi)/(k-i));
        v.hi = std::min(v.hi, (later.hi-base.lo)/(k-i));
      }
    }
    return v.lo <= v.hi + tol;
  }

  template <class Window>
  bool backward(Window window) {
    const int n = static_cast<int>(rows.size());
    blocked = n-1;
    auto last = window(n-1);
    Interval position{last.lo+d, last.hi-d};
    rows.back() = {position, {0., 0.}};
    if (position.lo > position.hi + tol) return false;
    for (int t = n-2; t >= 0; --t) {
      blocked = t;
      const auto box = window(t);
      auto& row = rows[t];
      row.position = {std::max(box.lo, position.lo)+d, std::min(box.hi, position.hi)-d};
      if (row.position.lo > row.position.hi + tol) return false;
      row.speed = {-cap, cap};
      const int h = width(t);
      if (slew > 0.) {
        row.speed.lo = std::max(-cap, rows[t+1].speed.lo-slew);
        row.speed.hi = std::min(cap, rows[t+1].speed.hi+slew);
        if (!project(t, h, row.speed)) return false;
      }
      position = {-INFINITY, INFINITY};
      for (int i = 0; i < h; ++i) {
        const auto c = curve(t, i);
        position.lo = std::max(position.lo, c.lo-(i+1)*row.speed.hi);
        position.hi = std::min(position.hi, c.hi-(i+1)*row.speed.lo);
      }
    }
    blocked = -1;
    return true;
  }

  Interval bounds(int t, double q, double previous) const {
    if (t <= blocked) return {INFINITY, -INFINITY};
    Interval v = rows[t].speed;
    if (slew > 0.) {
      v.lo = std::max(v.lo, previous*dt-slew);
      v.hi = std::min(v.hi, previous*dt+slew);
    }
    const int h = width(t);
    for (int i = 0; i < h; ++i) {
      const auto c = curve(t, i);
      v.lo = std::max(v.lo, (c.lo-q)/(i+1));
      v.hi = std::min(v.hi, (c.hi-q)/(i+1));
    }
    if (v.lo > v.hi + tol || v.lo/dt > v.hi/dt + 1e-8) return {INFINITY, -INFINITY};
    if (t+1 == static_cast<int>(rows.size())) return {0., 0.};
    if (v.lo > v.hi) v.lo = v.hi = .5*v.lo + .5*v.hi;
    return {v.lo/dt, v.hi/dt};
  }
};

int knot(double now, double start, double dt, int n) {
  require(now >= start && now < start + n*dt, "corridor plan is future-dated or expired");
  const auto t = static_cast<int>(std::round((now-start)/dt));
  const double tol = std::min(dt/16., (t+2.)*std::max({detail::ulp(now), detail::ulp(start),
                                                    detail::ulp(dt)}));
  require(t < n && std::abs(now-(start+t*dt)) <= tol, "corridor feedback requires a plan knot");
  return t;
}

std::optional<double> minimize(Axis& axis, const RobotState& state, const JointLimits& limits,
                               const Matrix& targets, const Matrix& profile, const Matrix& limit,
                               Eigen::Index j, int& iterations) {
  const int n = static_cast<int>(targets.rows());
  const double q = state.q[j], p = state.v[j], d = axis.d;
  const Interval box{limits.lower[j], limits.upper[j]};
  if (q < box.lo-axis.tol || q > box.hi+axis.tol) return std::nullopt;

  // Bound progress by the maximum acceleration, the speed cap and the
  // remaining time to reach rest, with disturbances opposing progress.
  double up = 0., down = 0., low = 0., high = 0.;
  for (int i = 0; i < n; ++i) {
    const double k = i+1., goal = targets(i,j), weight = profile(i,j);
    if (axis.slew > 0.) {
      const double cap = std::min(axis.cap, (n-k)*axis.slew);
      up += std::min(cap, p*axis.dt+k*axis.slew);
      down += std::min(cap, -p*axis.dt+k*axis.slew);
    } else {
      up = down = std::min(k, n-1.)*axis.cap;
    }
    const double error = std::max({goal-q-up+k*d, q-goal-down+k*d,
                                   goal-box.hi+2.*d, box.lo-goal+2.*d, d});
    low = std::max(low, error/weight);
    const double full = std::max(goal-box.lo, box.hi-goal);
    high = std::max(high, (limit.size() ? std::min(limit(i,j), full) : full)/weight);
  }
  if (!std::isfinite(low) || !std::isfinite(high))
    throw std::runtime_error("nonfinite minimax search interval");

  const auto accepts = [&]() {
    const auto v = axis.bounds(0, q, p);
    return v.lo <= v.hi;
  };
  const auto feasible = [&](double radius) {
    return axis.backward([&](int t) {
      const double range = radius*profile(t,j), center = targets(t,j);
      const double width = limit.size() ? std::min(limit(t,j), range) : range;
      return Interval{std::max(box.lo, center-width), std::min(box.hi, center+width)};
    }) && accepts();
  };
  ++iterations;
  if (feasible(low)) return low;
  ++iterations;
  if (!feasible(std::numeric_limits<double>::infinity())) return std::nullopt;
  high = std::max(low, high);
  const double unit = std::max(1e-9, 64.*eps*high);
  low = std::floor(low/unit);
  high = std::ceil(high/unit);
  while (high-low > 1.) {
    const double mid = low + std::floor(.5*(high-low));
    ++iterations;
    if (feasible(mid*unit))
      high = mid;
    else
      low = mid;
  }
  return high*unit;
}
}  // namespace

struct JointCorridor::Data {
  JointLimits limits;
  Matrix lower, upper;
  double dt, stamp;
  Vector disturbance;
  std::vector<Axis> axes;
};

JointCorridor::JointCorridor(JointLimits limits, Matrix lower, Matrix upper, double dt,
                             double stamp, Vector disturbance) {
  limits.validate();
  const auto size = limits.lower.size();
  require(lower.cols() == size && upper.cols() == size && lower.rows() == upper.rows() &&
          lower.rows() > 0 && lower.rows() <= std::numeric_limits<int>::max() &&
          lower.allFinite() && upper.allFinite() && (lower.array() <= upper.array()).all(),
          "invalid joint corridor windows");
  detail::time_window(stamp, dt, lower.rows());
  auto data = std::make_shared<Data>(Data{std::move(limits), std::move(lower), std::move(upper),
                                          dt, stamp, allowance(std::move(disturbance), size), {}});
  data->axes.reserve(size);
  for (Eigen::Index j = 0; j < size; ++j) {
    data->lower.col(j) = data->lower.col(j).cwiseMax(data->limits.lower[j]);
    data->upper.col(j) = data->upper.col(j).cwiseMin(data->limits.upper[j]);
    auto& axis = data->axes.emplace_back(data->limits, j, data->disturbance[j],
                                         static_cast<int>(data->lower.rows()), dt);
    axis.backward([&](int t) { return Interval{data->lower(t,j), data->upper(t,j)}; });
  }
  data_ = std::move(data);
}

const Matrix& JointCorridor::lower() const { return data_->lower; }
const Matrix& JointCorridor::upper() const { return data_->upper; }
const Vector& JointCorridor::disturbance() const { return data_->disturbance; }
double JointCorridor::dt() const { return data_->dt; }
double JointCorridor::stamp() const { return data_->stamp; }

std::pair<Vector, Vector> JointCorridor::velocity_bounds(const RobotState& state) const {
  state.validate();
  require(state.q.size() == lower().cols(), "state and corridor dimensions differ");
  const auto t = knot(state.stamp, stamp(), dt(), static_cast<int>(lower().rows()));
  Vector lo(state.q.size()), hi(state.q.size());
  for (Eigen::Index j = 0; j < lo.size(); ++j) {
    const auto& axis = data_->axes[j];
    const double low = t ? lower()(t-1,j) : data_->limits.lower[j];
    const double high = t ? upper()(t-1,j) : data_->limits.upper[j];
    if (state.q[j] < low-axis.tol || state.q[j] > high+axis.tol) {
      lo[j] = INFINITY;
      hi[j] = -INFINITY;
    } else {
      const auto v = axis.bounds(t, state.q[j], state.v[j]);
      lo[j] = v.lo;
      hi[j] = v.hi;
    }
  }
  return {std::move(lo), std::move(hi)};
}

MinimaxJointMPC::MinimaxJointMPC(JointLimits limits, int horizon, double dt, Vector disturbance,
                                 Matrix error_profile, Matrix error_limit)
    : limits_(std::move(limits)), horizon_(horizon), dt_(dt),
      disturbance_(allowance(std::move(disturbance), limits_.lower.size())),
      profile_(std::move(error_profile)), limit_(std::move(error_limit)) {
  limits_.validate();
  require(horizon_ > 0, "minimax horizon must be positive");
  detail::time_window(0., dt_, horizon_);
  if (!profile_.size()) profile_ = Matrix::Ones(horizon_, limits_.lower.size());
  require(profile_.rows() == horizon_ && profile_.cols() == limits_.lower.size() &&
          profile_.allFinite() && (profile_.array() > 0.).all(),
          "invalid minimax error profile");
  require(!limit_.size() || (limit_.rows() == horizon_ && limit_.cols() == limits_.lower.size()
          && (limit_.array() >= 0.).all()), "invalid minimax error limit");
}

void MinimaxJointMPC::reset() {
  corridor_.reset();
  radii_.resize(0);
  targets_.resize(0, 0);
}

PlanResult MinimaxJointMPC::solve(const RobotState& state, const Vector& goal) {
  reset();
  require(goal.size() == limits_.lower.size() && goal.allFinite(), "invalid minimax goal");
  return solve_trajectory(state, goal.transpose().replicate(horizon_, 1));
}

VelocityCommand MinimaxJointMPC::command(const RobotState& state) const {
  require(corridor_.has_value(), "minimax feedback requires a successful plan");
  auto [lo, hi] = corridor_->velocity_bounds(state);
  require((lo.array() <= hi.array()).all(), "state outside the minimax corridor");
  const auto t = knot(state.stamp, corridor_->stamp(), dt_, horizon_);
  Vector v(state.q.size());
  for (Eigen::Index j = 0; j < v.size(); ++j) {
    const double error = targets_(t,j)-state.q[j];
    const double desired = fixed_[j] && limits_.acceleration.size()
        ? std::copysign(detail::braking_speed(std::abs(error), limits_.acceleration[j], dt_), error)
        : error/dt_;
    v[j] = std::clamp(desired, lo[j], hi[j]);
  }
  return {std::move(v), state.stamp, state.stamp+dt_};
}

PlanResult MinimaxJointMPC::solve_trajectory(const RobotState& state, const Matrix& targets) {
  reset();
  state.validate();
  const auto joints = limits_.lower.size();
  require(state.q.size() == joints && targets.cols() == joints && targets.allFinite() &&
          (targets.rows() == horizon_ || targets.rows()-1 == horizon_),
          "invalid minimax reference window");
  detail::time_window(state.stamp, dt_, horizon_);
  int iterations = 0;
  try {
    targets_ = targets.bottomRows(horizon_);
    fixed_.resize(joints);
    radii_.resize(joints);
    for (Eigen::Index j = 0; j < joints; ++j) {
      fixed_[j] = (targets_.col(j).array() == targets_(0,j)).all();
      Axis axis(limits_, j, disturbance_[j], horizon_, dt_);
      int calls = 0;
      auto radius = minimize(axis, state, limits_, targets_, profile_, limit_, j, calls);
      iterations = std::max(iterations, calls);
      if (!radius) {
        reset();
        return {{"infeasible", {}, iterations, INFINITY, "cannot meet windows and stop"}, {}};
      }
      radii_[j] = *radius;
    }
    Matrix widths = profile_.array().rowwise() * radii_.transpose().array();
    if (limit_.size()) widths = widths.cwiseMin(limit_);
    corridor_.emplace(limits_, targets_-widths, targets_+widths, dt_, state.stamp, disturbance_);
    JointPlan plan{Matrix(horizon_+Eigen::Index{1}, joints), Matrix(horizon_, joints), state.stamp, dt_};
    RobotState current = state;
    plan.positions.row(0) = current.q.transpose();
    for (int t = 0; t < horizon_; ++t) {
      current.v = command(current).velocity;
      current.q += dt_*current.v;
      current.stamp = state.stamp + (t+1)*dt_;
      plan.velocities.row(t) = current.v.transpose();
      plan.positions.row(t+1) = current.q.transpose();
    }
    const double violation = std::max(detail::joint_plan_violation(plan, limits_, state),
        ((plan.positions.bottomRows(horizon_)-targets_).cwiseAbs()-widths).maxCoeff());
    if (!(violation <= 1e-7)) {
      reset();
      return {{"error", {}, iterations, violation, "invalid minimax rollout"}, {}};
    }
    Vector decision(plan.velocities.size());
    Eigen::Map<Matrix>(decision.data(), joints, horizon_) = plan.velocities.transpose();
    return {{"solved", std::move(decision), iterations, violation, "minimax position feedback"},
            std::move(plan)};
  } catch (const std::exception& e) {
    reset();
    return {{"error", {}, iterations, INFINITY, e.what()}, {}};
  }
}
}  // namespace wholebodyx
