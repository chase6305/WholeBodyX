#pragma once

#include "wholebodyx/control.hpp"

namespace wholebodyx {

// Row i constrains q after the command and unknown displacement at
// stamp + (i+1)*dt. Each step can introduce a fresh displacement up to
// disturbance per joint. The last commanded velocity must be zero.
class JointCorridor {
 public:
  JointCorridor(JointLimits limits, Matrix lower, Matrix upper, double dt, double stamp = 0.,
                Vector disturbance = Vector());
  // A lower velocity greater than the upper bound indicates infeasibility.
  std::pair<Vector, Vector> velocity_bounds(const RobotState&) const;
  const Matrix& lower() const;
  const Matrix& upper() const;
  const Vector& disturbance() const;
  double stamp() const;
  double dt() const;

 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};

// Minimize each joint's worst-case normalized tracking error. error_profile
// is a positive horizon-by-joints matrix (default ones). error_limit has
// the same shape and caps absolute errors (+inf disables a cap). The nominal
// plan assumes zero disturbance. Use command() or the corridor for feedback.
class MinimaxJointMPC final : public Planner {
 public:
  MinimaxJointMPC(JointLimits, int horizon = 15, double dt = .1,
                  Vector disturbance = Vector(), Matrix error_profile = Matrix(),
                  Matrix error_limit = Matrix());
  void reset() override;
  PlanResult solve(const RobotState&, const Vector& goal) override;
  PlanResult solve_trajectory(const RobotState&, const Matrix& targets);
  const Vector& error_bounds() const { return radii_; }
  std::optional<JointCorridor> corridor() const { return corridor_; }
  VelocityCommand command(const RobotState&) const;

 private:
  JointLimits limits_;
  int horizon_;
  double dt_;
  Vector disturbance_, radii_;
  Matrix profile_, limit_, targets_;
  std::vector<bool> fixed_;
  std::optional<JointCorridor> corridor_;
};
}  // namespace wholebodyx
