#pragma once

#include "wholebodyx/control.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace wholebodyx::detail {

// The velocity bounds already encode the identity constraint. Only the
// public QP and a generic solver need its dense matrix. Keep a diagonal
// objective compact as well until the first coupled task is added.
struct WBCProblem {
  WBCProblem(const JointLimits& limits, double regularization, double smoothing,
             const RobotState& state, const std::vector<LinearTask>& tasks, double dt);

  QuadraticProgram qp;
  Vector diagonal;

  void expand_hessian() {
    if (qp.hessian.size() == 0) qp.hessian = diagonal.asDiagonal();
  }

  void expand_matrices() {
    expand_hessian();
    const auto n = qp.gradient.size();
    qp.constraint = Matrix::Identity(n, n);
  }
};

class WBCSolver {
 public:
  explicit WBCSolver(std::shared_ptr<QPSolver> solver)
      : use_box_(!solver), generic_(solver ? std::move(solver) : std::make_shared<OSQPSolver>()) {}

  void reset() { generic_->reset(); }

  QPResult solve(WBCProblem& problem) {
    if (use_box_) {
      if (auto result = solve_box(problem)) return std::move(*result);
    }
    problem.expand_matrices();
    return generic_->solve(problem.qp);
  }

 private:
  const bool use_box_;
  std::shared_ptr<QPSolver> generic_;

  static bool stationary(const QuadraticProgram& p, const Matrix& h, const Vector& x) {
    const Vector residual = h * x + p.gradient;
    if (!residual.allFinite()) return false;

    // Check the KKT signs at the exact bounds. Elsewhere allow roundoff
    // relative to the scale of each row, including near-zero velocities.
    const double norm = x.cwiseAbs().maxCoeff();
    const double roundoff = 64 * x.size() * std::numeric_limits<double>::epsilon();
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      if ((x[i] == p.lower[i] && residual[i] >= 0.) ||
          (x[i] == p.upper[i] && residual[i] <= 0.))
        continue;
      const double scale = std::abs(p.gradient[i]) + h.col(i).cwiseAbs().sum() * norm;
      if (!std::isfinite(scale) || std::abs(residual[i]) > std::min(1e-10, roundoff * scale))
        return false;
    }
    return true;
  }

  // After releasing a wrong bound, clamping large overshoots independently
  // can send us back to the same corner. Keep the cheap batch update for
  // small overshoots, shrinking its range as the iteration budget runs down.
  static bool refine_step(const QuadraticProgram& p, const Matrix& h, const Vector& start,
                          int updates, Vector& x) {
    const Vector direction = x - start;
    if (!direction.allFinite()) return false;
    double fraction = 1., bound = 0.;
    Eigen::Index hit = -1;
    Eigen::Index violations = 0;
    bool local = true;
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      if (x[i] >= p.lower[i] && x[i] <= p.upper[i]) continue;
      ++violations;
      const double limit = x[i] < p.lower[i] ? p.lower[i] : p.upper[i];
      if (std::abs(x[i] - limit) > (p.upper[i] - p.lower[i]) / updates) local = false;
      const double step = (limit - start[i]) / direction[i];
      if (hit < 0 || step < fraction) {
        hit = i;
        bound = limit;
        fraction = step;
      }
    }
    if (hit < 0 || !std::isfinite(fraction)) return false;
    if (local) {
      x = x.cwiseMax(p.lower).cwiseMin(p.upper);
      return true;
    }
    // The first blocking bound gives a feasible descent step. Take a
    // longer projected step only when it improves on this one.
    x = (start + fraction * direction).cwiseMax(p.lower).cwiseMin(p.upper);
    x[hit] = bound;  // Pin the blocking joint exactly, even after rounding.
    if (violations == 1) return true;

    // Backtrack only when several joints could be fixed together. Compare
    // the costs by their difference to avoid subtracting two large values.
    constexpr int max_trials = 8;
    double step = 1.;
    for (int k = 0; k < max_trials && step > fraction; ++k, step *= .5) {
      Vector trial = (start + step * direction).cwiseMax(p.lower).cwiseMin(p.upper);
      trial[hit] = bound;
      const double change = (trial - x).dot(.5 * (h * (trial + x)) + p.gradient);
      if (std::isfinite(change) && change < 0.) {
        x.swap(trial);
        break;
      }
    }
    return true;
  }

  static std::optional<QPResult> solve_diagonal(const QuadraticProgram& p,
                                                const Eigen::Ref<const Vector>& diagonal) {
    if (!diagonal.allFinite() || (diagonal.array() <= 0.).any()) return std::nullopt;
    Vector x = -p.gradient.cwiseQuotient(diagonal);
    if (!x.allFinite()) return std::nullopt;
    x = x.cwiseMax(p.lower).cwiseMin(p.upper);
    return QPResult{"solved", std::move(x), 0, 0., "WBC box optimum"};
  }

  static std::optional<QPResult> solve_box(const WBCProblem& problem) {
    const auto& p = problem.qp;
    const auto n = p.gradient.size();
    if (!p.gradient.allFinite() || !p.lower.allFinite() || !p.upper.allFinite() ||
        (p.lower.array() > p.upper.array()).any())
      return std::nullopt;

    if (p.hessian.size() == 0) return solve_diagonal(p, problem.diagonal);
    if (!p.hessian.allFinite() ||
        (p.hessian - p.hessian.transpose()).cwiseAbs().maxCoeff() > 1e-10)
      return std::nullopt;
    if (p.hessian.isDiagonal(0.)) return solve_diagonal(p, p.hessian.diagonal());

    // The generic adapter uses the upper triangle. The full factor checks
    // positive definiteness and supplies the unconstrained minimizer.
    const Matrix h = p.hessian.selfadjointView<Eigen::Upper>();
    Eigen::LLT<Matrix> factor(h);
    if (factor.info() != Eigen::Success) return std::nullopt;
    // At very different scales a positive pivot may be pure roundoff.
    const auto pivots = factor.matrixLLT().diagonal();
    const double cutoff = std::sqrt(n * std::numeric_limits<double>::epsilon());
    if (pivots.minCoeff() <= cutoff * pivots.maxCoeff()) return std::nullopt;
    Vector x = factor.solve(-p.gradient);
    std::vector<Eigen::Index> free_joints;
    Vector start;
    constexpr int max_updates = 16;
    for (int updates = 0; updates <= max_updates; ++updates) {
      if (!x.allFinite()) return std::nullopt;
      const bool feasible = (x.array() >= p.lower.array()).all() &&
                            (x.array() <= p.upper.array()).all();
      if (feasible && stationary(p, h, x))
        return QPResult{"solved", std::move(x), updates, 0., "WBC box optimum"};
      if (updates == max_updates || (updates == 0 && feasible)) break;

      // Bounded coordinate minimizations predict the active bounds. Spend
      // more sweeps on difficult sets to avoid repeating a bad guess.
      // Add all violations initially. After the first feasible but
      // nonstationary solve, keep the last feasible point for backtracking.
      if (!feasible) {
        if (start.size() == 0)
          x = x.cwiseMax(p.lower).cwiseMin(p.upper);
        else if (!refine_step(p, h, start, updates, x))
          return std::nullopt;
      }
      const int sweeps = (updates == 0 || feasible) ? updates + 2 : 0;
      for (int pass = 0; pass < sweeps; ++pass) {
        for (Eigen::Index i = 0; i < n; ++i) {
          const double next = x[i] - (h.col(i).dot(x) + p.gradient[i]) / h(i, i);
          if (!std::isfinite(next)) return std::nullopt;
          x[i] = std::clamp(next, p.lower[i], p.upper[i]);
        }
      }
      free_joints.clear();
      free_joints.reserve(n);
      for (Eigen::Index i = 0; i < n; ++i)
        if (x[i] > p.lower[i] && x[i] < p.upper[i]) free_joints.push_back(i);
      if (free_joints.empty()) continue;

      // Reoptimize all free joints together: H_FF x_F = -g_F - H_FA x_A.
      // Only the full box and KKT checks above can accept the result.
      if (feasible || start.size() != 0) start = x;
      x(free_joints).setZero();
      const Vector gradient = h * x + p.gradient;
      factor.compute(h(free_joints, free_joints));
      if (factor.info() != Eigen::Success) return std::nullopt;
      Vector rhs = -gradient(free_joints);
      factor.solveInPlace(rhs);
      x(free_joints) = rhs;
    }
    return std::nullopt;
  }
};

}  // namespace wholebodyx::detail
