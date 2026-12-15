#pragma once

#include "wholebodyx/control.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace wholebodyx::detail {

// Private to KinematicWBC. Injected solvers always receive the original QP.
class WBCSolver final : public QPSolver {
 public:
  void reset() override { fallback_.reset(); }

  QPResult solve(const QuadraticProgram& p, const Vector& warm_start) override {
    if (warm_start.size() == 0) {
      if (auto result = solve_box(p)) return std::move(*result);
    }
    return fallback_.solve(p, warm_start);
  }

 private:
  OSQPSolver fallback_;

  static bool finite_box(const QuadraticProgram& p) {
    const auto n = p.gradient.size();
    return n > 0 && p.hessian.rows() == n && p.hessian.cols() == n &&
           p.lower.size() == n && p.upper.size() == n &&
           p.constraint.rows() == n && p.constraint.cols() == n &&
           p.hessian.allFinite() && p.gradient.allFinite() && p.lower.allFinite() &&
           p.upper.allFinite() && (p.lower.array() <= p.upper.array()).all() &&
           (p.hessian - p.hessian.transpose()).cwiseAbs().maxCoeff() <= 1e-10 &&
           p.constraint.allFinite() && p.constraint.isIdentity(0.);
  }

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

  static std::optional<QPResult> solve_box(const QuadraticProgram& p) {
    if (!finite_box(p)) return std::nullopt;
    const auto n = p.gradient.size();

    // Only an exactly diagonal objective separates into scalar minimizations.
    if (p.hessian.isDiagonal(0.)) {
      const auto diagonal = p.hessian.diagonal();
      if ((diagonal.array() <= 0.).any()) return std::nullopt;
      Vector x = -p.gradient.cwiseQuotient(diagonal);
      if (!x.allFinite()) return std::nullopt;
      x = x.cwiseMax(p.lower).cwiseMin(p.upper);
      return QPResult{"solved", std::move(x), 0, 0., "WBC box optimum"};
    }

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
      // After an infeasible reduced solve keep the old bounds and add all
      // new violations first. A feasible solve can release incorrect bounds.
      x = x.cwiseMax(p.lower).cwiseMin(p.upper);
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
