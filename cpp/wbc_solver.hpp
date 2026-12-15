#pragma once

#include "wholebodyx/control.hpp"
#include "wbc_center.hpp"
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
  using Indices = std::vector<Eigen::Index>;
  const bool use_box_;
  std::shared_ptr<QPSolver> generic_;

  static double tolerance(const QuadraticProgram& p, const Matrix& h, Eigen::Index i,
                          double norm, bool check_sign) {
    const double scale = std::abs(p.gradient[i]) + h.col(i).cwiseAbs().sum() * norm;
    if (!std::isfinite(scale)) return -1.;
    // A tiny wrong sign on a weak bound can hide a larger velocity error.
    // Spend the remaining search budget resolving those signs first.
    const double factor = check_sign ? 4. : 64. * h.rows();
    return std::min(1e-10, factor * std::numeric_limits<double>::epsilon() * scale);
  }

  static bool stationary(const QuadraticProgram& p, const Matrix& h, const Vector& x,
                         bool check_sign = false) {
    const Vector residual = h * x + p.gradient;
    if (!residual.allFinite()) return false;

    // Check the KKT signs at the exact bounds. Elsewhere allow roundoff
    // relative to the scale of each row, including near-zero velocities.
    const double norm = x.cwiseAbs().maxCoeff();
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      if ((x[i] == p.lower[i] && residual[i] >= 0.) ||
          (x[i] == p.upper[i] && residual[i] <= 0.))
        continue;
      const bool active = x[i] == p.lower[i] || x[i] == p.upper[i];
      if (std::abs(residual[i]) > tolerance(p, h, i, norm, active && check_sign)) return false;
    }
    return true;
  }

  // Add violated bounds and release those with a wrong multiplier sign.
  // Moving to the midpoint just marks a joint free for the next face solve.
  static bool correct_bounds(const QuadraticProgram& p, const Matrix& h, Vector& x) {
    const Vector residual = h * x + p.gradient;
    if (!residual.allFinite()) return false;
    const double norm = x.cwiseMax(p.lower).cwiseMin(p.upper).cwiseAbs().maxCoeff();
    for (Eigen::Index i = 0; i < x.size(); ++i) {
      if (x[i] > p.lower[i] && x[i] < p.upper[i]) continue;
      if (p.lower[i] == p.upper[i] || x[i] < p.lower[i] || x[i] > p.upper[i]) {
        x[i] = std::clamp(x[i], p.lower[i], p.upper[i]);
        continue;
      }
      const double tol = tolerance(p, h, i, norm, true);
      if (tol < 0.) return false;
      if ((x[i] == p.lower[i] && residual[i] < -tol) ||
          (x[i] == p.upper[i] && residual[i] > tol))
        x[i] = .5 * p.lower[i] + .5 * p.upper[i];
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

  // A small Cholesky pivot means earlier columns explain most of this
  // column. Only then look for one strongly correlated predecessor. The
  // same predecessor can participate in several pairs, in either sign.
  static Indices find_pairs(const Matrix& h, const Eigen::LLT<Matrix>& factor) {
    constexpr double correlation = .99;
    const double cutoff = std::sqrt(1. - correlation * correlation);
    Indices pairs;
    for (Eigen::Index i = 1; i < h.rows(); ++i) {
      const double scale = std::sqrt(h(i, i));
      if (factor.matrixLLT()(i, i) > cutoff * scale) continue;
      double best = correlation * scale;
      Eigen::Index match = -1;
      for (Eigen::Index j = 0; j < i; ++j) {
        const double projection = std::abs(h(j, i)) / std::sqrt(h(j, j));
        if (projection > best) {
          best = projection;
          match = j;
        }
      }
      if (match < 0) continue;
      if (pairs.empty()) pairs.resize(h.rows(), -1);
      pairs[i] = match;
      if (pairs[match] < 0) pairs[match] = i;  // Skip its separate scalar step.
    }
    return pairs;
  }

  static bool predict_bounds(const QuadraticProgram& p, const Matrix& h, const Indices& pairs,
                             int sweeps, Vector& x) {
    for (int pass = 0; pass < sweeps; ++pass) {
      for (Eigen::Index i = 0; i < x.size(); ++i) {
        const Eigen::Index j = pairs.empty() ? -1 : pairs[i];
        if (j > i) continue;
        double residual = h.col(i).dot(x) + p.gradient[i];
        if (j >= 0) {
          // Eliminate j in the two-coordinate quadratic. Clamp the predicted
          // i, optimize j at that value, then correct i for any clipping of j.
          const double cross = h(j, i), ratio = cross / h(j, j);
          const double pivot = h(i, i) - ratio * cross;
          if (!(pivot > 0.) || !std::isfinite(pivot)) return false;
          const double other = h.col(j).dot(x) + p.gradient[j];
          const double first = x[i] - (residual - ratio * other) / pivot;
          if (!std::isfinite(first)) return false;
          const double delta = std::clamp(first, p.lower[i], p.upper[i]) - x[i];
          const double second = x[j] - (other + cross * delta) / h(j, j);
          if (!std::isfinite(second)) return false;
          const double bounded = std::clamp(second, p.lower[j], p.upper[j]);
          residual += cross * (bounded - x[j]);
          x[j] = bounded;
        }
        const double next = x[i] - residual / h(i, i);
        if (!std::isfinite(next)) return false;
        x[i] = std::clamp(next, p.lower[i], p.upper[i]);
      }
    }
    return true;
  }

  // Reoptimize the free joints F with the active joints A fixed.
  // Only the outer box and KKT checks can accept the result.
  static bool solve_face(const QuadraticProgram& p, const Matrix& h, Vector& x,
                         Indices& free_joints, Eigen::LLT<Matrix>& factor, bool refine) {
    free_joints.clear();
    free_joints.reserve(x.size());
    for (Eigen::Index i = 0; i < x.size(); ++i)
      if (x[i] > p.lower[i] && x[i] < p.upper[i]) free_joints.push_back(i);
    if (free_joints.empty()) return true;

    // Form only the required rows of H_FF x_F = -g_F - H_FA x_A.
    x(free_joints).setZero();
    Vector rhs(free_joints.size());
    for (Eigen::Index f = 0; f < rhs.size(); ++f) {
      const auto i = free_joints[f];
      rhs[f] = -p.gradient[i] - h.col(i).dot(x);
    }
    factor.compute(h(free_joints, free_joints));
    if (factor.info() != Eigen::Success) return false;
    factor.solveInPlace(rhs);
    x(free_joints) = rhs;
    if (refine) {
      // Near a weak bound, cancellation can put a free joint on the
      // wrong side. Refine once using the same factor and accumulate
      // the residual in extended precision where available.
      for (Eigen::Index f = 0; f < rhs.size(); ++f) {
        const auto i = free_joints[f];
        long double residual = p.gradient[i];
        for (Eigen::Index j = 0; j < x.size(); ++j)
          residual += static_cast<long double>(h(j, i)) * x[j];
        rhs[f] = static_cast<double>(-residual);
      }
      factor.solveInPlace(rhs);
      x(free_joints) += rhs;
    }
    return true;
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
    Indices pairs, free_joints;
    Vector start, interior;
    constexpr int max_updates = 16;
    for (int updates = 0; updates <= max_updates; ++updates) {
      // Leave more face corrections for nearly dependent columns.
      const int restart = pairs.empty() ? 12 : 10;
      if (!x.allFinite()) return std::nullopt;
      const bool feasible = (x.array() >= p.lower.array()).all() &&
                            (x.array() <= p.upper.array()).all();
      if (feasible && stationary(p, h, x, updates > 0 && updates <= restart))
        return QPResult{"solved", std::move(x), updates, 0., "WBC box optimum"};
      if (updates > restart && !feasible) {
        Vector projected = x.cwiseMax(p.lower).cwiseMin(p.upper);
        if (stationary(p, h, projected))
          return QPResult{"solved", std::move(projected), updates, 0., "WBC box optimum"};
      }
      if (updates == max_updates) {
        // With several nearly active joints, even a tiny projection can
        // spoil stationarity on other rows. Start from the interior guess
        // and correct one coordinate at a time without another face solve.
        interior = interior.cwiseMax(p.lower).cwiseMin(p.upper);
        if (predict_bounds(p, h, {}, 4, interior) && stationary(p, h, interior))
          return QPResult{"solved", std::move(interior), updates, 0., "WBC box optimum"};
        break;
      }
      if (updates == 0 && feasible) break;

      if (updates < restart) {
        // Large, cancelling unconstrained velocities are a poor starting
        // point for nearly parallel columns. Start those sweeps near rest.
        if (updates == 0) {
          pairs = find_pairs(h, factor);
          if (!pairs.empty()) x.setZero();
        }
        if (!feasible) {
          if (start.size() == 0)
            x = x.cwiseMax(p.lower).cwiseMin(p.upper);
          else if (!refine_step(p, h, start, updates, x))
            return std::nullopt;
        }
        if ((updates == 0 || feasible) &&
            !predict_bounds(p, h, pairs, updates + (pairs.empty() ? 2 : 8), x))
          return std::nullopt;
        if (feasible || start.size() != 0) start = x;
      } else if (updates == restart) {
        if (!estimate_wbc_face(p, h, x, interior)) return std::nullopt;
      } else if (!correct_bounds(p, h, x)) {
        return std::nullopt;
      }
      if (!solve_face(p, h, x, free_joints, factor, updates >= restart)) return std::nullopt;
    }
    return std::nullopt;
  }
};

}  // namespace wholebodyx::detail
