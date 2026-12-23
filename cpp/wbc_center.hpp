#pragma once

#include "wholebodyx/control.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>

namespace wholebodyx::detail {

// Use a bounded primal-dual predictor-corrector search to estimate the
// working set when coordinate updates stall. Keep the interior point as a
// starting guess for projected sweeps if the face is ambiguous. Neither
// estimate can be used as a command without the original box and KKT checks.
inline bool estimate_wbc_face(const QuadraticProgram& p, const Matrix& h, Vector& x,
                              Vector& interior) {
  const auto n = x.size();
  const Vector radius = .5 * p.upper - .5 * p.lower;
  x = .5 * p.upper + .5 * p.lower;
  // Write velocity as midpoint + radius * y, with -1 <= y <= 1.
  Matrix scaled = radius.asDiagonal() * h * radius.asDiagonal();
  Vector linear = radius.cwiseProduct(h * x + p.gradient);
  const double scale = scaled.diagonal().mean();
  if (!(scale > 0.) || !std::isfinite(scale)) return false;
  scaled /= scale;
  linear /= scale;
  // Fixed joints vanish from the scaled objective. Give their independent
  // dummy coordinates a positive diagonal so the Newton system stays SPD.
  for (Eigen::Index i = 0; i < n; ++i)
    if (p.lower[i] == p.upper[i]) scaled(i, i) = 1.;
  if (!scaled.allFinite() || !linear.allFinite() || scaled.diagonal().minCoeff() <= 0.)
    return false;

  const Vector zero = Vector::Zero(n);
  Vector y = zero;
  Vector left = Vector::Ones(n), right = Vector::Ones(n);  // Slacks 1+y and 1-y.
  Vector lower = linear.cwiseMax(0.) + .5 * scaled.diagonal();
  Vector upper = (-linear).cwiseMax(0.) + .5 * scaled.diagonal();
  Matrix system = scaled;
  Vector dy, dl, du;
  Eigen::LLT<Matrix> factor;
  auto step = [](const Vector& value, const auto& change, double fraction) {
    double alpha = 1.;
    for (Eigen::Index i = 0; i < value.size(); ++i)
      if (change[i] < 0.) alpha = std::min(alpha, -fraction * value[i] / change[i]);
    return alpha;
  };

  constexpr int max_steps = 32;
  constexpr double epsilon = std::numeric_limits<double>::epsilon();
  // At mu <= epsilon the sum of all 2n slack-multiplier products is
  // bounded by 2n * epsilon. Its square root is the balanced-pair scale.
  // Use a wider buffer for slack: in weak directions a nearly free
  // joint can still move appreciably under a very small reaction.
  const double reaction_margin = std::sqrt(2. * n * epsilon);
  const double slack_margin = std::sqrt(reaction_margin);
  auto bounds_separated = [&]() {
    for (Eigen::Index i = 0; i < n; ++i)
      if (std::min(left[i], right[i]) <= slack_margin &&
          std::abs(lower[i] - upper[i]) <= reaction_margin)
        return false;
    return true;
  };
  double mu = 0., best_mu = std::numeric_limits<double>::infinity();
  for (int k = 0; k <= max_steps; ++k) {
    mu = (left.dot(lower) + right.dot(upper)) / (2. * n);
    if (!(mu > 0.) || !std::isfinite(mu)) return false;
    // Near roundoff the last Newton step can increase complementarity.
    // Keep the best interior seed for the final projected sweeps.
    if (mu < best_mu) {
      best_mu = mu;
      interior = y;
    }
    // Stop early only if every joint is well inside the box or has a
    // clear reaction. Ambiguous faces keep the full centering budget.
    if (mu <= epsilon * epsilon || k == max_steps || (mu <= epsilon && bounds_separated()))
      break;
    system.diagonal() = scaled.diagonal() +
                        (lower.cwiseQuotient(left) + upper.cwiseQuotient(right));
    if (!system.diagonal().allFinite()) return false;
    factor.compute(system);
    if (factor.info() != Eigen::Success) return false;

    // Eliminate the changes in bound multipliers. The affine and centering
    // directions share one factorization and differ only in their targets
    // for the products of each slack and its multiplier.
    const Vector gradient = scaled * y + linear;
    auto direction = [&](const Vector& a, const Vector& b) {
      dy = a.cwiseQuotient(left) - b.cwiseQuotient(right) - gradient;
      factor.solveInPlace(dy);
      dl = (a - lower.cwiseProduct(dy)).cwiseQuotient(left) - lower;
      du = (b + upper.cwiseProduct(dy)).cwiseQuotient(right) - upper;
      return dy.allFinite() && dl.allFinite() && du.allFinite();
    };
    if (!direction(zero, zero)) return false;
    const double primal = std::min(step(left, dy, 1.), step(right, -dy, 1.));
    const double dual = std::min(step(lower, dl, 1.), step(upper, du, 1.));
    const double affine = ((left + primal * dy).dot(lower + dual * dl) +
                           (right - primal * dy).dot(upper + dual * du)) / (2. * n);
    const double ratio = std::clamp(affine / mu, 0., 1.);
    const Vector target = Vector::Constant(n, mu * ratio * ratio * ratio);
    if (!direction(target - dy.cwiseProduct(dl), target + dy.cwiseProduct(du))) return false;

    constexpr double fraction = .99;  // Stay strictly inside the box.
    const double a = std::min(step(left, dy, fraction), step(right, -dy, fraction));
    const double b = std::min(step(lower, dl, fraction), step(upper, du, fraction));
    y += a * dy;
    left += a * dy;
    right -= a * dy;
    lower += b * dl;
    upper += b * du;
    if (!(left.minCoeff() > 0. && right.minCoeff() > 0. &&
          lower.minCoeff() > 0. && upper.minCoeff() > 0.))
      return false;
  }

  interior = x + radius.cwiseProduct(interior);
  if (!interior.allFinite()) return false;
  // A large multiplier relative to the remaining slack suggests a bound.
  // Ignore reactions at roundoff even if the slack is extremely small.
  // The exact value of a free coordinate will come from the face solve.
  const double threshold = std::cbrt(mu);
  for (Eigen::Index i = 0; i < n; ++i) {
    const double reaction = lower[i] - upper[i];
    if (p.lower[i] == p.upper[i] || reaction >= std::max(n * epsilon, threshold * left[i]))
      x[i] = p.lower[i];
    else if (-reaction >= std::max(n * epsilon, threshold * right[i]))
      x[i] = p.upper[i];
  }
  return true;
}

}  // namespace wholebodyx::detail
