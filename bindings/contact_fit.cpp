// Optional active-set kernel for constrained contact projection. The Python
// controller still owns feasibility restoration, level locking and physical
// validation. Return None on numerical ambiguity so it can repeat the fit.
#include <Eigen/Dense>
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace py = pybind11;
namespace {
using Eigen::Index;
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// Bound ||R^-1||_inf by backward substitution with absolute values.
// Use QR only when every singular value clears the SVD threshold.
bool full_rank(const Matrix& qr, double tol) {
  const Index n = qr.cols();
  Vector bound(n);
  const double limit = 1. / (std::sqrt(static_cast<double>(n)) * tol);
  for (Index i = n; i-- > 0;) {
    const double pivot = std::abs(qr(i, i));
    if (!(pivot > tol)) return false;
    const Index k = n - i - 1;
    bound[i] = (1. + qr.row(i).tail(k).cwiseAbs().dot(bound.tail(k))) / pivot;
    if (!(bound[i] < limit)) return false;
  }
  return true;
}

py::object contact_fit(const Matrix& a, const Vector& b, const Matrix& c, const Vector& d,
                       std::vector<Index> active, double binding_atol) {
  const Index n = a.cols(), m = c.rows();
  if (a.rows() == 0 || a.rows() != b.size() || c.cols() != n || d.size() != m ||
      !a.allFinite() || !b.allFinite() || !c.allFinite() || !d.allFinite()) {
    throw py::value_error("expected finite, compatible contact fit arrays");
  }
  if (!std::isfinite(binding_atol) || binding_atol < 0.) {
    throw py::value_error("invalid binding tolerance");
  }
  std::vector<bool> held(m);
  for (Index i : active) {
    if (i < 0 || i >= m || held[i]) throw py::value_error("invalid active constraint");
    held[i] = true;
    if (std::abs(d[i]) > 1e-12) return py::none();
  }
  if (active.size() > static_cast<std::size_t>(n)) return py::none();
  if (m && d.minCoeff() < -1e-7) return py::none();
  Vector x = Vector::Zero(n);
  if (!n) return py::make_tuple(x, 0, std::vector<Index>{});
  const double scale = std::max(1., a.cwiseAbs().maxCoeff());
  const double tol = 64. * std::numeric_limits<double>::epsilon() *
                     std::max(a.rows(), n) * scale;
  Matrix q(n, n), rows(n, n);
  Eigen::HouseholderQR<Matrix> qr, task_qr;
  for (Index it = 1; it <= 10 * (m + n); ++it) {
    const Index k = static_cast<Index>(active.size());
    if (k > n) return py::none();
    if (k) {
      for (Index j = 0; j < k; ++j) rows.col(j) = c.row(active[j]).transpose();
      qr.compute(rows.leftCols(k));
      if (!full_rank(qr.matrixQR(), 1e-12)) return py::none();
      q = qr.householderQ();
    } else {
      q.setIdentity();
    }
    const auto basis = q.rightCols(n - k);
    if (k < n) {
      // Minimum-norm step on the current face. The rank threshold uses the
      // original task scale even when the projected task nearly vanishes.
      const Matrix reduced = a * basis;
      const Vector residual = b - a * x;
      if (!reduced.allFinite() || !residual.allFinite()) return py::none();
      Vector step(n);
      if (a.rows() == 1) {
        const double norm = reduced.norm();
        if (!std::isfinite(norm)) return py::none();
        step.setZero();
        if (norm > tol) step.noalias() = basis * (reduced.transpose() * (residual[0] / norm / norm));
      } else if (reduced.rows() >= reduced.cols() &&
                 full_rank(task_qr.compute(reduced).matrixQR(), tol)) {
        step.noalias() = basis * task_qr.solve(residual);
      } else {
        Eigen::JacobiSVD<Matrix> svd(reduced, Eigen::ComputeThinU | Eigen::ComputeThinV);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite()) return py::none();
        const Index rank = (svd.singularValues().array() > tol).count();
        const Vector coeff = (svd.matrixU().leftCols(rank).transpose() * residual)
                                 .cwiseQuotient(svd.singularValues().head(rank));
        step.noalias() = basis * (svd.matrixV().leftCols(rank) * coeff);
      }
      const double parallel = 1e-12 * step.norm();
      const Vector rates = c * step, room = d - c * x;
      if (!std::isfinite(parallel) || !rates.allFinite() || !room.allFinite()) return py::none();
      double fraction = 1.;
      Index blocker = -1;
      for (Index i = 0; i < m; ++i) {
        if (held[i] || rates[i] <= parallel) continue;
        const double f = std::max(0., room[i]) / rates[i];
        if (f < fraction) {
          fraction = f;
          blocker = i;
        }
      }
      x += fraction * step;
      if (!x.allFinite()) return py::none();
      if (blocker >= 0) {
        active.push_back(blocker);
        held[blocker] = true;
        continue;
      }
    }

    const Vector gradient = a.transpose() * (a * x - b);
    if (!gradient.allFinite()) return py::none();
    Vector multipliers(k);
    if (k) {
      multipliers = qr.matrixQR().topLeftCorner(k, k).triangularView<Eigen::Upper>()
                        .solve(-q.leftCols(k).transpose() * gradient);
      if (!multipliers.allFinite()) return py::none();
      Index worst;
      if (multipliers.minCoeff(&worst) < -1e-11 * std::max(1., gradient.cwiseAbs().maxCoeff())) {
        held[active[worst]] = false;
        active.erase(active.begin() + worst);
        continue;
      }
    }

    // Certify primal feasibility, stationarity and tightness in the input
    // coordinates. Never lock a level using only the projected gradient.
    const Vector violation = c * x - d;
    const Vector stationarity = gradient + rows.leftCols(k) * multipliers;
    const double limit = 1e-8 * scale * std::max(1., b.cwiseAbs().maxCoeff());
    if (!stationarity.allFinite() || !std::isfinite(limit) ||
        stationarity.cwiseAbs().maxCoeff() > limit || !violation.allFinite() ||
        (m && violation.maxCoeff() > 1e-7)) return py::none();
    std::vector<Index> binding;
    if (k) {
      const double threshold = std::max(binding_atol, 1e-9 * multipliers.cwiseAbs().maxCoeff());
      for (Index j = 0; j < k; ++j) {
        if (std::abs(violation[active[j]]) > 1e-9) return py::none();
        if (multipliers[j] > threshold) binding.push_back(active[j]);
      }
    }
    return py::make_tuple(x, it, binding);
  }
  return py::none();
}
}  // namespace

void bind_contact_fit(py::module_& module) {
  module.def("_contact_fit", &contact_fit, py::arg("a"), py::arg("b"), py::arg("c"), py::arg("d"),
             py::arg("initial_active") = std::vector<Index>{}, py::arg("binding_atol") = 1e-9);
}
