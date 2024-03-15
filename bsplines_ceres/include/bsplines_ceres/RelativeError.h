#include <ceres/dynamic_cost_function.h>
#include <Eigen/Core>

namespace bsplines {
namespace ceres {
template <int DIM, typename Scalar = double>
class EuclideanRelativeError : public ::ceres::SizedCostFunction<DIM, DIM, DIM> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  EuclideanRelativeError(const Eigen::Matrix<Scalar, DIM, 1> &measured,
                         const Eigen::Matrix<Scalar, DIM, 1> &sigma)
      : measured_(measured), inv_sigma_(sigma.cwiseInverse()) {}

  bool Evaluate(Scalar const *const *parameters, Scalar *residuals,
                Scalar **jacobians) const final {
    Eigen::Map<Eigen::Matrix<Scalar, DIM, 1>> res(residuals);
    Eigen::Map<const Eigen::Matrix<Scalar, DIM, 1>> p(parameters[0]);
    Eigen::Map<const Eigen::Matrix<Scalar, DIM, 1>> q(parameters[1]);
    res = (p - q - measured_).cwiseProduct(inv_sigma_);
    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jp(jacobians[0]);
        Jp = inv_sigma_.asDiagonal();
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jq(jacobians[1]);
        Jq = inv_sigma_.asDiagonal();
        Jq = -Jq;
      }
    }
    return true;
  }

  void EvaluateNumeric(Scalar *const *parameters, Scalar *residuals,
                       Scalar **jacobians) const {
    Eigen::Matrix<Scalar, DIM, 1> res0;
    Evaluate(parameters, res0.data(), nullptr);

    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jp(jacobians[0]);
        for (int i = 0; i < DIM; i++) {
          Eigen::Matrix<Scalar, DIM, 1> delta = Eigen::Matrix<Scalar, DIM, 1>::Zero();
          delta(i) = 1e-6;
          Eigen::Map<Eigen::Matrix<Scalar, DIM, 1>> p(parameters[0]);
          Eigen::Matrix<Scalar, DIM, 1> p0 = p;
          p += delta;
          Eigen::Matrix<Scalar, DIM, 1> res1;
          Evaluate(parameters, res1.data(), nullptr);
          p = p0;
          Jp.col(i) = (res1 - res0) / 1e-6;
        }
      }
      if (jacobians[1]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jq(jacobians[1]);
        for (int i = 0; i < DIM; i++) {
          Eigen::Matrix<Scalar, DIM, 1> delta = Eigen::Matrix<Scalar, DIM, 1>::Zero();
          delta(i) = 1e-6;
          Eigen::Map<Eigen::Matrix<Scalar, DIM, 1>> q(parameters[1]);
          Eigen::Matrix<Scalar, DIM, 1> q0 = q;
          q += delta;
          Eigen::Matrix<Scalar, DIM, 1> res1;
          Evaluate(parameters, res1.data(), nullptr);
          q = q0;
          Jq.col(i) = (res1 - res0) / 1e-6;
        }
      }
    }
  }

private:
  const Eigen::Matrix<Scalar, DIM, 1> measured_;
  const Eigen::Matrix<Scalar, DIM, 1> inv_sigma_;
};

} // namespace ceres
} // namespace bsplines
