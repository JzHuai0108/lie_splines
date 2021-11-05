#include <bsplines_ceres/SO3RelMotion.hpp>
#include <bsplines/hamilton_quaternion.h>
#include <sm/assert_macros.hpp>

namespace bsplines {
SO3RelMotion::SO3RelMotion() {}

SO3RelMotion::SO3RelMotion(const Eigen::Quaterniond &measured_q_AB) : measured_q_AB_(measured_q_AB) {}

bool SO3RelMotion::Evaluate(double const* const * parameters, double* residuals, double** jacobians) const {
    Eigen::Map<const Eigen::Quaterniond> q_WA(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> q_WB(parameters[1]);
    Eigen::Map<Eigen::Vector3d> res(residuals);
    Eigen::AngleAxisd aa(q_WB.conjugate() * q_WA * measured_q_AB_);
    res = aa.axis() * aa.angle();
    if (jacobians) {
        Eigen::Matrix3d leftInvJ = hamilton::logDiffMat<double>(res);
        Eigen::Matrix3d R_BW = q_WB.conjugate().toRotationMatrix();
        if (jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[0]);
            j.leftCols(3) = leftInvJ * R_BW;
            j.col(3).setZero();
        }
        if (jacobians[1]) {
            Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[1]);
            j.leftCols(3) = - leftInvJ * R_BW;
            j.col(3).setZero();
        }
    }
    return true;
}

SO3BSplineRelMotion::SO3BSplineRelMotion() {}

SO3BSplineRelMotion::SO3BSplineRelMotion(const Eigen::Quaterniond &measured_q_AB) : measured_q_AB_(measured_q_AB) {}

bool SO3BSplineRelMotion::Evaluate(double const* const * parameters, double* residuals, double** jacobians) const {
    // TODO(jhuai): initialize B spline segment iterators with parameters.
    Eigen::Map<const Eigen::Quaterniond> q_WA(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> q_WB(parameters[1]);
    Eigen::Map<Eigen::Vector3d> res(residuals);
    Eigen::AngleAxisd aa(q_WB.conjugate() * q_WA * measured_q_AB_);
    res = aa.axis() * aa.angle();
    if (jacobians) {
        Eigen::Matrix3d leftInvJ = hamilton::logDiffMat<double>(res);
        Eigen::Matrix3d R_BW = q_WB.conjugate().toRotationMatrix();
        if (jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[0]);
            j.leftCols(3) = leftInvJ * R_BW;
            j.col(3).setZero();
        }
        if (jacobians[1]) {
            Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[1]);
            j.leftCols(3) = - leftInvJ * R_BW;
            j.col(3).setZero();
        }
    }
    return true;
}
} // namespace bsplines
