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
    //the conjugate of the \c *this which is equal to the multiplicative inverse
    //The conjugate of a quaternion represents the opposite rotation.
    Eigen::AngleAxisd aa(q_WB.conjugate() * q_WA * measured_q_AB_);
    res = aa.axis() * aa.angle();
    if (jacobians) {
        //LogDiffMat inverse of the left Jacobian of the Hamilton quaternion.
        //property 1. logDiffMat(vec) of Hamilton = logDiffMat(-vec) of JPL.  ???what is JPL
        //property 2. rightJacobianInvSO3(vec) = leftJacobianInvSO3(-vec).
        Eigen::Matrix3d leftInvJ = hamilton::logDiffMat<double>(res);
        Eigen::Matrix3d R_BW = q_WB.conjugate().toRotationMatrix();
        if (jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[0]);
            //leftCols matrix.leftCols(q);前q列
            //rightCols matrix.rightCols(q); 后q列
            //matrix.col(j) 第j列
            j.leftCols(3) = leftInvJ * R_BW;
            j.col(3).setZero();//why?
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
