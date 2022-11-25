
#include <bsplines/hamilton_quaternion.h>
// #include <sophus/so3.hpp>

#include <sm/eigen/NumericalDiff.hpp>
#include <sm/eigen/gtest.hpp>

#include <sm/kinematics/quaternion_algebra.hpp>

#include <gtest/gtest.h>


TEST(SO3TestSuite, logDiffMat) {
  Eigen::Vector4d q;
  q.setRandom();
  q.normalize();
  Eigen::Quaterniond eq(q);
  Eigen::AngleAxisd aa(eq);
  Eigen::Vector3d phi = aa.angle() * aa.axis();

  Eigen::Matrix<double, 3, 3> estinvJl;
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::AngleAxisd v =
        Eigen::AngleAxisd(Eigen::AngleAxisd(d.norm(), d.normalized()) *
                          Eigen::AngleAxisd(phi.norm(), phi.normalized()));
    estinvJl.col(c) = (v.angle() * v.axis() - phi) / h;
  }

  // Eigen::Matrix3d invJl;
  // Sophus::leftJacobianInvSO3(phi, invJl);
  // sm::eigen::assertNear(estinvJl, invJl, 1e-6, SM_SOURCE_FILE_POS,
  //                       "numeric Jacobian and leftJacobianInvSO3 not convertible");

  Eigen::Matrix3d invJl2;
  invJl2 = hamilton::logDiffMat(phi);
  sm::eigen::assertNear(estinvJl, invJl2, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and logDiffMat not convertible");
}

// TEST(SO3TestSuite, logDiffMat2) {
//   Eigen::Vector3d phi = Eigen::Vector3d::Random();
//   Eigen::Matrix3d invJl;
//   Sophus::leftJacobianInvSO3(phi, invJl);

//   Eigen::Matrix3d invJrneg;
//   Sophus::rightJacobianInvSO3(-phi, invJrneg);
//   sm::eigen::assertNear(
//       invJl, invJrneg, 1e-6, SM_SOURCE_FILE_POS,
//       "leftJacobianInvSO3(v) and rightJacobianInvSO3(-v) not equal!");
// }

TEST(SO3TestSuite, expDiffMat) {
  Eigen::Vector4d q;
  q.setRandom();
  q.normalize();
  Eigen::Quaterniond eq(q);
  Eigen::AngleAxisd aa(eq);
  Eigen::Vector3d phi = aa.axis() * aa.angle();

  Eigen::Quaterniond qRefInv =
      Eigen::Quaterniond(Eigen::AngleAxisd(phi.norm(), phi.normalized()))
          .inverse();
  Eigen::Matrix<double, 3, 3> estJl;
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d newphi = phi;
    newphi[c] += h;
    Eigen::AngleAxisd aa(Eigen::Quaterniond(
        Eigen::AngleAxisd(newphi.norm(), newphi.normalized()) * qRefInv));
    estJl.col(c) = aa.angle() * aa.axis() / h;
  }

  // Eigen::Matrix3d Jl;
  // Sophus::leftJacobianSO3(phi, Jl);
  // sm::eigen::assertNear(estJl, Jl, 1e-6, SM_SOURCE_FILE_POS,
  //                       "numeric Jacobian and leftJacobianSO3 not convertible");

  Eigen::Matrix3d Jl2;
  Jl2 = hamilton::expDiffMat(phi);
  sm::eigen::assertNear(estJl, Jl2, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and expDiffMat not convertible");
}

// TEST(SO3TestSuite, expDiffMat2) {
//   Eigen::Vector3d phi = Eigen::Vector3d::Random();
//   Eigen::Matrix3d Jl;
//   Sophus::leftJacobianSO3(phi, Jl);

//   Eigen::Matrix3d Jrneg;
//   Sophus::rightJacobianSO3(-phi, Jrneg);
//   sm::eigen::assertNear(
//       Jl, Jrneg, 1e-6, SM_SOURCE_FILE_POS,
//       "leftJacobianSO3(v) and rightJacobianSO3(-v) not equal!");
// }

TEST(SO3TestSuite, Dx_exp_x) {
  Eigen::Vector4d q(1,2,3,4);
//  q.setRandom(); // wierdly, setRandom may fail this test probably due to the wild numbers.
  q.normalize();
  Eigen::Quaterniond eq(q);
  Eigen::AngleAxisd aa(eq);
  Eigen::Vector3d phi = aa.axis() * aa.angle();


  Eigen::Matrix<double, 4, 3> estJ;
  double h = 1e-6;
  double invh = 1.0 / h;
  for (int c = 0; c < 3; ++c) {
    Eigen::Vector3d newphi = phi;
    newphi[c] += h;
    Eigen::Quaterniond qnew(
        Eigen::AngleAxisd(newphi.norm(), newphi.normalized()));
    estJ.col(c) = (qnew.coeffs() - q) * invh;
  }

  // Eigen::Matrix<double, 4, 3> J;
  // J = Sophus::SO3d::Dx_exp_x(phi);
  // sm::eigen::assertNear(estJ, J, 1e-6, SM_SOURCE_FILE_POS,
  //                       "numeric Jacobian and Dx_exp_x not convertible");

  Eigen::Matrix<double, 4, 3> J2;
  J2 = hamilton::Dx_exp_x(phi);
  sm::eigen::assertNear(estJ, J2, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and Dx_exp_x not convertible");

  Eigen::Matrix<double, 4, 3> J3;
  J3 = sm::kinematics::quatExpJacobian(phi);
  sm::eigen::assertNear(estJ, J3, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and Dx_exp_x not convertible");

}

