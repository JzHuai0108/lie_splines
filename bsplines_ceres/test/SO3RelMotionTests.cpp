
#include <bsplines_ceres/SO3RelMotion.hpp>

#include <sm/eigen/NumericalDiff.hpp>
#include <sm/eigen/gtest.hpp>

#include <gtest/gtest.h>


TEST(RelMotionTestSuite, SO3Evaluate) {
  Eigen::Quaterniond q_WA = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_WB = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_AB_meas = Eigen::Quaterniond::UnitRandom();
  bsplines::SO3RelMotion relMotion(q_AB_meas);

  double const *const parameters[] = {q_WA.coeffs().data(), q_WB.coeffs().data()};
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JA, JB;
  double *jacobians[] = {JA.data(), JB.data()};
  Eigen::Vector3d residuals;
  relMotion.Evaluate(parameters, residuals.data(), jacobians);

  Eigen::Matrix<double, 3, 4> estJA;
  estJA.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WA;
    q_WA = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WA);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WA = original;
    estJA.col(c) = (residualsplus - residuals) / h;
  }

  Eigen::Matrix<double, 3, 4> estJB;
  estJB.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WB;
    q_WB = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WB);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WB = original;
    estJB.col(c) = (residualsplus - residuals) / h;
  }

  sm::eigen::assertNear(JA, estJA, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's first argument disagree.");
  sm::eigen::assertNear(JB, estJB, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's second argument disagree.");
}

TEST(RelMotionTestSuite, SO3BSplineEvaluate) {
  Eigen::Quaterniond q_WA = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_WB = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_AB_meas = Eigen::Quaterniond::UnitRandom();
  bsplines::SO3BSplineRelMotion relMotion(q_AB_meas);

  double const *const parameters[] = {q_WA.coeffs().data(), q_WB.coeffs().data()};
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JA, JB;
  double *jacobians[] = {JA.data(), JB.data()};
  Eigen::Vector3d residuals;
  relMotion.Evaluate(parameters, residuals.data(), jacobians);

  Eigen::Matrix<double, 3, 4> estJA;
  estJA.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WA;
    q_WA = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WA);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WA = original;
    estJA.col(c) = (residualsplus - residuals) / h;
  }

  Eigen::Matrix<double, 3, 4> estJB;
  estJB.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WB;
    q_WB = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WB);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WB = original;
    estJB.col(c) = (residualsplus - residuals) / h;
  }

  sm::eigen::assertNear(JA, estJA, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's first argument disagree.");
  sm::eigen::assertNear(JB, estJB, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's second argument disagree.");
}