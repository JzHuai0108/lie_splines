#include <bsplines/BSplineFitter.hpp>
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SimpleTypeTimePolicy.hpp>
#include <bsplines_ceres/TimedRnPrior.h>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <ceres/problem.h>
#include <ceres/solver.h>
#include <ceres/dynamic_autodiff_cost_function.h>
#include <gtest/gtest.h>
#include <iostream>
#include <sm/eigen/gtest.hpp>

namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using TimedRnPriorT =
    bsplines::ceres::TimedRnPrior<TestSpline::SplineOrder, TestSpline::TimePolicy,
                            TestSpline::scalar_t>;

ceres::Solver::Summary optimize(ceres::Problem &problem) {
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  options.max_num_iterations = 50;
  options.num_threads = 1;

  ceres::Solver::Summary summary;
  Solve(options, &problem, &summary);
  std::cout << summary.FullReport() << std::endl;

  return summary;
}

void addMeasurement(ceres::Problem &problem, TestSpline &spline,
                       double &sensorDelayEst, spline_time_t measurementTime,
                       const Eigen::Vector3d &pW) {
  TimedRnPriorT *pp(new TimedRnPriorT(measurementTime, pW, spline));
  spline_duration_t buffer = TestSpline::TimePolicy::getOne() / 20;
  auto resb = spline.clampTime(measurementTime - buffer);
  spline_time_t beginTime = resb.first;

  auto rese = spline.clampTime(measurementTime + buffer);
  spline_time_t endTime = rese.first;

  TestSpline::SegmentIterator ti = spline.getSegmentIterator(beginTime);
  TestSpline::SegmentIterator firstRelevantControlVertexIt(
      spline.getFirstRelevantSegmentByLast(ti));
  ti = spline.getSegmentIterator(endTime);
  pp->setControlVertexRange(firstRelevantControlVertexIt, ti);

  std::vector<double *> vec;
  auto end = ti;
  ++end;
  int totalVertices = 0;
  for (auto it = firstRelevantControlVertexIt; it != end;
       ++it, ++totalVertices) {
    vec.emplace_back(it->getControlVertex().data());
    pp->AddParameterBlock(3);
  }
  vec.emplace_back(&sensorDelayEst);
  pp->AddParameterBlock(1);
  pp->SetNumResiduals(3);
  problem.AddResidualBlock(pp, NULL, vec);

  if (0) {
    Eigen::VectorXd residual;
    residual.setZero(3);

    std::vector<
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
        jacs(totalVertices + 1);
    std::vector<double *> jacPointers(totalVertices + 1);
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    pp->Evaluate(&vec[0], residual.data(), jacPointers.data());
    std::cout << "initial residual " << residual.transpose() << std::endl;
  }
}

void addMeasurementAD(ceres::Problem &problem, TestSpline &spline,
                       double &sensorDelayEst, spline_time_t measurementTime,
                       const Eigen::Vector3d &pW) {  
  TimedRnPriorT *pp(new TimedRnPriorT(measurementTime, pW, spline));
  spline_duration_t buffer = TestSpline::TimePolicy::getOne() / 20;
  auto resb = spline.clampTime(measurementTime - buffer);
  spline_time_t beginTime = resb.first;
  auto rese = spline.clampTime(measurementTime + buffer);
  spline_time_t endTime = rese.first;

  TestSpline::SegmentIterator ti = spline.getSegmentIterator(beginTime);
  TestSpline::SegmentIterator firstRelevantControlVertexIt(
      spline.getFirstRelevantSegmentByLast(ti));
  ti = spline.getSegmentIterator(endTime);
  pp->setControlVertexRange(firstRelevantControlVertexIt, ti);
  ceres::DynamicAutoDiffCostFunction<TimedRnPriorT>* cost_function =
      new ceres::DynamicAutoDiffCostFunction<TimedRnPriorT>(pp);

  std::vector<double *> vec;
  auto end = ti;
  ++end;
  int totalVertices = 0;
  for (auto it = firstRelevantControlVertexIt; it != end;
       ++it, ++totalVertices) {
    vec.emplace_back(it->getControlVertex().data());
    cost_function->AddParameterBlock(3);
  }
  vec.emplace_back(&sensorDelayEst);
  cost_function->AddParameterBlock(1);
  cost_function->SetNumResiduals(3);
  problem.AddResidualBlock(cost_function, NULL, vec);

  if (1) {
    Eigen::VectorXd residual;
    residual.setZero(3);

    std::vector<
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
        jacs(totalVertices + 1);
    std::vector<double *> jacPointers(totalVertices + 1);
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    // For easy coding, we use a 3x3 matrix to hold the last Jacobian of size 3x1.
    // As such, we'd better set its extra values zero.
    jacs[totalVertices].setZero();
    pp->Evaluate(&vec[0], residual.data(), jacPointers.data());

    Eigen::VectorXd residualAD;
    residualAD.setZero(3);

    std::vector<
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
        jacADs(totalVertices + 1);
    std::vector<double *> jacADPointers(totalVertices + 1);
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacADPointers[i] = jacADs[i].data();
    }
    jacADs[totalVertices].setZero();
    cost_function->Evaluate(&vec[0], residualAD.data(), jacADPointers.data());
    EXPECT_LT((residual - residualAD).lpNorm<Eigen::Infinity>(), 1e-5) << 
        "Residual " << residual.transpose() << " ResidualAD " << residualAD.transpose();
    for (int i = 0; i < totalVertices + 1; ++i) {
      EXPECT_LT((jacADs[i] - jacs[i]).lpNorm<Eigen::Infinity>(), 1e-5) <<
          i << "\njac\n" << jacs[i] << "\njacAD\n" << jacADs[i] << "\nnum param blocks " 
          << totalVertices + 1 << " num residual blocks " << problem.NumResidualBlocks()
          << " meas time " << measurementTime << "\n"
          << "begin time " << beginTime << " end time " << endTime << "\n"
          << "spline min time " << spline.getMinTime() << " spline max time " << spline.getMaxTime() << "\n";
    }
  }
}
} // namespace

TEST(RelMotionTestSuite, SO3Evaluate) {
  Eigen::Quaterniond q_WA = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_WB = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_AB_meas = Eigen::Quaterniond::UnitRandom();
  bsplines::ceres::SO3RelMotion relMotion(q_AB_meas);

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


void testTimeOffsetCalibration(bool autodiff) {
  TestSpline rbspline;
  std::vector<spline_time_t> timesV;
  std::vector<typename TestSpline::point_t,
              Eigen::aligned_allocator<typename TestSpline::point_t>>
      interpolationPointsV;

  const auto &manifold = rbspline.getManifold();
  auto p = manifold.getIdentity();

  size_t freq = 20;
  double duration = 10;
  spline_duration_t dt = TestSpline::TimePolicy::getOne() / freq;
  int numInterPoints = freq * duration;
  timesV.reserve(numInterPoints);
  interpolationPointsV.reserve(numInterPoints);

  /*
   * Problem setup: We have two series of angular rates that has a constant unknown time offset.
   * One series is used for initializing the R3 spline.
   * The other is used as angular rate measurements.
   * In optimization, the control points in the spline are set constant, and
   * we only optimize for the time offset, by using the angular rate measurements.
  */
  int knotFreq = 50;
  int numberOfSegments = knotFreq * duration;
  double lambda = 0.1;
  spline_time_t minTime = TestSpline::TimePolicy::getOne() * 60;
  spline_time_t lastTime = minTime;
  for (int i = 0; i < numInterPoints; i++) {
    double deltat = i * 1.0 / freq;
    double theta = deltat * 2 * M_PI / 10;
    double phi = deltat * 2 * M_PI / 20;
    double r = 2;
    p = Eigen::Vector3d(r * cos(2 * theta) * sin(phi), 2 * r * cos(theta) * cos(phi), 4 * r * sin(theta));
    interpolationPointsV.push_back(p);
    timesV.push_back(lastTime + dt);
    lastTime = timesV.back();
  }

  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      rbspline, timesV, interpolationPointsV, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);

  ceres::Problem problem;

  for (auto iter = rbspline.getControlVertexBegin();
       iter != rbspline.getControlVertexEnd(); iter++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
    problem.SetParameterBlockConstant(iter->getControlVertex().data());
  }

  double timeOffsetRef = 3e-2;
  double timeOffsetInit = 0.02;
  double timeOffsetEst = timeOffsetInit;
  problem.AddParameterBlock(&timeOffsetEst, 1);

  for (size_t i = 0; i < timesV.size(); ++i) {
    if (autodiff) {
        addMeasurementAD(problem, rbspline, timeOffsetEst, 
        timesV[i] - TestSpline::TimePolicy::getOne() * timeOffsetRef, 
        interpolationPointsV[i]);
    } else {
        addMeasurement(problem, rbspline, timeOffsetEst, 
        timesV[i] - TestSpline::TimePolicy::getOne() * timeOffsetRef, 
        interpolationPointsV[i]);
    }
  }
  std::cout << "Start optimizing with autodiff? " << autodiff << "." << std::endl;
  optimize(problem);
  std::cout << "Expected time offset: " << timeOffsetRef << std::endl;
  std::cout << "Initial time offset: " << timeOffsetInit << std::endl;
  std::cout << "Estimated time offset: " << timeOffsetEst << std::endl;
  EXPECT_LT(fabs(timeOffsetRef - timeOffsetEst), 1e-6);
}

TEST(EuclideanBSplineCeresTestSuite, Optimize) {
  testTimeOffsetCalibration(false);
}

TEST(EuclideanBSplineCeresTestSuite, OptimizeAD) {
  testTimeOffsetCalibration(true);
}

