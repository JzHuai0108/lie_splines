#include <bsplines/BSplineFitter.hpp>
#include <bsplines/hamilton_quaternion.h>
#include <bsplines/SO3BSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SimpleTypeTimePolicy.hpp>
#include <bsplines_ceres/RotatedVec3Prior.h>
#include <bsplines_ceres/RotationManifold.h>
#include <ceres/problem.h>
#include <ceres/solver.h>
#include <ceres/dynamic_autodiff_cost_function.h>
#include <gtest/gtest.h>
#include <iostream>


namespace {
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSpline;

typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using RotatedVec3PriorT = bsplines::ceres::RotatedVec3Prior<TestSpline::SplineOrder, TestSpline::TimePolicy>;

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

inline void SetQuaternionManifold(ceres::Problem* problem, double* qvec, bool autodiff) {
  if (autodiff) {
    problem->SetManifold(qvec, new ::ceres::EigenQuaternionManifold);
  } else {
    problem->SetManifold(qvec, new bsplines::ceres::RotationManifold);
  }
}

void addMeasurement(ceres::Problem &problem, TestSpline &spline,
                    double *q_BC_est, double &sensorDelayEst, spline_time_t measurementTime,
                       const Eigen::Vector3d &pW) {
  RotatedVec3PriorT *pp(new RotatedVec3PriorT(measurementTime, pW, spline));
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
    pp->AddParameterBlock(TestSpline::PointSize);
  }
  vec.emplace_back(q_BC_est);
  pp->AddParameterBlock(4);
  ++totalVertices;
  vec.emplace_back(&sensorDelayEst);
  pp->AddParameterBlock(1);
  ++totalVertices;
  pp->SetNumResiduals(3);
  problem.AddResidualBlock(pp, NULL, vec);

  if (0) {
    Eigen::VectorXd residual;
    residual.setZero(3);

    std::vector<
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
        jacs(totalVertices);
    std::vector<double *> jacPointers(totalVertices);
    for (int i = 0; i < totalVertices; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    pp->Evaluate(&vec[0], residual.data(), jacPointers.data());
    std::cout << "initial residual " << residual.transpose() << std::endl;
  }
}

void addMeasurementAD(ceres::Problem &problem, TestSpline &spline, double *q_BC_est,
                       double &sensorDelayEst, spline_time_t measurementTime,
                       const Eigen::Vector3d &pW) {
  RotatedVec3PriorT *pp(new RotatedVec3PriorT(measurementTime, pW, spline));

  std::pair<TestSpline::SegmentIterator, TestSpline::SegmentIterator> firstAndLastIt;
  { // getControlVertexRange(measurementTime, buffer), also update the implementation so that the last vertex is one beyond the valid.
    spline_duration_t buffer = TestSpline::TimePolicy::getOne() / 20;
    auto resb = spline.clampTime(measurementTime - buffer);
    spline_time_t beginTime = resb.first;
    auto rese = spline.clampTime(measurementTime + buffer);
    spline_time_t endTime = rese.first;
    TestSpline::SegmentIterator ti = spline.getSegmentIterator(beginTime);
    TestSpline::SegmentIterator firstRelevantControlVertexIt(
        spline.getFirstRelevantSegmentByLast(ti));
    ti = spline.getSegmentIterator(endTime);
    firstAndLastIt.first = firstRelevantControlVertexIt;
    firstAndLastIt.second = ti;
  }
  pp->setControlVertexRange(firstAndLastIt.first, firstAndLastIt.second);
  ceres::DynamicAutoDiffCostFunction<RotatedVec3PriorT>* cost_function =
      new ceres::DynamicAutoDiffCostFunction<RotatedVec3PriorT>(pp);

  std::vector<double *> vec;
  auto end = firstAndLastIt.second;
  ++end;
  int totalVertices = 0;
  for (auto it = firstAndLastIt.first; it != end;
       ++it, ++totalVertices) {
    vec.emplace_back(it->getControlVertex().data());
    cost_function->AddParameterBlock(TestSpline::PointSize);
  }
  vec.emplace_back(q_BC_est);
  cost_function->AddParameterBlock(4);
  ++totalVertices;
  vec.emplace_back(&sensorDelayEst);
  cost_function->AddParameterBlock(1);
  ++totalVertices;
  cost_function->SetNumResiduals(3);
  problem.AddResidualBlock(cost_function, NULL, vec);
  if (1) {
    Eigen::VectorXd residual;
    residual.setZero(3);

    std::vector<
        Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
        jacs(totalVertices);
    std::vector<double *> jacPointers(totalVertices);
    for (int i = 0; i < totalVertices; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    // For easy coding, we use a 3x3 matrix to hold the last Jacobian of size 3x1.
    // As such, we'd better set its extra values zero.
    jacs[totalVertices - 1].setZero();
    pp->Evaluate(&vec[0], residual.data(), jacPointers.data());

    Eigen::VectorXd residualAD;
    residualAD.setZero(3);
    std::vector<
        Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
        jacADs(totalVertices);
    std::vector<double *> jacADPointers(totalVertices);
    for (int i = 0; i < totalVertices; ++i) {
      jacADPointers[i] = jacADs[i].data();
    }
    jacADs[totalVertices - 1].setZero();
    cost_function->Evaluate(&vec[0], residualAD.data(), jacADPointers.data());
    EXPECT_LT((residual - residualAD).lpNorm<Eigen::Infinity>(), 1e-5) << 
        "Residual " << residual.transpose() << " ResidualAD " << residualAD.transpose();
    // We do not check Jacobians relative to the control vertices and the extrinsic rotation 
    // because we use different ceres::Manifold for them.
    for (int i = totalVertices - 1; i < totalVertices; ++i) {
      EXPECT_LT((jacADs[i] - jacs[i]).lpNorm<Eigen::Infinity>(), 1e-5) <<
          i << "\njac\n" << jacs[i] << "\njacAD\n" << jacADs[i] << "\nnum param blocks " 
          << totalVertices << " num residual blocks " << problem.NumResidualBlocks()
          << " meas time " << measurementTime << "\n"
          << "spline min time " << spline.getMinTime() << " spline max time " << spline.getMaxTime() << "\n";
    }
  }
}
} // namespace

void testSO3SpatialTemporalCalibration(bool autodiff) {
  /*
   * Problem setup: We have two series of data that has a constant unknown time offset.
   * One series is the rotations {W_R_C} obtained from the camera odometry. 
   * They are used for initializing the SO3 spline.
   * The other is the angular rates {B_omega_WB} obtained from the IMU.
   * They are used as measurements.
   * In optimization, the control points of the spline are set constant, and
   * we only optimize for the extrinsic parameter B_R_C, and the time offset, 
   * by using the angular rate measurements.
   * B_omega_WB(t) = B_R_C * angular_rate(SO3BSpline(t)).
  */
  TestSpline so3bspline;
  std::vector<spline_time_t> times; // t_i
  std::vector<typename TestSpline::point_t,
              Eigen::aligned_allocator<typename TestSpline::point_t>> points;  // R(t_i)
  std::vector<spline_time_t> otimes;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> omegaBs;

  size_t freq = 20;
  double duration = 10;
  spline_duration_t dt = TestSpline::TimePolicy::getOne() / freq;
  int numInterPoints = freq * duration;

  times.reserve(numInterPoints);
  points.reserve(numInterPoints);
  otimes.reserve(numInterPoints);
  omegaBs.reserve(numInterPoints);

  int knotFreq = 50;
  int numberOfSegments = knotFreq * duration;
  double lambda = 0.1;
  spline_time_t minTime = TestSpline::TimePolicy::getOne() * 60;
  spline_time_t lastTime = minTime;

  Eigen::Matrix<double, 4, 1> q_BC_ref = Eigen::Quaterniond::UnitRandom().coeffs();
  Eigen::Matrix<double, 4, 1> q_WCi = hamilton::quatIdentity();
  for (int i = 0; i < numInterPoints; i++) {
    double accumt = i * 1.0 / freq;
    double theta = accumt * 2 * M_PI / 10;
    double phi = accumt * 2 * M_PI / 20;
    double r = 0.1;
    Eigen::Vector3d omegaC(r * cos(theta), 2 * r * cos(phi), 2 * r * sin(theta));

    Eigen::Vector3d deltaq = omegaC * dt;
    Eigen::Matrix<double, 4, 1> q_WCip1 = hamilton::qplus(q_WCi, hamilton::axisAngle2quat(deltaq));
    points.push_back(q_WCip1);
    q_WCi = q_WCip1;
    times.push_back(lastTime + dt);
    lastTime = times.back();
  }

  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      so3bspline, times, points, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  for (auto t = so3bspline.getMinTime(); t < so3bspline.getMaxTime(); t += dt) {
    auto evaluator = so3bspline.getEvaluatorAt<2>(t);
    auto omegaC = evaluator.evalAngularVelocityLocal();
    otimes.push_back(t);
    Eigen::Vector3d omegaB = hamilton::quatRotate(q_BC_ref, omegaC);
    omegaBs.push_back(omegaB);
  }

  ceres::Problem problem;
  std::cout << "Adding param blocks" << std::endl;
  for (auto iter = so3bspline.getControlVertexBegin();
       iter != so3bspline.getControlVertexEnd(); iter++) {
    auto ptr = iter->getControlVertex().data();
    problem.AddParameterBlock(ptr, TestSpline::PointSize);
    SetQuaternionManifold(&problem, ptr, autodiff);
    problem.SetParameterBlockConstant(ptr);
  }
  Eigen::Vector3d deltaq = Eigen::Vector3d::Random() * 0.1;
  Eigen::Matrix<double, 4, 1> q_BC_init = hamilton::qplus(q_BC_ref, hamilton::axisAngle2quat(deltaq));
  Eigen::Matrix<double, 4, 1> q_BC_est = q_BC_init;
  problem.AddParameterBlock(q_BC_est.data(), 4);
  SetQuaternionManifold(&problem, q_BC_est.data(), autodiff);

  double timeOffsetRef = 3e-2;
  double timeOffsetInit = 0.02;
  double timeOffsetEst = timeOffsetInit;
  problem.AddParameterBlock(&timeOffsetEst, 1);
  std::cout << "Adding measurements" << std::endl;
  for (size_t i = 0; i < otimes.size() - 1; ++i) {
    if (autodiff) {
        addMeasurementAD(problem, so3bspline, q_BC_est.data(), timeOffsetEst, 
        otimes[i] - TestSpline::TimePolicy::getOne() * timeOffsetRef, 
        omegaBs[i]);
    } else {
        addMeasurement(problem, so3bspline, q_BC_est.data(), timeOffsetEst, 
        otimes[i] - TestSpline::TimePolicy::getOne() * timeOffsetRef, 
        omegaBs[i]);
    }
  }

  std::cout << "Start optimizing with autodiff? " << autodiff << "." << std::endl;
  optimize(problem);
  std::cout << "Expected time offset: " << timeOffsetRef << std::endl;
  std::cout << "Initial time offset: " << timeOffsetInit << std::endl;
  std::cout << "Estimated time offset: " << timeOffsetEst << std::endl;
  EXPECT_LT(fabs(timeOffsetRef - timeOffsetEst), 1e-6);

  EXPECT_LT((q_BC_ref - q_BC_est).lpNorm<Eigen::Infinity>(), 1e-6)
      << "Expected q_BC: " << q_BC_ref.transpose() << std::endl
      << "Initial q_BC: " << q_BC_init.transpose() << std::endl
      << "Estimated q_BC: " << q_BC_est.transpose() << std::endl;
  std::cout << "Expected q_BC: " << q_BC_ref.transpose() << std::endl
      << "Initial q_BC: " << q_BC_init.transpose() << std::endl
      << "Estimated q_BC: " << q_BC_est.transpose() << std::endl;
}

TEST(SO3BSplineCeresTestSuite, Optimize) {
  testSO3SpatialTemporalCalibration(false);
}

TEST(SO3BSplineCeresTestSuite, OptimizeAD) {
  testSO3SpatialTemporalCalibration(true);
}
