#include <bsplines/BSplineFitter.hpp>
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <ceres/ceres.h>
#include <gtest/gtest.h>
#include <iostream>

namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using PositionPriorT =
    bsplines::PositionPrior<TestSpline::SplineOrder, TestSpline::TimePolicy,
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

std::pair<PositionPriorT *, std::vector<double *>>
addPositionMeasurement(ceres::Problem &problem, TestSpline &spline,
                       double &sensorDelay, spline_time_t measurementTime,
                       const Eigen::Vector3d &pW) {
  PositionPriorT *pp(new PositionPriorT(measurementTime, pW, spline));
  // find the necessary vertices
  spline_duration_t buffer(0.5e9);
  spline_duration_t delay(sensorDelay);
  spline_time_t beginTime = spline.clampTime(measurementTime + delay - buffer);
  spline_time_t endTime = spline.clampTime(measurementTime + delay + buffer);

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
  vec.emplace_back(&sensorDelay);
  pp->AddParameterBlock(1);
  pp->SetNumResiduals(3);

  problem.AddResidualBlock(pp, NULL, vec);

  {
    Eigen::VectorXd residual;
    residual.setZero(3);

    // Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>
    std::vector<
        Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
        jacs(totalVertices + 1);
    double **jacPointers = new double *[totalVertices + 1];
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    pp->Evaluate(&vec[0], residual.data(), jacPointers);
    std::cout << "initial residual " << residual.transpose() << std::endl;

    delete[] jacPointers;
  }
  return std::make_pair(pp, vec);
}
} // namespace

TEST(EuclideanBSplineCeresTestSuite, Optimize) {
  TestSpline rbspline;
  std::vector<spline_time_t> timesV;
  std::vector<typename TestSpline::point_t,
              Eigen::aligned_allocator<typename TestSpline::point_t>>
      interpolationPointsV;
  const auto &manifold = rbspline.getManifold();
  auto p = manifold.getIdentity();
  int numberOfInterpolationPoints = 2;
  int numberOfSegments = 1;
  double lambda = 0.1;
  const spline_time_t minTime = 0, duration = TestSpline::TimePolicy::getOne(),
                      maxTime = minTime + duration;
  timesV.push_back(minTime);
  timesV.push_back(maxTime);
  for (int i = 0; i < numberOfInterpolationPoints; i++) {
    p = manifold.exp(p, 0.0 * TestSpline::tangent_vector_t::Random(
                                  (int)manifold.getDimension()));
    interpolationPointsV.push_back(p);
  }

  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      rbspline, timesV, interpolationPointsV, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  rbspline.print();

  ceres::Problem problem;
  int count = 0;
  for (auto iter = rbspline.getAbsoluteBegin();
       iter != rbspline.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(),
                              3 /*localParameterization*/);
  }

  ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelay = spline_duration_t(0.2e9);
  problem.AddParameterBlock(&sensorDelay, 1);
  Eigen::Vector3d pW(1.0, 1.0, 1.0);
  std::vector<PositionPriorT *> positionMeasurements;
  std::vector<std::vector<double *>> parameters;

  int numObservations = 1;
  for (int i = 0; i < numObservations; ++i) {
    std::pair<PositionPriorT *, std::vector<double *>> res =
        addPositionMeasurement(problem, rbspline, sensorDelay,
                               minTime - sensorDelay + 0.5 * duration + i * 100,
                               pW);
    positionMeasurements.push_back(res.first);
    parameters.emplace_back(res.second);
  }

  optimize(problem);
  for (int i = 0; i < numObservations; ++i) {
    Eigen::Vector3d residual;
    positionMeasurements[i]->Evaluate(&parameters[i][0], residual.data(), NULL);
    EXPECT_LT(residual.lpNorm<Eigen::Infinity>(), 1e-4);
  }
  for (int i = 0; i < numObservations; i++) {
    for (size_t j = 0u; j < parameters[i].size(); j++) {
      std::cout << parameters[i][j] << " ";
    }
    std::cout << std::endl;
  }
}
