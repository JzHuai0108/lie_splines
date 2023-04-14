#include <bsplines/BSplineFitter.hpp>
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <ceres/ceres.h>
#include <gtest/gtest.h>
#include <iostream>
#include <sm/eigen/gtest.hpp>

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
                       spline_time_t &sensorDelay, spline_time_t measurementTime,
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
    std::vector<double *> jacPointers(totalVertices + 1);
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    pp->Evaluate(&vec[0], residual.data(), jacPointers.data());
    std::cout << "initial residual " << residual.transpose() << std::endl;
  }
  return std::make_pair(pp, vec);
}
} // namespace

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
  std::cout << sensorDelay << std::endl;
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
TEST(EigenTestSuite, reinterpretCast) {
  constexpr int D = 20;
  Eigen::Matrix<double, D, 1> v;
  for (int i = 0; i < D; ++i) {
    v[i] = i + 1;
  }
  std::vector<double> a(D);
  for (int i = 0; i < D; ++i) {
    a[i] = D + i + 1;
  }

  double *p = v.data();
  Eigen::Matrix<double, D, 1> *vp1 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(p);
  Eigen::Matrix<double, D, 1> *vp2 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(a.data());
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp1)[i], p[i]);
    EXPECT_EQ((*vp2)[i], a[i]);
  }

  (*vp2)[0] = 10;
  (*vp2)[1] = 20;
  (*vp2)[2] = 30;
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp2)[i], a[i]);
  }

  Eigen::Matrix<double, D, 1> c = *vp2;
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp2)[i], c[i]);
  }
}

