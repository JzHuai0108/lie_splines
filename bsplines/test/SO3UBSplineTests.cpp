/**
 * @file   SO3UBSplineTests.cpp
 * @author Jianzhu Huai
 * @date   Oct 8 2021
 *
 * @brief  Tests of the cumulative uniform B splines on Euclidean space and
 * SO(3). For SO(3), these tests validate efficient derivative computation.
 *
 */

#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/SO3BSpline.hpp>
#include <bsplines/UnitQuaternionBSpline.hpp>

#include <iostream>

#include "basalt/utils/test_utils.h"
#include "gtest/gtest.h"

#include "bsplines/NsecTimePolicy.hpp"
#include <sophus/so3.hpp>

constexpr bool kUniform = true; // This controls whether to test uniform or
                                 // nonuniform bsplines in the following tests.

template <int DIM, int N, int DERIV>
void testEvaluate(
    bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> &spline,
    int64_t t_ns) {
  typename bsplines::EuclideanBSpline<
      N, DIM, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  typedef typename bsplines::EuclideanBSpline<
      N, DIM, bsplines::NsecTimePolicy>::TYPE TSpline;
  using VectorD = typename TSpline::tangent_vector_t;
  using point_t = typename TSpline::point_t;
  using jacobian = typename TSpline::full_jacobian_t;

  jacobian J_spline;
  eval.evalJacobian(DERIV, J_spline);
  typename TSpline::SegmentConstIterator absBegin = spline.getAbsoluteBegin();
  typename TSpline::SegmentConstIterator firstRelevantIt =
      eval.getFirstRelevantSegmentIterator();
  int startVertexIndex = std::distance(
      absBegin,
      firstRelevantIt); // [s, s+N-1] are the relevant vertices for Jacobians.

  typename TSpline::SegmentIterator it = spline.getAbsoluteBegin();
  typename TSpline::SegmentIterator itEnd = spline.getAbsoluteEnd();

  VectorD x0;
  x0.setZero();

  std::stringstream ss;
  int j = 0;
  for (; it != itEnd; it++, j++) {
    ss << "d_val_d_knot " << j << " time " << t_ns << " N " << N;
    point_t J_a;
    J_a.setZero();
    int d = j - startVertexIndex;
    if (d >= 0 && d < N) {
      // J_a.diagonal().setConstant(J_spline[d]);
      J_a = J_spline.template block<3, 1>(0, d * 3);
      // J_a=J_spline;
    }

    test_jacobian(
        ss.str(), J_a,
        [&](const VectorD &x) {
          point_t original = it->getControlVertex();
          it->getControlVertex() += x;
          point_t res1 = eval.evalD(DERIV);
          it->getControlVertex() = original;
          return res1;
        },
        x0);
  }
}

template <int DIM, int N, int DERIV>
void testTimeDeriv(
    const bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> &spline,
    int64_t t_ns) {
  typename bsplines::EuclideanBSpline<
      N, DIM, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  typedef typename bsplines::EuclideanBSpline<
      N, DIM, bsplines::NsecTimePolicy>::TYPE TSpline;
  using point_t = typename TSpline::point_t;
  point_t d_val_d_t = eval.evalD(DERIV + 1);

  Eigen::Matrix<double, 1, 1> x0;
  x0.setZero();

  test_jacobian(
      "d_val_d_t", d_val_d_t,
      [&](const Eigen::Matrix<double, 1, 1> &x) {
        int64_t inc = x[0] * 1e9;
        typename bsplines::EuclideanBSpline<
            N, DIM, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
            e = spline.template getEvaluatorAt<N + 1>(t_ns + inc);
        return e.evalD(DERIV);
      },
      x0);
}

template <int N>
void testEvaluateSo3(bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline,
                     int64_t t_ns) {
  typedef
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::TYPE TSpline;
  using VectorD = typename TSpline::tangent_vector_t;
  using MatrixD = typename TSpline::min_matrix_t;
  using SO3 = typename TSpline::manifold_t;
  using point_t = typename TSpline::point_t;
  typename TSpline::angular_jacobian_t J_spline;

  typename TSpline::template Evaluator<N + 1> eval =
      spline.template getEvaluatorAt<N + 1>(t_ns);
  point_t res = eval.eval();
  eval.evalJacobian(J_spline);

  typename TSpline::SegmentConstIterator absBegin = spline.getAbsoluteBegin();
  typename TSpline::SegmentConstIterator firstRelevantIt =
      eval.getFirstRelevantSegmentIterator();
  int startVertexIndex = std::distance(
      absBegin,
      firstRelevantIt); // [s, s+N-1] are the relevant vertices for Jacobians.

  typename TSpline::SegmentIterator it = spline.getAbsoluteBegin();
  typename TSpline::SegmentIterator itEnd = spline.getAbsoluteEnd();

  VectorD x0;
  x0.setZero();

  int j = 0;
  for (; it != itEnd; it++, j++) {
    std::stringstream ss;
    ss << "d_val_d_knot " << j << " time " << t_ns << " N " << N;
    MatrixD J_a;
    J_a.setZero();
    int d = j - startVertexIndex;
    if (d >= 0 && d < N) {
      J_a = J_spline.template block<3, 3>(0, d * 3);
    }

    test_jacobian(
        ss.str(), J_a,
        [&](const VectorD &x) {
          point_t original = it->getControlVertex();
          it->getControlVertex() =
              hamilton::qplus(SO3::expAtId(x), it->getControlVertex());
          point_t res1 = eval.eval();
          it->getControlVertex() = original;
          return SO3::logAtId(hamilton::qplus(res1, hamilton::quatInv(res)));
        },
        x0);
  }
}

template <int N>
void testVelSo3(const bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline,
                int64_t t_ns) {
  using VectorD =
      typename bsplines::SO3BSpline<N,
                                    bsplines::NsecTimePolicy>::tangent_vector_t;
  using SO3 =
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::manifold_t;
  using point_t =
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::point_t;

  typename bsplines::SO3BSpline<
      N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  point_t res = eval.eval();

  auto start = std::chrono::high_resolution_clock::now();
  const int maxIter = 1;
  VectorD d_res_d_t;
  for (int i = 0; i < maxIter; ++i)
    d_res_d_t = eval.evalAngularVelocityLocal();
  auto stop = std::chrono::high_resolution_clock::now();
  double time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();

  start = std::chrono::high_resolution_clock::now();
  VectorD d_res_d_t2;
  for (int i = 0; i < maxIter; ++i)
    d_res_d_t2 = eval.evalAngularVelocity();
  stop = std::chrono::high_resolution_clock::now();
  double old_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();
  std::cout << "Elapsed time for VelSO3 (us): baseline " << old_time_us
            << ", efficient way " << time_us << ".\n";
  EXPECT_TRUE(d_res_d_t.isApprox(d_res_d_t2));

  Eigen::Matrix<double, 1, 1> x0;
  x0.setZero();

  test_jacobian(
      "d_val_d_t", d_res_d_t,
      [&](const Eigen::Matrix<double, 1, 1> &x) {
        int64_t inc = x[0] * 1e9;

        typename bsplines::SO3BSpline<
            N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
            e = spline.template getEvaluatorAt<N + 1>(t_ns + inc);
        point_t resplus = e.eval();
        return SO3::logAtId(hamilton::qplus(hamilton::quatInv(res), resplus));
      },
      x0);
}

template <int N>
void testUQVelSo3(
    const bsplines::UnitQuaternionBSpline<N, bsplines::NsecTimePolicy> &spline,
    int64_t t_ns) {
  using VectorD = typename bsplines::UnitQuaternionBSpline<
      N, bsplines::NsecTimePolicy>::tangent_vector_t;
  using point_t = typename bsplines::UnitQuaternionBSpline<
      N, bsplines::NsecTimePolicy>::point_t;

  typename bsplines::UnitQuaternionBSpline<
      N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  point_t res = eval.eval();

  VectorD d_res_d_t = eval.evalAngularVelocity();

  Eigen::Matrix<double, 1, 1> x0;
  x0.setZero();

  test_jacobian(
      "d_val_d_t", d_res_d_t,
      [&](const Eigen::Matrix<double, 1, 1> &x) {
        int64_t inc = x[0] * 1e9;

        typename bsplines::UnitQuaternionBSpline<
            N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
            e = spline.template getEvaluatorAt<N + 1>(t_ns + inc);
        point_t resplus = e.eval();
        return spline.getManifold().logAtId(
            sm::kinematics::qplus(resplus, sm::kinematics::quatInv(res)));
      },
      x0);
}

template <int N>
void testAccelSo3(
    const bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline,
    int64_t t_ns) {
  using VectorD =
      typename bsplines::SO3BSpline<5,
                                    bsplines::NsecTimePolicy>::tangent_vector_t;
  typename bsplines::SO3BSpline<
      N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  // TODO: shangjia, following testVelSo3, print timing for the below two
  // methods.
  auto start = std::chrono::high_resolution_clock::now();
  const int maxIter = 1;
  VectorD d_res_d_t;
  for (int i = 0; i < maxIter; i++)
    d_res_d_t = eval.evalAngularAccelerationLocal();
  auto stop = std::chrono::high_resolution_clock::now();
  double time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();

  start = std::chrono::high_resolution_clock::now();
  VectorD d_res_d_t2;
  for (int i = 0; i < maxIter; i++)
    d_res_d_t2 = eval.evalAngularAcceleration();
  stop = std::chrono::high_resolution_clock::now();
  double old_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();
  std::cout << "Elapsed time for AccelSo3(us): baseline " << old_time_us
            << ",efficient way " << time_us << ".\n";
  EXPECT_TRUE(d_res_d_t.isApprox(d_res_d_t2));

  Eigen::Matrix<double, 1, 1> x0;
  x0.setZero();
  test_jacobian(
      "d_val_d_t", d_res_d_t,
      [&](const Eigen::Matrix<double, 1, 1> &x) {
        int64_t inc = x[0] * 1e9;
        typename bsplines::SO3BSpline<
            N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
            e = spline.template getEvaluatorAt<N + 1>(t_ns + inc);
        return e.evalAngularVelocityLocal();
      },
      x0);
}

template <int N>
void testJerkSo3(
    const bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline,
    int64_t t_ns) {
  using VectorD =
      typename bsplines::SO3BSpline<N,
                                    bsplines::NsecTimePolicy>::tangent_vector_t;
  typename bsplines::SO3BSpline<
      N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
      eval = spline.template getEvaluatorAt<N + 1>(t_ns);
  // TODO: shangjia, following testVelSo3, print timing for the below two
  // methods.
  auto start = std::chrono::high_resolution_clock::now();
  const int maxIter = 1;
  VectorD d_res_d_t;
  for (int i = 0; i < maxIter; i++)
    d_res_d_t = eval.evalJerkLocal();
  auto stop = std::chrono::high_resolution_clock::now();
  double time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();

  start = std::chrono::high_resolution_clock::now();
  VectorD d_res_d_t2;
  for (int i = 0; i < maxIter; i++)
    d_res_d_t2 = eval.template evalAngularDerivative<3>();
  stop = std::chrono::high_resolution_clock::now();
  double old_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();
  std::cout << "Elapsed time for jerkSo3(us): baseline " << old_time_us
            << ",efficient way " << time_us << ".\n";
  EXPECT_TRUE(d_res_d_t.isApprox(d_res_d_t2));

  Eigen::Matrix<double, 1, 1> x0;
  x0.setZero();
  test_jacobian(
      "d_val_d_t", d_res_d_t,
      [&](const Eigen::Matrix<double, 1, 1> &x) {
        int64_t inc = x[0] * 1e9;
        typename bsplines::SO3BSpline<
            N, bsplines::NsecTimePolicy>::template Evaluator<N + 1>
            e = spline.template getEvaluatorAt<N + 1>(t_ns + inc);
        return e.evalAngularAccelerationLocal();
      },
      x0);
}

template <int N>
void testEvaluateSo3Vel(
    bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline, int64_t t_ns) {
  typedef
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::TYPE TSpline;
  using VectorD = typename TSpline::tangent_vector_t;
  using MatrixD = typename TSpline::min_matrix_t;
  using SO3 = typename TSpline::manifold_t;
  using point_t = typename TSpline::point_t;
  typename TSpline::angular_jacobian_t J_spline, J_spline2;

  typename TSpline::template Evaluator<N + 1> eval =
      spline.template getEvaluatorAt<N + 1>(t_ns);
  // TODO: shangjia, following testVelSo3, print timing for the below two
  // methods.
  auto start = std::chrono::high_resolution_clock::now();
  const int maxIter = 1;
  for (int i = 0; i < maxIter; i++)
    eval.evalAngularVelocityLocalJacobian(J_spline);
  auto stop = std::chrono::high_resolution_clock::now();
  double time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();

  start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < maxIter; i++)
    eval.evalAngularVelocityJacobian(J_spline2);
  stop = std::chrono::high_resolution_clock::now();
  double old_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();
  std::cout << "Elapsed time for EvaluateSo3Vel(us): baseline " << old_time_us
            << ",efficient way " << time_us << ".\n";
  EXPECT_TRUE(J_spline.isApprox(J_spline2, 1e-8));

  typename TSpline::SegmentConstIterator absBegin = spline.getAbsoluteBegin();
  typename TSpline::SegmentConstIterator firstRelevantIt =
      eval.getFirstRelevantSegmentIterator();
  int startVertexIndex = std::distance(
      absBegin,
      firstRelevantIt); // [s, s+N-1] are the relevant vertices for Jacobians.

  typename TSpline::SegmentIterator it = spline.getAbsoluteBegin();
  typename TSpline::SegmentIterator itEnd = spline.getAbsoluteEnd();

  VectorD x0;
  x0.setZero();

  int j = 0;
  for (; it != itEnd; it++, j++) {
    std::stringstream ss;
    ss << "d_val_d_knot " << j << " time " << t_ns << " N " << N;
    MatrixD J_a;
    J_a.setZero();
    int d = j - startVertexIndex;
    if (d >= 0 && d < N) {
      J_a = J_spline.template block<3, 3>(0, d * 3);
    }

    test_jacobian(
        ss.str(), J_a,
        [&](const VectorD &x) {
          point_t original = it->getControlVertex();
          it->getControlVertex() =
              hamilton::qplus(SO3::expAtId(x), it->getControlVertex());
          VectorD res1 = eval.evalAngularVelocityLocal();
          it->getControlVertex() = original;
          return res1;
        },
        x0);
  }
}

template <int N>
void testEvaluateSo3Accel(
    bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> &spline, int64_t t_ns) {
  using VectorD =
      typename bsplines::SO3BSpline<N,
                                    bsplines::NsecTimePolicy>::tangent_vector_t;
  using MatrixD =
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::min_matrix_t;
  using SO3 =
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::manifold_t;

  typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::angular_jacobian_t
      J_accel,
      J_accel2;
  typedef
      typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::TYPE TSpline;
  using point_t = typename TSpline::point_t;
  typename TSpline::template Evaluator<3> eval =
      spline.template getEvaluatorAt<3>(t_ns);
  // TODO: shangjia, following testVelSo3, print timing for the below two
  // methods.
  auto start = std::chrono::high_resolution_clock::now();
  const int maxIter = 1;
  for (int i = 0; i < maxIter; i++)
    eval.evalAngularAccelerationLocalJacobian(J_accel);
  auto stop = std::chrono::high_resolution_clock::now();
  double time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();

  start = std::chrono::high_resolution_clock::now();
  for (int i = 0; i < maxIter; i++)
    eval.evalAngularAccelerationJacobian(J_accel2);
  stop = std::chrono::high_resolution_clock::now();
  double old_time_us =
      std::chrono::duration_cast<std::chrono::microseconds>(stop - start)
          .count();
  std::cout << "Elapsed time for EvaluteAccelSo3(us): baseline " << old_time_us
            << ",efficient way " << time_us << ".\n";
  EXPECT_TRUE(J_accel.isApprox(J_accel2, 1e-8));

  typename TSpline::SegmentConstIterator absBegin = spline.getAbsoluteBegin();
  typename TSpline::SegmentConstIterator firstRelevantIt =
      eval.getFirstRelevantSegmentIterator();
  long startVertexIndex = std::distance(absBegin, firstRelevantIt);

  typename TSpline::SegmentIterator it = spline.getAbsoluteBegin();
  typename TSpline::SegmentIterator itEnd = spline.getAbsoluteEnd();

  VectorD x0;
  x0.setZero();
  MatrixD J_a;
  int j = 0;
  std::stringstream ss;
  for (; it != itEnd; it++, j++) {
    ss << "d_vel_d_knot" << j << "time" << t_ns << "N" << N;
    J_a.setZero();
    long d = j - startVertexIndex;
    if (d >= 0 && d < N) {
      J_a = J_accel.template block<3, 3>(0, d * 3);
    }

    test_jacobian(
        ss.str(), J_a,
        [&](const VectorD &x) {
          point_t original = it->getControlVertex();
          it->getControlVertex() =
              hamilton::qplus(SO3::expAtId(x), it->getControlVertex());
          VectorD res1 = eval.evalAngularAccelerationLocal();
          it->getControlVertex() = original;
          return res1;
        },
        x0);
  }
}

TEST(SplineTest, UBSplineEvaluateKnots4) {
  static constexpr int DIM = 3;
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineEvaluateKnots5) {
  static constexpr int DIM = 3;
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineEvaluateKnots6) {
  static constexpr int DIM = 3;
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityKnots4) {
  static constexpr int DIM = 3;
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityKnots5) {
  static constexpr int DIM = 3;
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityKnots6) {
  static constexpr int DIM = 3;
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineAccelKnots4) {
  static constexpr int DIM = 3;
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 2>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineAccelKnots5) {
  static constexpr int DIM = 3;
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 2>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineAccelKnots6) {
  static constexpr int DIM = 3;
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluate<DIM, N, 2>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineEvaluateTimeDeriv4) {
  static constexpr int DIM = 3;
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineEvaluateTimeDeriv5) {
  static constexpr int DIM = 3;
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineEvaluateTimeDeriv6) {
  static constexpr int DIM = 3;
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 0>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityTimeDeriv4) {
  static constexpr int DIM = 3;
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityTimeDeriv5) {
  static constexpr int DIM = 3;
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, UBSplineVelocityTimeDeriv6) {
  static constexpr int DIM = 3;
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testTimeDeriv<DIM, N, 1>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineEvaluateKnots4) {
  static constexpr int N = 4;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // TODO: shangjia, replace all initRandomUniformSpline with initRandomSpline.
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  spline.print();
  for (int64_t t_ns = spline.getMinTime() + 2e9; t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineEvaluateKnots5) {
  static constexpr int N = 5;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineEvaluateKnots6) {
  static constexpr int N = 6;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocity4) {
  static constexpr int N = 4;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testVelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, UnitQuatCUBSplineVelocity4) {
  static constexpr int N = 4;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::UnitQuaternionBSpline<N, bsplines::NsecTimePolicy> uqspline;
  // uqspline.initRandomUniformSpline(minTime, maxTime, validSegments);
  uqspline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = uqspline.getMinTime() + 1e8;
       t_ns < uqspline.getMaxTime() - 1e8; t_ns += 1e8) {
    testUQVelSo3<N>(uqspline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocity5) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testVelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocity6) {
  static constexpr int N = 6;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testVelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAcceleration4) {
  static constexpr int N = 4;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testAccelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAcceleration5) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testAccelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAcceleration6) {
  static constexpr int N = 6;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testAccelSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineJerk5) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testJerkSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineJerk6) {
  static constexpr int N = 6;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime() + 1e8;
       t_ns < spline.getMaxTime() - 1e8; t_ns += 1e8) {
    testJerkSo3<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocityKnots4) {
  static constexpr int N = 4;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Vel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocityKnots5) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Vel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineVelocityKnots6) {
  static constexpr int N = 6;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Vel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAccelerationKnots4) {
  static constexpr int N = 4;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Accel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAccelerationKnots5) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Accel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineAccelerationKnots6) {
  static constexpr int N = 6;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  for (int64_t t_ns = spline.getMinTime(); t_ns < spline.getMaxTime();
       t_ns += 1e8) {
    testEvaluateSo3Accel<N>(spline, t_ns);
  }
}

TEST(SplineTest, SO3CUBSplineBounds) {
  static constexpr int N = 5;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);
  // std::cerr << "spline.getMaxTime() " << spline.getMaxTime() << std::endl;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::Evaluator<N + 1> eval =
      spline.getEvaluatorAt<N + 1>(spline.getMaxTime());
  eval.evalDRecursive(0);

  // std::cerr << "res1\n" << res1.matrix() << std::endl;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::Evaluator<N + 1>
      evalRight = spline.getEvaluatorAt<N + 1>(spline.getMinTime());

  evalRight.evalDRecursive(0);

  // std::cerr << "res2\n" << res2.matrix() << std::endl;

  // Sophus::SO3d res3 = spline.evaluate(spline.getMaxTime() + 1);
  // std::cerr << "res3\n" << res1.matrix() << std::endl;
  // Sophus::SO3d res4 = spline.evaluate(spline.getMinTime() - 1);
  // std::cerr << "res4\n" << res2.matrix() << std::endl;
}

TEST(SplineTest, UBSplineBounds) {
  static constexpr int N = 5;
  static constexpr int DIM = 3;

  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> spline;
  // spline.initRandomUniformSpline(minTime, maxTime, validSegments);
  spline.initRandomSpline(minTime, maxTime, validSegments, false, kUniform);

  // std::cerr << "spline.getMaxTime() " << spline.getMaxTime() << std::endl;

  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy>::Evaluator<N + 1>
      eval = spline.getEvaluatorAt<N + 1>(spline.getMaxTime());
  eval.eval();
  // std::cerr << "res1\n" << res1.matrix() << std::endl;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy>::Evaluator<N + 1>
      evalRight = spline.getEvaluatorAt<N + 1>(spline.getMinTime());
  evalRight.eval();
  // std::cerr << "res2\n" << res2.matrix() << std::endl;

  // Eigen::Vector3d res3 = spline.evaluate(spline.getMaxTime() + 1);
  // std::cerr << "res3\n" << res1.matrix() << std::endl;
  // Eigen::Vector3d res4 = spline.evaluate(spline.getMinTime() - 1);
  // std::cerr << "res4\n" << res2.matrix() << std::endl;
}

TEST(SplineTest, CrossProductTest) {
  Eigen::Matrix3d J_1;
  Eigen::Matrix3d J_2;
  Eigen::Matrix3d J_cross;
  Eigen::Vector3d v1;
  Eigen::Vector3d v2;
  J_1.setRandom();
  J_2.setRandom();
  v1.setRandom();
  v2.setRandom();

  J_cross = sm::kinematics::crossMx(J_1 * v1) * J_2 -
            sm::kinematics::crossMx(J_2 * v2) * J_1;

  test_jacobian(
      "cross_prod_test1", J_cross,
      [&](const Eigen::Vector3d &x) {
        return (J_1 * (v1 + x)).cross(J_2 * (v2 + x));
      },
      Eigen::Vector3d::Zero());

  J_cross = -sm::kinematics::crossMx(J_2 * v2) * J_1;

  test_jacobian(
      "cross_prod_test2", J_cross,
      [&](const Eigen::Vector3d &x) {
        return (J_1 * (v1 + x)).cross(J_2 * v2);
      },
      Eigen::Vector3d::Zero());

  J_cross = sm::kinematics::crossMx(J_1 * v1) * J_2;

  test_jacobian(
      "cross_prod_test2", J_cross,
      [&](const Eigen::Vector3d &x) {
        return (J_1 * v1).cross(J_2 * (v2 + x));
      },
      Eigen::Vector3d::Zero());
}
