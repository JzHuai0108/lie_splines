/**
 * @file   ReprojectionErrorTests.cpp
 * @author ShangJia Liu, Jianzhu Huai
 * @date   April 2023, Dec 2023
 *
 * @brief  stereo visual opt and stereo visual inertial opt on Euroc & tumvi datasets
 *
 */
#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/gravity_manifold.h>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/CTMap.h>
#include <bsplines_ceres/pose_manifold.h>
#include <bsplines_ceres/PosePrior.h>
#include <bsplines_ceres/ReprojectionFactors.hpp>
#include <bsplines_ceres/RotationManifold.h>
#include <bsplines_ceres/TimedRnPrior.h>
#include <sm/eigen/NumericalDiff.hpp>
#include <cmath>
#include <unordered_map>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <vio/VimapContainer.h>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

#include <ceres/problem.h>
#include <ceres/solver.h>

namespace {
typedef bsplines::NsecTimePolicy::duration_t spline_duration_t;
// The buffer should be larger than the difference between the initial camera delay and the true camera delay.
// The larger the buffer, the more memory the Jacobians will take.
spline_duration_t buffer = bsplines::NsecTimePolicy::getOne() * 0.25;
// Note kalibr timeoffset-padding is 3e-2 s by default.
double initialCameraDelay = 0.05;
double simulatedCameraDelay = -0.1;

double sigmaz = 1.0;
double kGravityMag = 9.80665;
bool kinit_with_linear_interp = true; // linear interpolation for initialization will take less time than rigorous initialization with regularization.
constexpr int MySplineOrder = 6;
constexpr int MyBiasSplineOrder = 4;

typedef bsplines::EuclideanBSpline<MySplineOrder, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::SO3BSpline<MySplineOrder, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef bsplines::EuclideanBSpline<MyBiasSplineOrder, 6, bsplines::NsecTimePolicy>::TYPE
    TestSplineBias;

using ReprojectionT = bsplines::ceres::ReprojectionFactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using HPReprojectionT = bsplines::ceres::HPReprojectionFactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using AccelT = bsplines::ceres::AccelFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using AccelConstBiasT = bsplines::ceres::AccelConstBiasFactor<
    TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
    TestSplineSO3::scalar_t>;
using GyroT = bsplines::ceres::GyroFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroConstBiasT = bsplines::ceres::GyroConstBiasFactor<
    TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
    TestSplineSO3::scalar_t>;
using ImuBiasT = bsplines::ceres::ImuBiasFactor<TestSplineBias::SplineOrder, TestSplineBias::TimePolicy,
                          TestSplineBias::scalar_t>;

ceres::Solver::Summary optimize(ceres::Problem &problem, 
    ceres::LinearSolverType solver_type,
    ::ceres::ParameterBlockOrdering *ordering) {
  ceres::Solver::Options options;
  options.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
  options.linear_solver_type = solver_type;
  options.linear_solver_ordering.reset(ordering);
  unsigned int nthreads = std::thread::hardware_concurrency();
  options.num_threads = nthreads > 1 ? nthreads - 1 : 1;
  options.max_num_iterations = 50;

  ceres::Solver::Summary summary;
  Solve(options, &problem, &summary);
  std::cout << summary.FullReport() << std::endl;

  return summary;
}

void checkReprojectionFactorJacobians(std::vector<double*> vec, ReprojectionT* RT, int totalvertices,int addedBlockR,int addedBlockT){
  Eigen::Vector2d residual;
  Eigen::Vector2d residualNumeric;
  std::vector<
      Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>>
      jacsR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>>
      jacsT(addedBlockT);
  Eigen::Matrix<double, 2, 1> jacsTi;
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacPointW;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> jacExtrinsic;
  std::vector<double *> jacPointers(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointers[i] = jacsR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR + addedBlockT; ++i) {
    jacPointers[i] = jacsT[i - addedBlockR].data();
  }
  jacPointers[addedBlockR + addedBlockT] = jacsTi.data();
  jacPointers[addedBlockR + addedBlockT + 1] = jacPointW.data();
  jacPointers[addedBlockR + addedBlockT + 2] = jacExtrinsic.data();
  std::vector<
      Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>>
      jacsNumericR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>>
      jacsNumericT(addedBlockT);
  Eigen::Matrix<double ,2, 1> jacsNumericTi;
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> jacNumericPointW;
  Eigen::Matrix<double, 2, 7, Eigen::RowMajor> jacNumericExtrinsic;
  std::vector<double *> jacPointersNumeric(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointersNumeric[i] = jacsNumericR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR+addedBlockT; ++i) {
    jacPointersNumeric[i] = jacsNumericT[i - addedBlockR].data();
  }
  jacPointersNumeric[addedBlockR + addedBlockT] = jacsNumericTi.data();
  jacPointersNumeric[addedBlockR + addedBlockT + 1] = jacNumericPointW.data();
  jacPointersNumeric[addedBlockR + addedBlockT + 2] = jacNumericExtrinsic.data();
  RT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  RT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());

  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cerr << "Warn: different residual: " << residual.transpose() << ", numeric: " << residualNumeric.transpose() << ".\n";
  }
  for (int i = 0; i < addedBlockR; i++) {
    Eigen::Matrix<double, 2, 4> jacDiff = jacsR[i] - jacsNumericR[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericR[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "rot jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << RT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsR[i] << "\nnumeric:\n"
                << jacsNumericR[i] << "\n";
    }
  }
  for (int i = 0; i < addedBlockT; i++) {
    Eigen::Matrix<double, 2, 3> jacDiff = jacsT[i] - jacsNumericT[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericT[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "trans jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << RT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsT[i] << "\nnumeric:\n"
                << jacsNumericT[i] << "\n";
    }
  }
  Eigen::Matrix<double, 2, 1> jacDiff = jacsTi - jacsNumericTi;
  double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
  double maxval = jacsNumericTi.lpNorm<Eigen::Infinity>();
  if ((maxval > 1 && maxdiffval > 1e-1 * maxval) || (maxval < 1 && maxdiffval > 5e-2)) {
    std::cout << "time delay jac, meas: " << RT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsTi.transpose() << "\nnumeric:\n"
                << jacsNumericTi.transpose() << "\n";
  }
  Eigen::Matrix<double, 2, 3> jDiff = jacPointW - jacNumericPointW;
  maxdiffval = jDiff.lpNorm<Eigen::Infinity>();
  maxval = jacNumericPointW.lpNorm<Eigen::Infinity>();
  if ((maxval > 1 && maxdiffval > 5e-2 * maxval) || (maxval < 1 && maxdiffval > 5e-2)) {
    std::cout << "point w jac, meas: " << RT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacPointW << "\nnumeric:\n"
                << jacNumericPointW << "\n";
  }
  Eigen::Matrix<double, 2, 7> jExtrinsicDiff = jacExtrinsic - jacNumericExtrinsic;
  maxdiffval = jExtrinsicDiff.lpNorm<Eigen::Infinity>();
  maxval = jacNumericExtrinsic.lpNorm<Eigen::Infinity>();
  if ((maxval > 1 && maxdiffval > 5e-2 * maxval) || (maxval < 1 && maxdiffval > 5e-2)) {
    std::cout << "extrinsic jac, meas: " << RT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacExtrinsic << "\nnumeric:\n"
                << jacNumericExtrinsic << "\n";
  }
}

void checkAccelFactorJacobians(std::vector<double*> vec, AccelT* AT, int totalvertices,int addedBlockR,int addedBlockT, int addedBlockBias) {
  Eigen::Vector3d residual;
  Eigen::Vector3d residualNumeric;
  std::vector<
      Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
      jacsR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
      jacsT(addedBlockT);
  std::vector<
      Eigen::Matrix<double, 3, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 6, Eigen::RowMajor>>>
      jacsBias(addedBlockBias);
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacGravity;
  std::vector<double *> jacPointers(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointers[i] = jacsR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR + addedBlockT; ++i) {
    jacPointers[i] = jacsT[i - addedBlockR].data();
  }
  for (int i = addedBlockR + addedBlockT; i < totalvertices - 1; ++i) {
    jacPointers[i] = jacsBias[i - addedBlockR - addedBlockT].data();
  }
  jacPointers[totalvertices - 1] = jacGravity.data();

  std::vector<
      Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
      jacsNumericR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>>
      jacsNumericT(addedBlockT);
  std::vector<
      Eigen::Matrix<double, 3, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 6, Eigen::RowMajor>>>
      jacsNumericBias(addedBlockBias);
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> jacNumericGravity;
  std::vector<double *> jacPointersNumeric(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointersNumeric[i] = jacsNumericR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR+addedBlockT; ++i) {
    jacPointersNumeric[i] = jacsNumericT[i - addedBlockR].data();
  }
  for (int i = addedBlockR + addedBlockT; i < totalvertices - 1; ++i) {
    jacPointersNumeric[i] = jacsNumericBias[i - addedBlockR - addedBlockT].data();
  }
  jacPointersNumeric[totalvertices - 1] = jacNumericGravity.data();
  AT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  AT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());
  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cerr << "Warn: accel factor different residual: " << residual.transpose() << ", numeric: " << residualNumeric.transpose() << ".\n";
  }
  for (int i = 0; i < addedBlockR; i++) {
    Eigen::Matrix<double, 3, 4> jacDiff = jacsR[i] - jacsNumericR[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericR[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "accel factor rot jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << AT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsR[i] << "\nnumeric:\n"
                << jacsNumericR[i] << "\n";
    }
  }
  for (int i = 0; i < addedBlockT; ++i) {
    Eigen::Matrix<double, 3, 3> jacDiff = jacsT[i] - jacsNumericT[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericT[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "accel factor trans jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << AT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsT[i] << "\nnumeric:\n"
                << jacsNumericT[i] << "\n";
    } 
  }
  for (int i = 0; i < addedBlockBias; ++i) {
    Eigen::Matrix<double, 3, 6> jacDiff = jacsBias[i] - jacsNumericBias[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericBias[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "accel factor bias jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << AT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsBias[i] << "\nnumeric:\n"
                << jacsNumericBias[i] << "\n";
    }
  }
  Eigen::Matrix<double, 3, 3> jacDiff = jacGravity - jacNumericGravity;
  double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
  double maxval = jacNumericGravity.lpNorm<Eigen::Infinity>();
  if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
    std::cout << "accel factor gravity jac, jac diff norm: " << maxdiffval
                << ", meas: " << AT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacGravity << "\nnumeric:\n"
                << jacNumericGravity << "\n";
  }
}

void checkGyroFactorJacobians(std::vector<double*> vec, GyroT* GT, int totalvertices,int addedBlockR, int addedBlockBias) {
  Eigen::Vector3d residual;
  Eigen::Vector3d residualNumeric;
  std::vector<
      Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
      jacsR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 3, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 6, Eigen::RowMajor>>>
      jacsBias(addedBlockBias);
  std::vector<double *> jacPointers(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointers[i] = jacsR[i].data();
  }
  for (int i = addedBlockR; i < totalvertices; ++i) {
    jacPointers[i] = jacsBias[i - addedBlockR].data();
  }
  std::vector<
      Eigen::Matrix<double, 3, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>>
      jacsNumericR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 3, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, 6, Eigen::RowMajor>>>
      jacsNumericBias(addedBlockBias);
  std::vector<double *> jacPointersNumeric(totalvertices);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointersNumeric[i] = jacsNumericR[i].data();
  }
  for (int i = addedBlockR; i < totalvertices; ++i) {
    jacPointersNumeric[i] = jacsNumericBias[i - addedBlockR].data();
  }
  GT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  GT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());
  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cerr << "Warn: gyro factor different residual: " << residual.transpose() << ", numeric: " << residualNumeric.transpose() << ".\n";
  }
  for (int i = 0; i < addedBlockR; i++) {
    Eigen::Matrix<double, 3, 4> jacDiff = jacsR[i] - jacsNumericR[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericR[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "gyro factor rot jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << GT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsR[i] << "\nnumeric:\n"
                << jacsNumericR[i] << "\n";
    }
  }
  for (int i = 0; i < addedBlockBias; ++i) {
    Eigen::Matrix<double, 3, 6> jacDiff = jacsBias[i] - jacsNumericBias[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumericBias[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "gyro factor bias jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << GT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacsBias[i] << "\nnumeric:\n"
                << jacsNumericBias[i] << "\n";
    }
  }
}

void checkRelativeBiasFactorJacobians(std::vector<double*> vec, ImuBiasT* BT, int totalvertices) {
  Eigen::Matrix<double, 6, 1> residual;
  Eigen::Matrix<double, 6, 1> residualNumeric;
  std::vector<
      Eigen::Matrix<double, 6, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>>>
      jacs(totalvertices);
  std::vector<double *> jacPointers(totalvertices);
  for (int i = 0; i < totalvertices; ++i) {
    jacPointers[i] = jacs[i].data();
  }
  std::vector<
      Eigen::Matrix<double, 6, 6, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>>>
      jacsNumeric(totalvertices);
  std::vector<double *> jacPointersNumeric(totalvertices);
  for (int i = 0; i < totalvertices; ++i) {
    jacPointersNumeric[i] = jacsNumeric[i].data();
  }

  BT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  BT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());
  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cerr << "Warn: relative bias factor different residual: " << residual.transpose() << ", numeric: " << residualNumeric.transpose() << ".\n";
  }
  for (int i = 0; i < totalvertices; i++) {
    Eigen::Matrix<double, 6, 6> jacDiff = jacs[i] - jacsNumeric[i];
    double maxdiffval = jacDiff.lpNorm<Eigen::Infinity>();
    double maxval = jacsNumeric[i].lpNorm<Eigen::Infinity>();
    if ((maxval > 1 && maxdiffval > 1e-2 * maxval) || (maxval < 1 && maxdiffval > 1e-2)) {
      std::cout << "relative bias factor jac " << i << ", jac diff norm: " << maxdiffval
                << ", meas: " << BT->measurement().transpose() << ", res: " << residual.transpose() << ".\nanalytic:\n"
                << jacs[i] << "\nnumeric:\n"
                << jacsNumeric[i] << "\n";
    }
  }
}

std::pair<ReprojectionT *, std::vector<double *>> addReprojectionFactor(
    ceres::Problem &problem, TestSplineSO3 &splineR, TestSpline &splineT,
    double &sensorDelayBlock, Eigen::Vector3d &lmkBlock, 
    ::ceres::Manifold* rotationManifold, 
    ::ceres::Manifold* poseManifold, 
    ::ceres::LossFunction *lossFunction,
    Eigen::Matrix<double, 8, 1> intrinsics, int distortionModel, 
    Eigen::Matrix<double, 7, 1> &T_CB, spline_time_t measurementTime,
    const Eigen::Vector2d &mz, double sigmaz) {
  ReprojectionT *RT(new ReprojectionT(measurementTime, mz, sigmaz, intrinsics, distortionModel,
                                      splineR, splineT, rotationManifold, poseManifold));

  auto resb = splineR.clampTime(measurementTime - buffer);
  spline_time_t beginTimeR = resb.first;
  auto rese = splineR.clampTime(measurementTime + buffer);
  spline_time_t endTimeR = rese.first;

  auto restb = splineT.clampTime(measurementTime - buffer);
  spline_time_t beginTimeT = restb.first;
  auto reste = splineT.clampTime(measurementTime + buffer);
  spline_time_t endTimeT = reste.first;

  std::vector<double *> vec;
  int addedBlockR = 0;
  int totalvertices = 0;
  std::pair<TestSplineSO3::SegmentConstIterator, TestSplineSO3::SegmentConstIterator> rangeR =
      splineR.getRelevantControlVertexPointers(beginTimeR, endTimeR, vec);
  for (auto it = rangeR.first; it != rangeR.second; ++it) {
    RT->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }

  int addedBlockT = 0;
  std::pair<TestSpline::SegmentConstIterator, TestSpline::SegmentConstIterator> rangeT =
      splineT.getRelevantControlVertexPointers(beginTimeT, endTimeT, vec);
  for (auto it = rangeT.first; it != rangeT.second; ++it) {
    RT->AddParameterBlock(3);
    addedBlockT++;
    totalvertices++;
  }
  RT->setControlVertexRange(rangeR, rangeT);
  vec.emplace_back(&sensorDelayBlock);
  RT->AddParameterBlock(1);
  totalvertices++;
  vec.emplace_back(lmkBlock.data());
  RT->AddParameterBlock(3);
  totalvertices++;
  vec.emplace_back(T_CB.data());
  RT->AddParameterBlock(7);
  totalvertices++;

  RT->SetNumResiduals(2);
  problem.AddResidualBlock(RT, lossFunction, vec);
  checkReprojectionFactorJacobians(vec, RT, totalvertices, addedBlockR, addedBlockT);
  return std::make_pair(RT, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, TestSplineBias &splineB,
                    Eigen::Matrix<double, 4, 1> imuNoiseSigmas, spline_time_t measurementTime,
                    const Eigen::Vector3d &ma, Eigen::Vector3d &unitgravity,
                    ::ceres::Manifold *rotmanifold,
                    ::ceres::LossFunction *lossFunction) {
  AccelT *AT(new AccelT(measurementTime, ma,imuNoiseSigmas, splineR, splineT, splineB, rotmanifold, kGravityMag));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));

  AT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItT,tiT,
                            firstRelevantControlVertexItB,tiB,
                            splineR.getSplineOrder() + splineT.getSplineOrder() + splineB.getSplineOrder() + 1);
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedRotBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(4);
    ++addedRotBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");

  TestSpline::SegmentIterator endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (TestSpline::SegmentIterator it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(3);
    addedBlockT++;
  }

  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineT.getSplineOrder(),
               "unequal order blocks T");

  TestSplineBias::SegmentIterator endB = tiB;
  endB++;
  int addedBlockBias = 0;
  for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != endB; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(6);
    ++addedBlockBias;
  }
  if (addedBlockBias != splineB.getSplineOrder()) {
    std::cerr << "unequal order block bias " << std::endl;
  }
  vec.emplace_back(unitgravity.data());
  AT->AddParameterBlock(3);

  AT->SetNumResiduals(3);
  problem.AddResidualBlock(AT, lossFunction, vec);
  checkAccelFactorJacobians(vec, AT, addedRotBlocks + addedBlockT + addedBlockBias + 1, addedRotBlocks, addedBlockT, addedBlockBias);
  return std::make_pair(AT, vec);
}


std::pair<AccelConstBiasT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, Eigen::Matrix<double, 6, 1> &babg,
                    Eigen::Matrix<double, 4, 1> imuNoiseSigmas, spline_time_t measurementTime,
                    const Eigen::Vector3d &ma, Eigen::Vector3d &unitgravity,
                    ::ceres::Manifold *rotmanifold,
                    ::ceres::LossFunction *lossFunction) {
  AccelConstBiasT *AT(new AccelConstBiasT(measurementTime, ma,imuNoiseSigmas, splineR, splineT, rotmanifold, kGravityMag));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));

  AT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItT,tiT,
                            splineR.getSplineOrder() + splineT.getSplineOrder() + 2);
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedRotBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(4);
    ++addedRotBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");

  TestSpline::SegmentIterator endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (TestSpline::SegmentIterator it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(3);
    addedBlockT++;
  }
  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineT.getSplineOrder(),
               "unequal order blocks T");
  vec.emplace_back(babg.data());
  AT->AddParameterBlock(6);
 
  vec.emplace_back(unitgravity.data());
  AT->AddParameterBlock(3);

  AT->SetNumResiduals(3);
  problem.AddResidualBlock(AT, lossFunction, vec);
  return std::make_pair(AT, vec);
}

std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,  TestSplineBias &splineB,
                    Eigen::Matrix<double, 4, 1> imuNoiseSigmas,
                    spline_time_t measurementTime,
                    const Eigen::Vector3d &mw, ::ceres::Manifold *rotmanifold,
                    ::ceres::LossFunction *lossFunction) {
  GyroT *GT(new GyroT(measurementTime, mw,imuNoiseSigmas, splineR, splineB, rotmanifold));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));

  GT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItB,tiB,
                            splineR.getSplineOrder() + splineB.getSplineOrder());
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedRotBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(4);
    ++addedRotBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");
  TestSplineBias::SegmentIterator endB = tiB;
  ++endB;
  int addedBiasBlocks = 0;
  for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != endB; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(6);
    ++addedBiasBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBiasBlocks, splineB.getSplineOrder(),
               "unequal order blocks bias");
  GT->SetNumResiduals(3);
  problem.AddResidualBlock(GT, lossFunction, vec);
  checkGyroFactorJacobians(vec, GT, addedRotBlocks + addedBiasBlocks, addedRotBlocks, addedBiasBlocks);
  return std::make_pair(GT, vec);
}

std::pair<GyroConstBiasT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR, Eigen::Matrix<double, 6, 1> &babg,
                    Eigen::Matrix<double, 4, 1> imuNoiseSigmas,
                    spline_time_t measurementTime,
                    const Eigen::Vector3d &mw, ::ceres::Manifold *rotmanifold,
                    ::ceres::LossFunction *lossFunction) {
  GyroConstBiasT *GT(new GyroConstBiasT(measurementTime, mw,imuNoiseSigmas, splineR, rotmanifold));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

  GT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            splineR.getSplineOrder() + 1);
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedRotBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(4);
    ++addedRotBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedRotBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");

  vec.emplace_back(babg.data());
  GT->AddParameterBlock(6);

  GT->SetNumResiduals(3);
  problem.AddResidualBlock(GT, lossFunction, vec);
  return std::make_pair(GT, vec);
}

std::pair<ImuBiasT *, std::vector<double *>>
addImuBiasMeasurement(ceres::Problem &problem, TestSplineBias &splineB,Eigen::Matrix<double, 4, 1> imuNoiseSigmas,
                      spline_time_t bkm1time, spline_time_t bktime) {
  ImuBiasT *IT(new ImuBiasT(bkm1time, bktime, imuNoiseSigmas, splineB));

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(bkm1time);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));

  TestSplineBias::SegmentIterator tiBk =
      splineB.getSegmentIterator(bktime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItBk(
      splineB.getFirstRelevantSegmentByLast(tiBk));

  std::vector<double *> vec;
  vec.reserve(TestSplineBias::SplineOrder * 2);
  // we need to check the overlap between the two set of control points, and merge them if needed.
  int gap = std::distance(tiB, firstRelevantControlVertexItBk);
  int addedBlocks = 0;
  if (gap <= 0) {  // overlaps
    int secondBlockArrayStartId = std::distance(firstRelevantControlVertexItB, firstRelevantControlVertexItBk);
    IT->setControlVertexRange(firstRelevantControlVertexItB, tiB, firstRelevantControlVertexItBk, tiBk, secondBlockArrayStartId);
    TestSplineBias::SegmentIterator end = tiBk;
    ++end;
    for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != end; ++it) {
      vec.emplace_back(it->getControlVertex().data());
      IT->AddParameterBlock(6);
      ++addedBlocks;
    }
    SM_ASSERT_GT(std::runtime_error, addedBlocks, splineB.getSplineOrder(),
                "Strange bias blocks. added blocks: " << addedBlocks << ", spline order: " << splineB.getSplineOrder());
  } else { // no overlap
    int secondBlockArrayStartId = std::distance(firstRelevantControlVertexItB, tiB) + 1;
    IT->setControlVertexRange(firstRelevantControlVertexItB, tiB, firstRelevantControlVertexItBk, tiBk, secondBlockArrayStartId);

    TestSplineBias::SegmentIterator end = tiB;
    ++end;
    for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != end; ++it) {
      vec.emplace_back(it->getControlVertex().data());
      IT->AddParameterBlock(6);
      ++addedBlocks;
    }
    end = tiBk;
    ++end;
    for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItBk; it != end; ++it) {
      vec.emplace_back(it->getControlVertex().data());
      IT->AddParameterBlock(6);
      ++addedBlocks;
    }
    SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineB.getSplineOrder() * 2,
                "Strange bias blocks. added blocks: " << addedBlocks << ", spline order: " << splineB.getSplineOrder());
  }

  IT->SetNumResiduals(6);
  problem.AddResidualBlock(IT, NULL, vec);
  checkRelativeBiasFactorJacobians(vec, IT, addedBlocks);
  return std::make_pair(IT, vec);
}

} // namespace

void loadData(const std::string &vimapFolder,
              std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> &t) {
  vmap->loadVimapFromFolder(vimapFolder);
  vmap->check();

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    t.push_back(vmap->vertices()[i].time_ns);
  }
}

void getInitialNoisyPoses(std::shared_ptr<vio::VimapContainer> vmap,
    std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &qlist,
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &rlist, double rotnoisesigma, double transnoisesigma) {
  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, rotnoisesigma);
  std::normal_distribution<double> trans_distribution(0, transnoisesigma);
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    Eigen::Matrix<double, 3, 1> delta;
    TestSplineSO3::point_t q = vmap->vertices()[i].q_WS_.coeffs();
    for (int j = 0; j < 3; ++j) {
      delta[j] = rot_distribution(generator);
    }
    Eigen::Matrix<double, 4, 1> qplus;
    qplus = hamilton::qplus(hamilton::axisAngle2quat(delta), q);
    qplus.normalize();
    qlist.emplace_back(qplus);
  }

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    TestSpline::point_t t = vmap->vertices()[i].p_WS_;
    for (int j = 0; j < 3; ++j) {
      t[j] += trans_distribution(generator);
    }
    rlist.emplace_back(t);
  }
}

void initUniformSpline(const std::vector<time_t> &t,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &qlist,
  const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &rlist, spline_duration_t spline_padding, int numberOfSegments, TestSplineSO3 &splineR, TestSpline &splineT) {
  time_t min_time = t[0] - spline_padding;
  time_t max_time = t[t.size() - 1] + spline_padding;
  std::cout << "Initializing uniform B splines..." << std::endl;
  auto tic = std::chrono::high_resolution_clock::now();
  if (kinit_with_linear_interp) {
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        splineR, min_time, max_time, t, qlist, numberOfSegments);
    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        splineT, min_time, max_time, t, rlist, numberOfSegments);
  } else {
    const double lambda = 0.01;
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR, min_time, max_time, t, qlist, numberOfSegments, lambda);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT, min_time, max_time, t, rlist, numberOfSegments, lambda);
  }
  auto toc = std::chrono::high_resolution_clock::now();
  std::cout << "B spline initialization took "
            << std::chrono::duration_cast<std::chrono::milliseconds>(toc - tic).count() << " ms." << std::endl;
}

void initNonUniformSpline(const std::vector<time_t> &vertextimes,std::vector<time_t> starttoendValidKnots,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &qlist,
    const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &rlist, TestSplineSO3 &splineR, TestSpline &splineT) {
    for (size_t i = 1; i < starttoendValidKnots.size(); ++i) {
      CHECK_LT(starttoendValidKnots[i - 1], starttoendValidKnots[i]);
    }
    bsplines::DeltaFreeKnotGenerator<TestSplineSO3::TimePolicy> knotGeneratorR(MySplineOrder, starttoendValidKnots);
    bsplines::DeltaFreeKnotGenerator<TestSpline::TimePolicy> knotGeneratorT(MySplineOrder, starttoendValidKnots);
    std::cout << "Initializing nonuniform B splines..." << std::endl;
    auto tic = std::chrono::high_resolution_clock::now();
    if (kinit_with_linear_interp) {
      bsplines::BSplineFitter<TestSplineSO3>::initSplineWithInterpolation(
          splineR, knotGeneratorR, vertextimes, qlist);
      bsplines::BSplineFitter<TestSpline>::initSplineWithInterpolation(
          splineT, knotGeneratorT, vertextimes, rlist);
    } else {
      const double lambda = 0.01;
      bsplines::BSplineFitter<TestSplineSO3>::initSpline(
          splineR, knotGeneratorR, vertextimes, qlist, lambda);
      bsplines::BSplineFitter<TestSpline>::initSpline(
          splineT, knotGeneratorT, vertextimes, rlist, lambda);
    }
    auto toc = std::chrono::high_resolution_clock::now();
    std::cout << "B spline initialization took "
                << std::chrono::duration_cast<std::chrono::milliseconds>(toc - tic).count() << " ms." << std::endl;
    std::cout<<"Number of nonuniform knots " << starttoendValidKnots.size() <<std::endl;
}

void addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, ceres::Manifold *rotmanifold,
                         TestSpline &splineT, bool fixed) {
  int count = 0;
  for (auto iter = splineR.getControlVertexBegin(); iter != splineR.getControlVertexEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, rotmanifold);
    if (fixed)
      problem.SetParameterBlockConstant(iter->getControlVertex().data());
  }
  for (auto iter = splineT.getControlVertexBegin(); iter != splineT.getControlVertexEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
    if (fixed)
      problem.SetParameterBlockConstant(iter->getControlVertex().data());
  }
}

void addParameterBlockOrdering(TestSplineSO3 &splineR, TestSpline &splineT, 
    int rotGroup, int transGroup, ::ceres::ParameterBlockOrdering *ordering) {
  for (auto iter = splineR.getControlVertexBegin(); iter != splineR.getControlVertexEnd();
       iter++) {
    ordering->AddElementToGroup(iter->getControlVertex().data(), rotGroup);
  }
  for (auto iter = splineT.getControlVertexBegin(); iter != splineT.getControlVertexEnd();
       iter++) {
    ordering->AddElementToGroup(iter->getControlVertex().data(), transGroup);
  }  
}

void addBiasSplineBlocks(::ceres::Problem &problem, TestSplineBias &spline, bool fixed) {
  for (auto iter = spline.getControlVertexBegin(); iter != spline.getControlVertexEnd(); ++iter) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 6);
    if (fixed)
      problem.SetParameterBlockConstant(iter->getControlVertex().data());
  }
}

void addParameterBlockOrdering(TestSplineBias &spline, int biasGroup, ::ceres::ParameterBlockOrdering *ordering) {
  for (auto iter = spline.getControlVertexBegin(); iter != spline.getControlVertexEnd(); ++iter) {
    ordering->AddElementToGroup(iter->getControlVertex().data(), biasGroup);
  }
}

void addSensorDelayBlock(ceres::Problem &problem, double &sensorDelayBlock, bool fixed) {
  problem.AddParameterBlock(&sensorDelayBlock, 1);
  if (fixed)
    problem.SetParameterBlockConstant(&sensorDelayBlock);
}

void addParameterBlockOrdering(double &sensorDelayBlock, int delayGroup, ::ceres::ParameterBlockOrdering *ordering) {
  ordering->AddElementToGroup(&sensorDelayBlock, delayGroup);
}

void addCameraExtrinsicParams(ceres::Problem &problem, Eigen::Matrix<double, 7, 1> &T_CB_left,
                              Eigen::Matrix<double, 7, 1> &T_CB_right, 
                              ::ceres::Manifold *poseManifold,
                              bool fixed) {
  problem.AddParameterBlock(T_CB_left.data(), 7, poseManifold);
  problem.AddParameterBlock(T_CB_right.data(), 7, poseManifold);
  if (fixed) {
    problem.SetParameterBlockConstant(T_CB_left.data());
    problem.SetParameterBlockConstant(T_CB_right.data());
  }
}

void addParameterBlockOrdering(Eigen::Matrix<double, 6, 1> &babg, int groupId,
                                ::ceres::ParameterBlockOrdering *ordering) {
  ordering->AddElementToGroup(babg.data(), groupId);
}

void addParameterBlockOrdering(Eigen::Matrix<double, 7, 1> &T_CB_left, Eigen::Matrix<double, 7, 1> &T_CB_right, 
    int extrinsicGroup, ::ceres::ParameterBlockOrdering *ordering) {
  ordering->AddElementToGroup(T_CB_left.data(), extrinsicGroup);
  ordering->AddElementToGroup(T_CB_right.data(), extrinsicGroup);
}

void purturbCameraExtrinsicParams(Eigen::Matrix<double, 7, 1> &T_CB_left, Eigen::Matrix<double, 7, 1> &T_CB_right, 
    double trans_sigma, double rot_sigma) {
  T_CB_left.head<3>() += Eigen::Vector3d::Random() * trans_sigma;
  Eigen::Vector3d dq = Eigen::Vector3d::Random() * rot_sigma;
  T_CB_left.tail<4>() = (sophus::expAndTheta(dq) * Eigen::Quaterniond(T_CB_left.tail<4>())).coeffs();
  T_CB_right.head<3>() += Eigen::Vector3d::Random() * trans_sigma;
  Eigen::Vector3d dq2 = Eigen::Vector3d::Random() * rot_sigma;
  T_CB_right.tail<4>() = (sophus::expAndTheta(dq2) * Eigen::Quaterniond(T_CB_right.tail<4>())).coeffs();
}

void addLandmarkBlocks(ceres::Problem &problem, const std::vector<std::shared_ptr<Eigen::Vector3d>> &landmarkBlocks, bool fixed) {
  for (auto lm : landmarkBlocks) {
    problem.AddParameterBlock(lm->data(), 3);
  }
  if (fixed) {
    for (auto lm : landmarkBlocks) {
      problem.SetParameterBlockConstant(lm->data());
    }
  }
}

void addParameterBlockOrdering(const std::vector<std::shared_ptr<Eigen::Vector3d>> &landmarkBlocks, 
    int landmarkGroup, ::ceres::ParameterBlockOrdering *ordering) {
  for (auto lm : landmarkBlocks) {
    ordering->AddElementToGroup(lm->data(), landmarkGroup);
  }
}

void addCameraObservations(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> vertextimes,ceres::Problem &problem,
                            TestSplineSO3 &splineR, TestSpline &splineT, double &sensorDelayBlock, double simulatedCameraDelay,
                            ::ceres::Manifold *rotationManifold, ::ceres::Manifold *poseManifold, ::ceres::LossFunction *lossFunction, 
                            std::vector<std::shared_ptr<Eigen::Vector3d>>& landmarkParamBlocks,Eigen::Matrix<double, 8, 1> intrinsics_left,
                            Eigen::Matrix<double,8,1> intrinsics_right, int distortionModel, Eigen::Matrix<double, 7, 1> &T_CB_left,
                            Eigen::Matrix<double, 7, 1> &T_CB_right, double sigmaz) {
    spline_duration_t onesec = TestSpline::TimePolicy::getOne();
    spline_time_t sensorDelayNs = simulatedCameraDelay * onesec;

    //construct a map from landmark_index to the index of the landmarks array
    std::unordered_map<int,int> landmarkIdMap;
    for(size_t i = 0; i < vmap->landmarks().size(); i++){
        landmarkIdMap[vmap->landmarks()[i].landmark_index] = i;
        CHECK_EQ(vmap->landmarks()[i].landmark_index, i) << "Uncommon landmark index.";
    }
    int dupObs = 0;
    int uniqueObs = 0;
    std::ofstream out0("reprojection_residuals0.txt", std::ios::out);
    std::ofstream out1("reprojection_residuals1.txt", std::ios::out);
    for (size_t i = 0; i < vmap->validKeypoints().size(); ++i) {
      // i enumerates the frames of the left camera in the mono case, 
      // i enumerates the frames of the left and the right camera in the stereo case.
      spline_time_t measurementTime = vertextimes[i/vmap->numberCameras()];
      measurementTime -= sensorDelayNs;
      if (measurementTime <= splineR.getMinTime() || measurementTime >= splineR.getMaxTime())
        continue;
      std::unordered_set<int> leftCamLandmarkIds;
      std::unordered_set<int> rightCamLandmarkIds;
      for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
        Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
        size_t lmid = vmap->validKeypoints()[i].corner_ids[j];
        if(vmap->validKeypoints()[i].cam_id == 0){
            auto res = leftCamLandmarkIds.insert(lmid);
            if (!res.second) {
                // std::cout << "Landmark " << lmid << " has been observed multiple times in the left frame of the vertex "
                // << i / vmap->numberCameras() << std::endl;
                dupObs++;
                continue;
            }
        } else {
            auto res = rightCamLandmarkIds.insert(lmid);
            if (!res.second) {
                // std::cout << "Landmark " << lmid << " has been observed multiple times in the right frame of the vertex "
                // << i / vmap->numberCameras() << std::endl;
                dupObs++;
                continue;
            }
        }

        auto iter = landmarkIdMap.find(lmid);
        if(iter == landmarkIdMap.end())
          std::cout<<"Can't find landmark " << lmid << "!" <<std::endl;
        int k = iter->second;
        CHECK_EQ(k, lmid);
        if(vmap->validKeypoints()[i].cam_id == 0){
            std::pair<ReprojectionT *, std::vector<double *>> res =
                addReprojectionFactor(problem, splineR, splineT, sensorDelayBlock,
                                      *landmarkParamBlocks[k], rotationManifold, poseManifold, lossFunction, 
                                      intrinsics_left, distortionModel, T_CB_left, measurementTime,
                                      mz, sigmaz);
            uniqueObs++;
            Eigen::Vector2d residual;
            res.first->Evaluate(res.second.data(), residual.data(), NULL);
            residual = res.first->unwhitenError(residual);
            out0 << i << " " << j << " " << measurementTime << " " << residual.transpose() << " " << mz.transpose() << std::endl;
        } else {
            std::pair<ReprojectionT *, std::vector<double *>> res =
                addReprojectionFactor(problem, splineR, splineT, sensorDelayBlock,
                                      *landmarkParamBlocks[k], rotationManifold, poseManifold, lossFunction, 
                                      intrinsics_right, distortionModel, T_CB_right, measurementTime,
                                      mz, sigmaz);
            uniqueObs++;
            Eigen::Vector2d residual;
            res.first->Evaluate(res.second.data(), residual.data(), NULL);
            residual = res.first->unwhitenError(residual);
            out1 << i << " " << j << " " << measurementTime << " " << residual.transpose() << " " << mz.transpose() << std::endl;
        }
      }
    }
    out0.close();
    out1.close();
    std::cout << "Discard " << dupObs << " duplicate observations, keep "
              << uniqueObs << " unique observations." << std::endl;
}

void addAccelFactors(std::shared_ptr<vio::VimapContainer> vmap,
                     const std::vector<spline_time_t> &imutimes,
                     ceres::Problem &problem,TestSplineSO3 &splineR, TestSpline &splineT,TestSplineBias &splineB,
                     Eigen::Matrix<double,4,1> imuNoiseSigmas, 
                     Eigen::Vector3d &unitgravity,
                     ::ceres::Manifold *rotmanifold,
                     ::ceres::LossFunction *lossFunction){
    time_t min_time = std::max(splineR.getMinTime(), splineB.getMinTime());
    time_t max_time = std::min(splineR.getMaxTime(), splineB.getMaxTime());

    std::ofstream out("accel_residuals.txt", std::ios::out);
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imutimes[i];
      if (measurementTime <= min_time || measurementTime >= max_time) {
        continue;
      }
      std::pair<AccelT *, std::vector<double *>> res =
          addAccelMeasurement(problem, splineR, splineT,splineB, imuNoiseSigmas,measurementTime, 
                              vmap->imuData()[i].a_, unitgravity,
                              rotmanifold, lossFunction);
      Eigen::Vector3d residual;
      res.first->Evaluate(res.second.data(), residual.data(), NULL);
      residual = res.first->unwhitenError(residual);
      out << measurementTime << " " << residual.transpose() << " " << vmap->imuData()[i].a_.transpose() << std::endl;
    }
    out.close();
}

void addAccelFactors(std::shared_ptr<vio::VimapContainer> vmap,
                     const std::vector<spline_time_t> &imutimes,
                     ceres::Problem &problem,TestSplineSO3 &splineR, TestSpline &splineT,
                     Eigen::Matrix<double, 6, 1> &babg,
                     Eigen::Matrix<double,4,1> imuNoiseSigmas, 
                     Eigen::Vector3d &unitgravity,
                     ::ceres::Manifold *rotmanifold,
                     ::ceres::LossFunction *lossFunction){
    time_t min_time = splineR.getMinTime();
    time_t max_time = splineR.getMaxTime();

    std::ofstream out("accel_residuals.txt", std::ios::out);
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imutimes[i];
      if (measurementTime <= min_time || measurementTime >= max_time) {
        continue;
      }
      std::pair<AccelConstBiasT *, std::vector<double *>> res =
          addAccelMeasurement(problem, splineR, splineT, babg, imuNoiseSigmas,measurementTime, 
                              vmap->imuData()[i].a_, unitgravity,
                              rotmanifold, lossFunction);
      Eigen::Vector3d residual;
      res.first->Evaluate(res.second.data(), residual.data(), NULL);
      residual = res.first->unwhitenError(residual);
      out << measurementTime << " " << residual.transpose() << " " << vmap->imuData()[i].a_.transpose() << std::endl;
    }
    out.close();
}


void addGyroFactors(std::shared_ptr<vio::VimapContainer> vmap,
                    const std::vector<spline_time_t> &imutimes,
                     ceres::Problem &problem,TestSplineSO3 &splineR,TestSplineBias &splineB,
                     Eigen::Matrix<double,4,1> imuNoiseSigmas, 
                     ::ceres::Manifold *rotmanifold,
                     ::ceres::LossFunction *lossFunction){
    time_t min_time = std::max(splineR.getMinTime(), splineB.getMinTime());
    time_t max_time = std::min(splineR.getMaxTime(), splineB.getMaxTime());
    std::ofstream out("gyro_residuals.txt", std::ios::out);
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imutimes[i];
      if (measurementTime <= min_time || measurementTime >= max_time) {
        continue;
      }
      std::pair<GyroT *, std::vector<double *>> res_gyro =
          addGyroMeasurement(problem,splineR,splineB, imuNoiseSigmas, measurementTime, 
                             vmap->imuData()[i].w_, rotmanifold, lossFunction);
      Eigen::Vector3d residual;
      res_gyro.first->Evaluate(res_gyro.second.data(), residual.data(), NULL);
      residual = res_gyro.first->unwhitenError(residual);
      out << measurementTime << " " << residual.transpose() << " " << vmap->imuData()[i].w_.transpose() << std::endl;
    }
    out.close();
}

void addGyroFactors(std::shared_ptr<vio::VimapContainer> vmap,
                    const std::vector<spline_time_t> &imutimes,
                     ceres::Problem &problem,TestSplineSO3 &splineR,
                     Eigen::Matrix<double, 6, 1> &babg,
                     Eigen::Matrix<double,4,1> imuNoiseSigmas, 
                     ::ceres::Manifold *rotmanifold,
                     ::ceres::LossFunction *lossFunction){
    time_t min_time = splineR.getMinTime();
    time_t max_time = splineR.getMaxTime();
    std::ofstream out("gyro_residuals.txt", std::ios::out);
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imutimes[i];
      if (measurementTime <= min_time || measurementTime >= max_time) {
        continue;
      }
      std::pair<GyroConstBiasT *, std::vector<double *>> res_gyro =
          addGyroMeasurement(problem, splineR, babg, imuNoiseSigmas, measurementTime, 
                             vmap->imuData()[i].w_, rotmanifold, lossFunction);
      Eigen::Vector3d residual;
      res_gyro.first->Evaluate(res_gyro.second.data(), residual.data(), NULL);
      residual = res_gyro.first->unwhitenError(residual);
      out << measurementTime << " " << residual.transpose() << " " << vmap->imuData()[i].w_.transpose() << std::endl;
    }
    out.close();
}


void addImuBiasFactors(ceres::Problem &problem,TestSplineBias &splineB, double relativeBiasConstraintRate,
                       Eigen::Matrix<double,4,1> imuNoiseSigmas){
    time_t min_time = splineB.getMinTime();
    time_t max_time = splineB.getMaxTime();
    std::vector<time_t> biasTime;
    time_t delta = 1e9 / relativeBiasConstraintRate;
    time_t current = min_time + delta;
    biasTime.emplace_back(current);
    while(current + delta < max_time) {
        current += delta;
        biasTime.emplace_back(current);
    }
    std::cout << "Number of relative bias constraints " << biasTime.size() << std::endl;
    for (size_t i = 0; i < biasTime.size(); i++) {
      std::pair<ImuBiasT *, std::vector<double *>> relbias =
          addImuBiasMeasurement(problem,splineB, imuNoiseSigmas, biasTime[i] - delta, biasTime[i]);
    }
}

void addBiasPriorFactor(::ceres::Problem &problem, const Eigen::Matrix<double, 6, 1> &prior_babg, 
                        const Eigen::Matrix<double, 6, 1> &babg_sigma,
                        Eigen::Matrix<double, 6, 1> &babg) {
  ::ceres::CostFunction *cost_function = new bsplines::ceres::RnPrior<6>(prior_babg, babg_sigma);
  problem.AddResidualBlock(cost_function, NULL, babg.data());
}

void initCameraParams(std::string cameraParamFile,Eigen::Matrix<double, 3, 3> &R_CB_left,
                      Eigen::Matrix<double, 3, 1> &p_CB_left, Eigen::Matrix<double,3,3> &R_CB_right,
                      Eigen::Matrix<double, 3, 1> &p_CB_right,Eigen::Matrix<double, 8, 1> &intrinsics_left,
                      Eigen::Matrix<double, 8, 1> &intrinsics_right) {
  Eigen::Matrix<double, 4, 4> TBC_left;
  TBC_left.setIdentity();
  Eigen::Matrix<double, 4, 4> TBC_right;
  TBC_right.setIdentity();
  std::ifstream in(cameraParamFile);
  std::string line;
  //getline(in,line);//jump the first row
  int i = 0;
  while(getline(in,line)){
      std::stringstream ss(line);
      if(i%5 <= 3){
        for(int j = 0; j < 4; ++j){
            if(i/5 == 0)
              ss >> TBC_left(i,j);
            else
              ss >> TBC_right(i%5,j);
        }
      }
      else{
          for(int j = 0; j < 8; ++j){
              if(i/5 == 0)ss >> intrinsics_left(j,0);
              else ss >> intrinsics_right(j,0);
          }
      }
      i++;
  }
  Eigen::Matrix<double, 4, 4> T_CB_left = TBC_left.inverse();
  R_CB_left = T_CB_left.block(0, 0, 3, 3);
  p_CB_left = T_CB_left.block(0, 3, 3, 1);
  Eigen::Matrix<double, 4, 4> T_CB_right = TBC_right.inverse();
  R_CB_right = T_CB_right.block(0, 0, 3, 3);
  p_CB_right = T_CB_right.block(0, 3, 3, 1);
  in.close();

  std::cout << "Left camera intrinsics: " << intrinsics_left.transpose() << "\n";
  std::cout << "B_T_left: " << TBC_left << "\n";
  std::cout << "left_T_B: " << T_CB_left << "\n";
  std::cout << "Right camera intrinsics: " << intrinsics_right.transpose() << "\n";
  std::cout << "B_T_right: " << TBC_right << "\n";
  std::cout << "right_T_B: " << T_CB_right << "\n";
}

void initImuParams(std::string imuParamFile,Eigen::Matrix<double, 4, 1> &imuNoiseSigmas, Eigen::Vector3d &unitgravity) {
  std::ifstream in(imuParamFile);
  std::string line;
  getline(in,line); // skip the first line
  getline(in,line);
  std::stringstream ss(line);
  for(int i = 0 ; i < 4; ++i){
    ss >> imuNoiseSigmas[i];
  }
  getline(in,line);
  std::stringstream ss2(line);
  for(int i = 0 ; i < 3; ++i){
    ss2 >> unitgravity[i];
  }
  std::cout << "IMU noise sigmas " << imuNoiseSigmas.transpose() << std::endl;
  kGravityMag = unitgravity.norm();
  std::cout << "Gravity in world " << unitgravity.transpose() << " of norm " << kGravityMag << "." << std::endl;
  unitgravity.normalize();
  in.close();
}

Eigen::Vector3d initGravityInWorld(
    const TestSplineSO3 &ori, const TestSpline &pos,
    const std::vector<vio::ImuOutputPattern,
                      Eigen::aligned_allocator<vio::ImuOutputPattern>>& imuData) {
    spline_time_t min_time = ori.getMinTime();
    spline_duration_t onesec = TestSpline::TimePolicy::getOne();
    spline_time_t duration = onesec * 2;
    Eigen::Vector3d gaccum = Eigen::Vector3d::Zero();
    size_t n = 0;
    for (size_t i = 0; i < imuData.size(); i++) {
      spline_time_t measurementTime = (int64_t)imuData[i].sec_ * onesec + (int64_t)imuData[i].nsec_;
      if (measurementTime > min_time) {
        if (measurementTime < min_time + duration) {
          const Eigen::Vector3d &am = imuData[i].a_;
          const auto &q = ori.getEvaluatorAt<0>(measurementTime);
          const auto &r = pos.getEvaluatorAt<2>(measurementTime);
          Eigen::Vector3d g = r.evalD(2) - Eigen::Quaterniond(q.eval()) * am;
          gaccum += g;
          ++n;
        } else {
          break;
        }
      }
    }
    gaccum /= n;
    return gaccum;
}

void saveResults(TestSplineSO3 &splineR, TestSpline &splineT, std::string save_name){
    std::ofstream outcsv1;
    outcsv1.open(save_name, std::ios::out);
    if (!outcsv1) {
      std::cout << "Failed to open: " << save_name << std::endl;
    }
    outcsv1 << std::fixed;
    int64_t ns = 1000000000;
    int64_t dt = ns * 0.01;
    time_t s = splineR.getMinTime();
    time_t e = splineR.getMaxTime();
    for (; s < e; s += dt) {
      auto evaluatorR = splineR.template getEvaluatorAt<0>(s);
      auto evaluatorT = splineT.template getEvaluatorAt<0>(s);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      outcsv1 << s / ns  << "." << std::setw(9) << std::setfill('0') << s % ns << " ";
      outcsv1 << std::fixed << std::setprecision(8) << T[0] << " " << T[1] << " " << T[2] 
              << " " << std::setprecision(10) << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3];
      outcsv1 << std::endl;
    }
    outcsv1.close();
}


void saveResults(TestSplineBias &splinebabg, std::string save_name) {
    std::ofstream outcsv1;
    outcsv1.open(save_name, std::ios::out);
    if (!outcsv1) {
      std::cout << "Failed to open: " << save_name << std::endl;
    }
    outcsv1 << std::fixed;
    int64_t ns = 1000000000;
    int64_t dt = ns * 0.01;
    time_t s = splinebabg.getMinTime();
    time_t e = splinebabg.getMaxTime();
    for (; s < e; s += dt) {
      auto evaluator = splinebabg.template getEvaluatorAt<0>(s);
      TestSplineBias::point_t v = evaluator.eval();
      outcsv1 << s / ns  << "." << std::setw(9) << std::setfill('0') << s % ns << " ";
      outcsv1 << std::fixed << std::setprecision(8) << v[0] << " " << v[1] << " " << v[2] 
              << " " << v[3] << " " << v[4] << " " << v[5];
      outcsv1 << std::endl;
    }
    outcsv1.close();
}

Eigen::Vector2d computeAverageOpticFlow(std::shared_ptr<vio::VimapContainer> vmap, int vertexId){
  size_t numCams = vmap->numberCameras();
  Eigen::Vector2d averageOpticFlow(0.0, 0.0);
  size_t matches = 0;
  for (size_t c = 0; c < numCams; ++c) {
    int currFrameId = vertexId * numCams + c;
    int nextFrameId = currFrameId + numCams;
    //construct a map in the next vertex: lmid -> keypoint id
    std::unordered_map<int,int> Xid2Keypointid;
    for (size_t i = 0; i < vmap->validKeypoints()[nextFrameId].corners.size(); i++) {
        int lmid = vmap->validKeypoints()[nextFrameId].corner_ids[i];
        Xid2Keypointid[lmid] = i;
    }
    std::vector<std::pair<Eigen::Vector2d,Eigen::Vector2d>> matchedKeypoints;
    matchedKeypoints.reserve(100);
    for (size_t i = 0; i < vmap->validKeypoints()[currFrameId].corners.size(); i++) {
        Eigen::Vector2d mzCurrent = vmap->validKeypoints()[currFrameId].corners[i];
        int lmid = vmap->validKeypoints()[currFrameId].corner_ids[i];
        if(Xid2Keypointid.find(lmid) == Xid2Keypointid.end()) continue;
        Eigen::Vector2d mzNext = vmap->validKeypoints()[nextFrameId].corners[Xid2Keypointid[lmid]];
        std::pair<Eigen::Vector2d,Eigen::Vector2d> matchedKeypoint(mzCurrent,mzNext);
        matchedKeypoints.emplace_back(matchedKeypoint);
    }
    size_t num = matchedKeypoints.size();
    for (size_t i = 0; i < num; i++) {
        const Eigen::Vector2d &mzCurrent = matchedKeypoints[i].first;
        const Eigen::Vector2d &mzNext = matchedKeypoints[i].second;
        Eigen::Vector2d opticflow = mzNext - mzCurrent;
        averageOpticFlow[0] += std::fabs(opticflow[0]);
        averageOpticFlow[1] += std::fabs(opticflow[1]);
    }
    matches += num;
  }
  if (matches == 0)
    return averageOpticFlow;
  averageOpticFlow[0] /= matches;
  averageOpticFlow[1] /= matches;
  return averageOpticFlow;
}

void adaptiveChooseKnots(std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> vertextimes, 
                         std::vector<time_t>& starttoendValidKnots, int knotFrequency, spline_duration_t spline_padding) {
    std::vector<double> averageOpticFlows;
    averageOpticFlows.reserve(vertextimes.size() - 1);
    double regularcamerafreq = 20;
    int miss = 0;
    for(size_t i = 0; i < vertextimes.size() -1; ++i){
        Eigen::Vector2d opticFlow = computeAverageOpticFlow(vmap, i);
        double p = opticFlow.norm();
        if (p == 0)
          ++miss;
        double delta = (vertextimes[i + 1] - vertextimes[i]) * 1e-9;
        double regularp = p / (delta * regularcamerafreq);
        averageOpticFlows.emplace_back(regularp);
    }
    std::cout << "Miss optic flow for " << miss << " out of vertices " << vertextimes.size() << std::endl;
    std::vector<double> sortedFlows = averageOpticFlows;
    size_t nth = 0.1 * sortedFlows.size();
    std::nth_element(sortedFlows.begin(), sortedFlows.begin() + nth, sortedFlows.end());
    double threshold = sortedFlows[nth];
    starttoendValidKnots.reserve(vertextimes.size() * 2);
    if (spline_padding)
      starttoendValidKnots.push_back(vertextimes[0] - spline_padding);
    for(size_t i = 0; i < vertextimes.size() - 1; ++i){
        time_t currentTime = vertextimes[i];
        starttoendValidKnots.emplace_back(currentTime);
        time_t nextTime = vertextimes[i+1];
        time_t delta = (nextTime - currentTime);
        double regularp = averageOpticFlows[i];
        size_t numOfKnots = size_t(delta*1e-9*knotFrequency);
        if(regularp < threshold) {
          // we will use nextTime as the next knot.
        } else {
          for(size_t j = 1; j < numOfKnots; ++j) {
              spline_time_t validknot = currentTime + time_t(1e9/knotFrequency)*j;
              starttoendValidKnots.emplace_back(validknot);
          }
        }
    }
    starttoendValidKnots.emplace_back(vertextimes.back());
    if (spline_padding)
      starttoendValidKnots.emplace_back(vertextimes.back() + spline_padding);
    // check the min and max gaps
    std::vector<time_t> gaps;
    gaps.reserve(starttoendValidKnots.size());
    time_t mingap = 1e10, maxgap = 0;
    for (size_t i = 1; i < starttoendValidKnots.size(); ++i) {
      time_t gap = starttoendValidKnots[i] - starttoendValidKnots[i-1];
      gaps.emplace_back(gap);
      if (gap > maxgap) {
        maxgap = gap;
      }
      if (gap < mingap) {
        mingap = gap;
      }
    }
    size_t mth = gaps.size() / 2;
    std::nth_element(gaps.begin(), gaps.begin() + mth, gaps.end());
    std::cout<<"number of nonuniform knots is:"<<starttoendValidKnots.size()
             << ", min gap " << mingap << ", max gap " << maxgap << ", median gap " << gaps[mth] << std::endl;
}

std::string base_name(std::string const & path)
{
  return path.substr(path.find_last_of("/\\") + 1);
}

class VisualOptimizer {
  std::string vimapFolder;
  std::string cameraParamFile;
  int distortionModel;

  double rotnoisesigma = 0.017;
  double transnoisesigma = 0.02;
  spline_duration_t spline_padding = TestSplineSO3::TimePolicy::getOne() * 0.0;
  ::ceres::LossFunction *visual_loss = new ::ceres::CauchyLoss(1.0);

public:
  VisualOptimizer(const std::string &_vimapFolder, const std::string &_cameraParamFile, int _distortionModel)
      : vimapFolder(_vimapFolder), cameraParamFile(_cameraParamFile), distortionModel(_distortionModel) {}

  void setPoseNoise(double rotnoise, double transnoise) {
    rotnoisesigma = rotnoise;
    transnoisesigma = transnoise;
  }

  void run(int poseKnotFrequency, bool uniform, bool autodiff) {
    std::cout << "vimapFolder: " << vimapFolder << "\ncameraParamFile: " << cameraParamFile
              << ", distortionModel " << distortionModel
              << "\nposeKnotFrequency " << poseKnotFrequency << ", pose spline order " << MySplineOrder
              << ", uniform bsplines? " << uniform << ", autodiff mode? " << autodiff << std::endl;
    srand(47);
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::vector<spline_time_t> vertextimes;
    loadData(vimapFolder, vmap, vertextimes);

    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>> qlist;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>> rlist;
    getInitialNoisyPoses(vmap,qlist,rlist, rotnoisesigma, transnoisesigma);
    hamilton::ensureCloseQuaternion(qlist);
    TestSplineSO3 splineR;
    TestSpline splineT;

    std::string save_name;
    if (uniform) {
      int numberOfSegments = int((vertextimes.back() - vertextimes[0]) * poseKnotFrequency * 1e-9);
      std::cout<<"number of uniform segments:"<<numberOfSegments<<std::endl;
      initUniformSpline(vertextimes, qlist, rlist, spline_padding, numberOfSegments, splineR, splineT);
      save_name = base_name(vimapFolder) + "_uniform.txt";
    } else {
      std::vector<time_t> starttoendValidKnots;
      adaptiveChooseKnots(vmap,vertextimes,starttoendValidKnots,poseKnotFrequency, spline_padding);
      initNonUniformSpline(vertextimes,starttoendValidKnots,qlist,rlist,splineR,splineT);
      save_name = base_name(vimapFolder) + "_nonuniform.txt";
    }

    ceres::Problem problem;
    ::ceres::Manifold *rotationManifold = nullptr;
    ::ceres::Manifold *poseManifold = nullptr;
    if (autodiff) {
      rotationManifold = new ::ceres::EigenQuaternionManifold();
      poseManifold = new bsplines::ceres::PoseManifold();
    } else {
      rotationManifold = new bsplines::ceres::RotationManifold();
      poseManifold = new bsplines::ceres::PoseManifoldSimplified();
    }

    double initialCameraDelay = 0.0;
    double simulatedSensorDelay = 0.0;
    double sensorDelayBlock = initialCameraDelay;
    std::vector<std::shared_ptr<Eigen::Vector3d>> landmarkParamBlocks;
    for(size_t i = 0; i < vmap->landmarks().size(); ++i){
        std::shared_ptr<Eigen::Vector3d> pointW(new Eigen::Vector3d());
        (*pointW)[0] = vmap->landmarks()[i].position[0];
        (*pointW)[1] = vmap->landmarks()[i].position[1];
        (*pointW)[2] = vmap->landmarks()[i].position[2];
        landmarkParamBlocks.emplace_back(pointW);
    }

    addParameterBlocks(problem, splineR, rotationManifold, splineT, false);
    addLandmarkBlocks(problem, landmarkParamBlocks, false);
    addSensorDelayBlock(problem, sensorDelayBlock, true);
    Eigen::Matrix<double, 3, 3> R_CB_left;
    Eigen::Matrix<double, 3, 1> p_CB_left;
    Eigen::Matrix<double, 8, 1> intrinsics_left;
    Eigen::Matrix<double, 3, 3> R_CB_right;
    Eigen::Matrix<double, 3, 1> p_CB_right;
    Eigen::Matrix<double, 8, 1> intrinsics_right;
    initCameraParams(cameraParamFile, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);
    Eigen::Matrix<double, 7, 1> T_CB_left;
    T_CB_left.head<3>() = p_CB_left;
    T_CB_left.tail<4>() = Eigen::Quaterniond(R_CB_left).coeffs();
    Eigen::Matrix<double, 7, 1> T_CB_right;
    T_CB_right.head<3>() = p_CB_right;
    T_CB_right.tail<4>() = Eigen::Quaterniond(R_CB_right).coeffs();
    addCameraExtrinsicParams(problem, T_CB_left, T_CB_right, poseManifold, true);

    addCameraObservations(vmap,vertextimes,problem,splineR,splineT,sensorDelayBlock, simulatedSensorDelay, 
                          rotationManifold, poseManifold, visual_loss,
                          landmarkParamBlocks,intrinsics_left,intrinsics_right, distortionModel,
                          T_CB_left, T_CB_right, sigmaz);
    std::cout << "Optimizing the problem..." << std::endl;
    optimize(problem, ::ceres::LinearSolverType::SPARSE_NORMAL_CHOLESKY, nullptr);
    saveResults(splineR, splineT, save_name);
  }
};

class VisualInertialOptimizer {
protected:
  std::string vimapFolder;
  std::string cameraParamFile;
  std::string imuParamFile;
  int distortionModel;

  bool fix_landmarks = true;
  double rotnoisesigma = 0.017;
  double transnoisesigma = 0.02;
  double extrinsic_rot_sigma = 0.05;
  double extrinsic_trans_sigma = 0.1;
  spline_duration_t spline_padding = TestSplineSO3::TimePolicy::getOne() * 0.0;
  ::ceres::LossFunction *visual_loss = new ::ceres::CauchyLoss(1.0);  // memory managed by ceres
  ::ceres::LossFunction *accel_loss = new ::ceres::HuberLoss(2.0);   // memory managed by ceres
  ::ceres::LossFunction *gyro_loss = new ::ceres::HuberLoss(2.0);    // memory managed by ceres
  ::ceres::LinearSolverType linear_solver_type = ::ceres::LinearSolverType::SPARSE_NORMAL_CHOLESKY;
  ::ceres::ParameterBlockOrdering *ordering = nullptr; // memory managed by ceres

  double relativeBiasConstraintRate = 2;  // relative bias measurement frequency
  // Note the Kalibr camera-IMU calibrator used pose spline knot frequency
  // 100 and bias spline knot frequency 50.
  int biasKnotFrequency = 10; // bias spline knot frequency

  bool use_custom_ordering = false;
  const int kSplineRGroupId = 2;
  const int kSplineTGroupId = 3;
  const int kBiasGroupId = 0;
  const int kLandmarkGroupId = 1;
  const int kCameraDelayGroupId = 4;
  const int kCameraExtrinsicGroupId = 4;
  const int kGravityGroupId = 4;

public:
  VisualInertialOptimizer(const std::string &_vimapFolder, const std::string &_cameraParamFile, 
      const std::string &_imuParamFile, int _distortionModel) : 
      vimapFolder(_vimapFolder), cameraParamFile(_cameraParamFile),
      imuParamFile(_imuParamFile), distortionModel(_distortionModel) {
  }

  virtual ~VisualInertialOptimizer() {
    if (ordering != nullptr) {
      delete ordering;
    }
  }

  void setPoseNoise(double rotnoise, double transnoise) {
    rotnoisesigma = rotnoise;
    transnoisesigma = transnoise;
  }

  void setExtrinsicNoise(double rotnoise, double transnoise) {
    extrinsic_rot_sigma = rotnoise;
    extrinsic_trans_sigma = transnoise;
  }

  void setVisualLoss(::ceres::LossFunction *loss) {
    visual_loss = loss;
  }

  void setSolverType(::ceres::LinearSolverType solver_type) {
    linear_solver_type = solver_type;
  }

  void setCustomOrdering (bool custom_ordering) {
    use_custom_ordering = custom_ordering;
  }

  void setBiasConstraintRate(double rate) {
    relativeBiasConstraintRate = rate;
  }

  void setBiasKnotFrequency(int freq) {
    biasKnotFrequency = freq;
  }

  void setFixLandmarks(bool fix) {
    fix_landmarks = fix;
  }

  void initializePoseSpline(std::shared_ptr<vio::VimapContainer> vmap,
                            const std::vector<spline_time_t> &vertextimes,
                            std::vector<TestSplineSO3::point_t,
                                        Eigen::aligned_allocator<TestSplineSO3::point_t>> &qlist,
                            std::vector<TestSpline::point_t,
                                        Eigen::aligned_allocator<TestSpline::point_t>> &rlist,
                            int poseKnotFrequency, bool uniform, TestSplineSO3 &splineR, TestSpline &splineT) {
    std::cout << "vertex time begin " << vertextimes[0] << " end " << vertextimes.back() << std::endl;
    if (uniform) {
      int numberOfSegments = int((vertextimes.back() - vertextimes[0]) * poseKnotFrequency * 1e-9);
      initUniformSpline(vertextimes, qlist, rlist, spline_padding, numberOfSegments, splineR, splineT);
      std::cout<<"number of uniform segments:"<<numberOfSegments<<std::endl;
    } else {
      std::vector<time_t> starttoendValidKnots;
      adaptiveChooseKnots(vmap,vertextimes,starttoendValidKnots,poseKnotFrequency, spline_padding);
      initNonUniformSpline(vertextimes,starttoendValidKnots,qlist,rlist,splineR,splineT);
      std::cout << "nonuniform spline valid knots begin " << starttoendValidKnots[0] << " end " << starttoendValidKnots.back() << std::endl;
    }
    std::cout << "spline R min valid time " << splineR.getMinTime() << " max " << splineR.getMaxTime() << std::endl;
    std::cout << "spline T min valid time " << splineT.getMinTime() << " max " << splineT.getMaxTime() << std::endl;
  }

  void initializeBiasSpline(std::shared_ptr<vio::VimapContainer> vmap,
                            const std::vector<spline_time_t> &vertextimes,
                            spline_time_t bmin_time, spline_time_t bmax_time,
                            int biasKnotFrequency, TestSplineBias &splinebabg) {
    spline_duration_t onesec = TestSplineBias::TimePolicy::getOne();
    int numOfSegmentsbias = (bmax_time - bmin_time) * biasKnotFrequency / onesec;
    std::vector<TestSplineBias::point_t,
                Eigen::aligned_allocator<TestSplineBias::point_t>>
        babgdata;
    babgdata.reserve(vmap->vertices().size());
    for(size_t i = 0; i < vmap->vertices().size(); ++i){
        TestSplineBias::point_t tempbias;
        tempbias[0] = vmap->vertices()[i].accelBias_[0];
        tempbias[1] = vmap->vertices()[i].accelBias_[1];
        tempbias[2] = vmap->vertices()[i].accelBias_[2];
        tempbias[3] = vmap->vertices()[i].gyroBias_[0];
        tempbias[4] = vmap->vertices()[i].gyroBias_[1];
        tempbias[5] = vmap->vertices()[i].gyroBias_[2];
        babgdata.push_back(tempbias);
    }

    bsplines::BSplineFitter<TestSplineBias>::initUniformSplineWithInterpolation(
        splinebabg, bmin_time, bmax_time, vertextimes, babgdata, numOfSegmentsbias);
    std::cout << "spline B min valid time " << splinebabg.getMinTime() << " max " << splinebabg.getMaxTime() << std::endl;
  }

  void getMeanBias(std::shared_ptr<vio::VimapContainer> vmap, Eigen::Matrix<double, 6, 1> &babg) {
    babg.setZero();
    for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      babg[0] += vmap->vertices()[i].accelBias_[0];
      babg[1] += vmap->vertices()[i].accelBias_[1];
      babg[2] += vmap->vertices()[i].accelBias_[2];
      babg[3] += vmap->vertices()[i].gyroBias_[0];
      babg[4] += vmap->vertices()[i].gyroBias_[1];
      babg[5] += vmap->vertices()[i].gyroBias_[2];
    }
    babg /= vmap->vertices().size();
  }

  void initializeLandmarkBlocks(std::shared_ptr<vio::VimapContainer> vmap,
                                std::vector<std::shared_ptr<Eigen::Vector3d>> &landmarkParamBlocks) {
    for(size_t i = 0; i < vmap->landmarks().size(); ++i){
        std::shared_ptr<Eigen::Vector3d> pointW(new Eigen::Vector3d());
        (*pointW)[0] = vmap->landmarks()[i].position[0];
        (*pointW)[1] = vmap->landmarks()[i].position[1];
        (*pointW)[2] = vmap->landmarks()[i].position[2];
        landmarkParamBlocks.emplace_back(pointW);
    }
  }

  void initializeManifolds(bool autodiff, ::ceres::Manifold *&rotationManifold,
                           ::ceres::Manifold *&poseManifold) {
    if (autodiff) {
      rotationManifold = new ceres::EigenQuaternionManifold();
      poseManifold = new bsplines::ceres::PoseManifold();
    } else {
      rotationManifold = new bsplines::ceres::RotationManifold();
      poseManifold = new bsplines::ceres::PoseManifoldSimplified();
    }
  }

  void printCameraExtrinsics(const Eigen::Matrix<double, 7, 1> &T_CB,
                             const Eigen::Matrix<double, 7, 1> &ref_T_CB,
                             const Eigen::Matrix<double, 7, 1> &init_T_CB) const {
    std::cout << "Estimated: " << T_CB.transpose() << ",\nExpected: " << ref_T_CB.transpose()
                << ",\nInitial: " << init_T_CB.transpose() << std::endl;
    Eigen::Matrix<double, 6, 1> init_delta;
    bsplines::ceres::PoseManifoldSimplified::ominus(init_T_CB.data(), ref_T_CB.data(), init_delta.data());
    Eigen::Matrix<double, 6, 1> delta;
    bsplines::ceres::PoseManifoldSimplified::ominus(T_CB.data(), ref_T_CB.data(), delta.data());
    std::cout << "Remaining error: " << delta.transpose() << ",\nInitial error: " << init_delta.transpose() << std::endl;
  }

  virtual void run(int poseKnotFrequency, bool uniform, bool autodiff, bool gravityalongz) {
    std::cout << "vimapFolder " << vimapFolder << "\n";
    std::cout << "CameraParamFile" << cameraParamFile << "\n";
    std::cout << "ImuParamFile" << imuParamFile << "\n";
    std::cout << "distortion model " << distortionModel << ", poseKnotFrequency "
              << poseKnotFrequency << ", pose spline order " << MySplineOrder << "\n";
    std::cout << "Uniform bsplines? " << uniform << ", autodiff mode? " << autodiff << std::endl;
    srand(47);
    if (visual_loss == nullptr) {
      visual_loss = new ::ceres::CauchyLoss(1.0);
    }
    if (accel_loss == nullptr) {
      accel_loss = new ::ceres::HuberLoss(2.0);
    }
    if (gyro_loss == nullptr) {
      gyro_loss = new ::ceres::HuberLoss(2.0);
    }
    if (ordering == nullptr)
      ordering = new ::ceres::ParameterBlockOrdering;
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::vector<spline_time_t> vertextimes;
    loadData(vimapFolder, vmap, vertextimes);
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>> qlist;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>> rlist;
    getInitialNoisyPoses(vmap, qlist, rlist, rotnoisesigma, transnoisesigma);
    hamilton::ensureCloseQuaternion(qlist);

    TestSplineSO3 splineR;
    TestSpline splineT;
    initializePoseSpline(vmap, vertextimes, qlist, rlist, poseKnotFrequency, uniform, splineR, splineT);

    TestSplineBias splinebabg;
    spline_time_t bmin_time = splineR.getMinTime();
    spline_time_t bmax_time = splineR.getMaxTime();
    initializeBiasSpline(vmap, vertextimes, bmin_time, bmax_time, biasKnotFrequency, splinebabg);

    ceres::Problem problem;
    ::ceres::Manifold *rotationManifold = nullptr;
    ::ceres::Manifold *poseManifold = nullptr;
    initializeManifolds(autodiff, rotationManifold, poseManifold);

    double sensorDelayBlock = initialCameraDelay;

    std::vector<std::shared_ptr<Eigen::Vector3d>> landmarkParamBlocks;
    initializeLandmarkBlocks(vmap, landmarkParamBlocks);

    addParameterBlocks(problem, splineR, rotationManifold, splineT, false);
    addParameterBlockOrdering(splineR, splineT, kSplineRGroupId, kSplineTGroupId, ordering);
    addBiasSplineBlocks(problem, splinebabg, false);
    addParameterBlockOrdering(splinebabg, kBiasGroupId, ordering);
    addLandmarkBlocks(problem, landmarkParamBlocks, fix_landmarks);
    addParameterBlockOrdering(landmarkParamBlocks, kLandmarkGroupId, ordering);
    addSensorDelayBlock(problem, sensorDelayBlock, false);
    addParameterBlockOrdering(sensorDelayBlock, kCameraDelayGroupId, ordering);

    Eigen::Matrix<double, 3, 3> R_CB_left;
    Eigen::Matrix<double, 3, 1> p_CB_left;
    Eigen::Matrix<double, 8, 1> intrinsics_left;
    Eigen::Matrix<double, 3, 3> R_CB_right;
    Eigen::Matrix<double, 3, 1> p_CB_right;
    Eigen::Matrix<double, 8, 1> intrinsics_right;
    initCameraParams(cameraParamFile, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);

    Eigen::Matrix<double, 4, 1> imuNoiseSigmas;
    Eigen::Vector3d refunitgravity;
    initImuParams(imuParamFile, imuNoiseSigmas, refunitgravity);
    Eigen::Vector3d gWFromData = initGravityInWorld(splineR, splineT, vmap->imuData());
    Eigen::Vector3d unitgravity;
    ::ceres::Manifold *gravityManifold = new bsplines::ceres::UnitVec3Manifold();
    if (gravityalongz) {
      double gravitydeflection = 0.1;
      unitgravity = Eigen::Vector3d(0, 0, -1) + Eigen::Vector3d::Random() * gravitydeflection;
      unitgravity.normalize();
    } else {
      unitgravity = gWFromData.normalized();
    }
    problem.AddParameterBlock(unitgravity.data(), 3, gravityManifold);
    ordering->AddElementToGroup(unitgravity.data(), kGravityGroupId);

    Eigen::Vector3d init_unit_gravity = unitgravity;

    Eigen::Matrix<double, 7, 1> T_CB_left;
    T_CB_left.head<3>() = p_CB_left;
    T_CB_left.tail<4>() = Eigen::Quaterniond(R_CB_left).coeffs();
    Eigen::Matrix<double, 7, 1> T_CB_right;
    T_CB_right.head<3>() = p_CB_right;
    T_CB_right.tail<4>() = Eigen::Quaterniond(R_CB_right).coeffs();
    addCameraExtrinsicParams(problem, T_CB_left, T_CB_right, poseManifold, false);
    addParameterBlockOrdering(T_CB_left, T_CB_right, kCameraExtrinsicGroupId, ordering);
    Eigen::Matrix<double, 7, 1> ref_T_CB_left = T_CB_left;
    Eigen::Matrix<double, 7, 1> ref_T_CB_right = T_CB_right;
    purturbCameraExtrinsicParams(T_CB_left, T_CB_right, extrinsic_trans_sigma, extrinsic_rot_sigma);
    Eigen::Matrix<double, 7, 1> init_T_CB_left = T_CB_left;
    Eigen::Matrix<double, 7, 1> init_T_CB_right = T_CB_right;

    spline_duration_t onesec = TestSplineBias::TimePolicy::getOne();
    std::vector<spline_time_t> imutimes;
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      imutimes.push_back((int64_t)vmap->imuData()[i].sec_ * onesec + (int64_t)vmap->imuData()[i].nsec_);
    }
    addAccelFactors(vmap,imutimes,problem,splineR,splineT,splinebabg,imuNoiseSigmas, unitgravity, rotationManifold, accel_loss);
    addGyroFactors(vmap,imutimes,problem,splineR,splinebabg,imuNoiseSigmas, rotationManifold, gyro_loss);
    addImuBiasFactors(problem,splinebabg,relativeBiasConstraintRate,imuNoiseSigmas);

    addCameraObservations(vmap,vertextimes,problem,splineR,splineT,sensorDelayBlock, simulatedCameraDelay, 
                          rotationManifold, poseManifold, visual_loss,
                          landmarkParamBlocks,intrinsics_left,intrinsics_right, distortionModel,
                          T_CB_left, T_CB_right, sigmaz);
    std::string save_name;
    if (uniform) {
      save_name = base_name(vimapFolder) + "_inertial_uniform.txt";
    } else {
      save_name = base_name(vimapFolder) + "_inertial_nonuniform.txt";
    }

    std::string fn_before = save_name.substr(0, save_name.size() - 4) + "_bef.txt";
    saveResults(splineR, splineT, fn_before);
    std::string bias_before = save_name.substr(0, save_name.size() - 4) + "_babg_bef.txt";
    saveResults(splinebabg, bias_before);
    std::cout << "Optimizing problem..." << std::endl;
    if (use_custom_ordering)
      optimize(problem, linear_solver_type, ordering);
    else
      optimize(problem, linear_solver_type, nullptr);
    std::cout << "Estimated sensor delay:" << sensorDelayBlock << ", expected "
              << simulatedCameraDelay << ", initial " << initialCameraDelay << std::endl;
    std::cout << "Camera 0 extrinsics:\n";
    printCameraExtrinsics(T_CB_left, ref_T_CB_left, init_T_CB_left);
    Eigen::Matrix<double, 6, 1> delta;
    bsplines::ceres::PoseManifoldSimplified::ominus(T_CB_left.data(), ref_T_CB_left.data(), delta.data());
    EXPECT_LT(delta.norm(), 1e-3);
    if (vmap->numberCameras() > 1) {
      std::cout << "Camera 1 extrinsics:\n";
      printCameraExtrinsics(T_CB_right, ref_T_CB_right, init_T_CB_right);
      Eigen::Matrix<double, 6, 1> delta;
      bsplines::ceres::PoseManifoldSimplified::ominus(T_CB_right.data(), ref_T_CB_right.data(), delta.data());
      EXPECT_LT(delta.norm(), 1e-3);
    }
    std::cout << "Initial gravity in world " << (init_unit_gravity * kGravityMag).transpose() << std::endl;
    std::cout << "Expected gravity in world " << (refunitgravity * kGravityMag).transpose() << std::endl;
    std::cout << "Refined gravity in world " << (unitgravity * kGravityMag).transpose() << std::endl;
    saveResults(splineR, splineT, save_name);
    std::string bias_after = save_name.substr(0, save_name.size() - 4) + "_babg.txt";
    saveResults(splinebabg, bias_after);
    EXPECT_LT(std::fabs(simulatedCameraDelay - sensorDelayBlock), 1e-4);
    EXPECT_LT((unitgravity - refunitgravity).norm(), (init_unit_gravity - refunitgravity).norm() * 0.5);

    int64_t ns = 1000000000;
    int64_t dt = ns * 0.01;
    time_t s = splinebabg.getMinTime();
    time_t e = splinebabg.getMaxTime();
    for (; s < e; s += dt) {
      auto evaluator = splinebabg.template getEvaluatorAt<0>(s);
      TestSplineBias::point_t v = evaluator.eval();
      EXPECT_LT(v.head<3>().norm(), 1e-1);
      EXPECT_LT(v.tail<3>().norm(), 2e-2);
    }
    visual_loss = nullptr;
    accel_loss = nullptr;
    gyro_loss = nullptr;
    ordering = nullptr; // ordering is managed by problem
  }
};

class VisualInertialOptimizerConstBias : public VisualInertialOptimizer {
public:
  VisualInertialOptimizerConstBias(const std::string &_vimapFolder, const std::string &_cameraParamFile, 
      const std::string &_imuParamFile, int _distortionModel) : 
      VisualInertialOptimizer(_vimapFolder, _cameraParamFile, _imuParamFile, _distortionModel) {
  }
  
  virtual ~VisualInertialOptimizerConstBias() {
  }

  void addBiasBlock(ceres::Problem &problem, Eigen::Matrix<double, 6, 1> &babg, bool fix) {
    problem.AddParameterBlock(babg.data(), 6);
    if (fix) {
      problem.SetParameterBlockConstant(babg.data());
    }
  }

  void run(int poseKnotFrequency, bool uniform, bool autodiff, bool gravityalongz) final {
    std::cout << "vimapFolder " << vimapFolder << "\n";
    std::cout << "CameraParamFile" << cameraParamFile << "\n";
    std::cout << "ImuParamFile" << imuParamFile << "\n";
    std::cout << "distortion model " << distortionModel << ", poseKnotFrequency " << poseKnotFrequency;
    std::cout << ", pose spline order " << MySplineOrder << "\n";
    std::cout << "Uniform bsplines? " << uniform << ", autodiff mode? " << autodiff << std::endl;
    srand(47);
    if (visual_loss == nullptr) {
      visual_loss = new ::ceres::CauchyLoss(1.0);
    }
    if (accel_loss == nullptr) {
      accel_loss = new ::ceres::HuberLoss(2.0);
    }
    if (gyro_loss == nullptr) {
      gyro_loss = new ::ceres::HuberLoss(2.0);
    }
    if (ordering == nullptr)
      ordering = new ::ceres::ParameterBlockOrdering;
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::vector<spline_time_t> vertextimes;
    loadData(vimapFolder, vmap, vertextimes);
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>> qlist;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>> rlist;
    getInitialNoisyPoses(vmap, qlist, rlist, rotnoisesigma, transnoisesigma);
    hamilton::ensureCloseQuaternion(qlist);

    TestSplineSO3 splineR;
    TestSpline splineT;
    initializePoseSpline(vmap, vertextimes, qlist, rlist, poseKnotFrequency, uniform, splineR, splineT);
    std::string save_name;
    if (uniform) {
      save_name = base_name(vimapFolder) + "_inertial_uniform_cb.txt";
    } else {
      save_name = base_name(vimapFolder) + "_inertial_nonuniform_cb.txt";
    }
    std::string fn_before = save_name.substr(0, save_name.size() - 4) + "_bef.txt";
    saveResults(splineR, splineT, fn_before);
    std::cout << "Saved initial pose spline to " << fn_before << std::endl;

    Eigen::Matrix<double, 6, 1> babg = Eigen::Matrix<double, 6, 1>::Zero();

    ceres::Problem problem;
    ::ceres::Manifold *rotationManifold = nullptr;
    ::ceres::Manifold *poseManifold = nullptr;
    initializeManifolds(autodiff, rotationManifold, poseManifold);

    double sensorDelayBlock = initialCameraDelay;

    std::vector<std::shared_ptr<Eigen::Vector3d>> landmarkParamBlocks;
    initializeLandmarkBlocks(vmap, landmarkParamBlocks);

    addParameterBlocks(problem, splineR, rotationManifold, splineT, false);
    addParameterBlockOrdering(splineR, splineT, kSplineRGroupId, kSplineTGroupId, ordering);
    addBiasBlock(problem, babg, false);
    addParameterBlockOrdering(babg, kBiasGroupId, ordering);
    addLandmarkBlocks(problem, landmarkParamBlocks, fix_landmarks);
    addParameterBlockOrdering(landmarkParamBlocks, kLandmarkGroupId, ordering);
    addSensorDelayBlock(problem, sensorDelayBlock, false);
    addParameterBlockOrdering(sensorDelayBlock, kCameraDelayGroupId, ordering);

    Eigen::Matrix<double, 3, 3> R_CB_left;
    Eigen::Matrix<double, 3, 1> p_CB_left;
    Eigen::Matrix<double, 8, 1> intrinsics_left;
    Eigen::Matrix<double, 3, 3> R_CB_right;
    Eigen::Matrix<double, 3, 1> p_CB_right;
    Eigen::Matrix<double, 8, 1> intrinsics_right;
    initCameraParams(cameraParamFile, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);

    Eigen::Matrix<double, 4, 1> imuNoiseSigmas;
    Eigen::Vector3d refunitgravity;
    initImuParams(imuParamFile, imuNoiseSigmas, refunitgravity);
    Eigen::Vector3d gWFromData = initGravityInWorld(splineR, splineT, vmap->imuData());
    Eigen::Vector3d unitgravity;
    ::ceres::Manifold *gravityManifold = new bsplines::ceres::UnitVec3Manifold();
    if (gravityalongz) {
      double gravitydeflection = 0.1;
      unitgravity = Eigen::Vector3d(0, 0, -1) + Eigen::Vector3d::Random() * gravitydeflection;
      unitgravity.normalize();
    } else {
      unitgravity = gWFromData.normalized();
    }
    problem.AddParameterBlock(unitgravity.data(), 3, gravityManifold);
    ordering->AddElementToGroup(unitgravity.data(), kGravityGroupId);

    Eigen::Vector3d init_unit_gravity = unitgravity;

    Eigen::Matrix<double, 7, 1> T_CB_left;
    T_CB_left.head<3>() = p_CB_left;
    T_CB_left.tail<4>() = Eigen::Quaterniond(R_CB_left).coeffs();
    Eigen::Matrix<double, 7, 1> T_CB_right;
    T_CB_right.head<3>() = p_CB_right;
    T_CB_right.tail<4>() = Eigen::Quaterniond(R_CB_right).coeffs();
    addCameraExtrinsicParams(problem, T_CB_left, T_CB_right, poseManifold, false);
    addParameterBlockOrdering(T_CB_left, T_CB_right, kCameraExtrinsicGroupId, ordering);
    Eigen::Matrix<double, 7, 1> ref_T_CB_left = T_CB_left;
    Eigen::Matrix<double, 7, 1> ref_T_CB_right = T_CB_right;
    purturbCameraExtrinsicParams(T_CB_left, T_CB_right, extrinsic_trans_sigma, extrinsic_rot_sigma);
    Eigen::Matrix<double, 7, 1> init_T_CB_left = T_CB_left;
    Eigen::Matrix<double, 7, 1> init_T_CB_right = T_CB_right;

    spline_duration_t onesec = TestSplineBias::TimePolicy::getOne();
    std::vector<spline_time_t> imutimes;
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      imutimes.push_back((int64_t)vmap->imuData()[i].sec_ * onesec + (int64_t)vmap->imuData()[i].nsec_);
    }
    addAccelFactors(vmap,imutimes,problem,splineR,splineT,babg, imuNoiseSigmas, unitgravity, rotationManifold, accel_loss);
    addGyroFactors(vmap,imutimes,problem,splineR,babg, imuNoiseSigmas, rotationManifold, gyro_loss);
    Eigen::Matrix<double, 6, 1> babg_sigmas;
    babg_sigmas.head<3>() = Eigen::Vector3d::Constant(0.01);
    babg_sigmas.tail<3>() = Eigen::Vector3d::Constant(0.001);
    Eigen::Matrix<double, 6, 1> prior_babg;
    getMeanBias(vmap, prior_babg);
    std::cout << "Prior mean babg " << prior_babg.transpose() << std::endl;
    addBiasPriorFactor(problem, prior_babg, babg_sigmas, babg);

    addCameraObservations(vmap,vertextimes,problem,splineR,splineT,sensorDelayBlock, simulatedCameraDelay, 
                          rotationManifold, poseManifold, visual_loss,
                          landmarkParamBlocks,intrinsics_left,intrinsics_right, distortionModel,
                          T_CB_left, T_CB_right, sigmaz);

    std::cout << "Optimizing problem..." << std::endl;
    if (use_custom_ordering)
      optimize(problem, linear_solver_type, ordering);
    else
      optimize(problem, linear_solver_type, nullptr);
    std::cout << "Estimated sensor delay:" << sensorDelayBlock << ", expected "
              << simulatedCameraDelay << ", initial " << initialCameraDelay << std::endl;
    std::cout << "Camera 0 extrinsics:\n";
    printCameraExtrinsics(T_CB_left, ref_T_CB_left, init_T_CB_left);
    Eigen::Matrix<double, 6, 1> delta;
    bsplines::ceres::PoseManifoldSimplified::ominus(T_CB_left.data(), ref_T_CB_left.data(), delta.data());
    EXPECT_LT(delta.norm(), 1e-3);

    if (vmap->numberCameras() > 1) {
      std::cout << "Camera 1 extrinsics:\n";
      printCameraExtrinsics(T_CB_right, ref_T_CB_right, init_T_CB_right);
      Eigen::Matrix<double, 6, 1> delta;
      bsplines::ceres::PoseManifoldSimplified::ominus(T_CB_right.data(), ref_T_CB_right.data(), delta.data());
      EXPECT_LT(delta.norm(), 1e-3);
    }
    std::cout << "Initial gravity in world " << (init_unit_gravity * kGravityMag).transpose() << std::endl;
    std::cout << "Expected gravity in world " << (refunitgravity * kGravityMag).transpose() << std::endl;
    std::cout << "Refined gravity in world " << (unitgravity * kGravityMag).transpose() << std::endl;
    std::cout << "Estimated ba bg:" << babg.transpose() << std::endl;
    saveResults(splineR, splineT, save_name);
    EXPECT_LT(std::fabs(simulatedCameraDelay - sensorDelayBlock), 1e-4);
    EXPECT_LT((unitgravity - refunitgravity).norm(), (init_unit_gravity - refunitgravity).norm() * 0.5);
    EXPECT_LT(babg.head<3>().norm(), 1e-2);
    EXPECT_LT(babg.tail<3>().norm(), 2e-3);

    visual_loss = nullptr;
    accel_loss = nullptr;
    gyro_loss = nullptr;
    ordering = nullptr; // ordering is managed by problem
  }
};

TEST(ReprojectionErrorTestSuite, TUMVI) {
  // The optimization resulting trajectories for tumvi room1 have many
  // spikes despite ceres reported convergence. 
  // They are caused by lack of camera measurement and/or motion regularization as 
  // indicated by the stereo inertial test suite.
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1/tum_vi.txt";
  int distortionModel = 1;
  VisualOptimizer optimizer(vimapFolder, cameraParamFile, distortionModel);
  optimizer.run(20, true, false);
  optimizer.run(20, false, false);
}

TEST(ReprojectionErrorTestSuite, EUROC) {
  // we comment out the euroc mh01 test because the tracks.csv (160MB) is too big to be pushed to github.
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01/euroc.txt";
  int distortionModel = 0;
  VisualOptimizer optimizer(vimapFolder, cameraParamFile, distortionModel);
  optimizer.run(10, true, false);
  optimizer.run(10, false, false);
}

TEST(StereoInertialTestSuite, EurocCalibMono) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_mono";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_mono/cameras.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_mono/imu.txt";
  int distortionModel = 1;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setPoseNoise(0.0, 0.0);
  optimizer.setExtrinsicNoise(0.03, 0.05);
  optimizer.setSolverType(::ceres::LinearSolverType::CGNR);
  optimizer.setBiasKnotFrequency(50);
  optimizer.setBiasConstraintRate(10);
  int poseKnotFrequency = 100;
  optimizer.run(poseKnotFrequency, true, false, false);
  optimizer.run(poseKnotFrequency, false, false, false);
}

TEST(StereoInertialTestSuite, EurocCalibStereo) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_stereo";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_stereo/cameras.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_stereo/imu.txt";
  int distortionModel = 1;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setPoseNoise(0.0, 0.0);
  optimizer.setExtrinsicNoise(0.03, 0.05);
  optimizer.setSolverType(::ceres::LinearSolverType::CGNR);
  optimizer.setBiasKnotFrequency(50);
  optimizer.setBiasConstraintRate(10);
  int poseKnotFrequency = 100;
  optimizer.run(poseKnotFrequency, true, false, false);
  optimizer.run(poseKnotFrequency, false, false, false);
}

TEST(StereoInertialTestSuite, KalibrStereoEquidist) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist/cameras.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist/imu.txt";
  int distortionModel = 1;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setPoseNoise(0.0, 0.0);
  optimizer.setExtrinsicNoise(0.03, 0.05);
  optimizer.setSolverType(::ceres::LinearSolverType::CGNR);
  optimizer.setBiasKnotFrequency(50);
  optimizer.setBiasConstraintRate(10);
  int poseKnotFrequency = 100;
  optimizer.run(poseKnotFrequency, true, false, false);
  optimizer.run(poseKnotFrequency, false, false, false);
}

TEST(StereoInertialTestSuite, KalibrStereoEquidistConstBias) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist/cameras.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist/imu.txt";
  int distortionModel = 1;
  VisualInertialOptimizerConstBias optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setPoseNoise(0.0, 0.0);
  optimizer.setExtrinsicNoise(0.03, 0.05);
  optimizer.setSolverType(::ceres::LinearSolverType::CGNR);
  int poseKnotFrequency = 100;
  optimizer.run(poseKnotFrequency, true, false, false);
  optimizer.run(poseKnotFrequency, false, false, false);
}

TEST(StereoInertialTestSuite, KalibrStereoRadtan) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_radtan";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_radtan/cameras.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/kalibr_calib_radtan/imu.txt";
  int distortionModel = 0;
  int poseKnotFrequency = 100;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setPoseNoise(0.0, 0.0);
  optimizer.setExtrinsicNoise(0.03, 0.05);
  optimizer.setSolverType(::ceres::LinearSolverType::CGNR);
  optimizer.setBiasKnotFrequency(50);
  optimizer.setBiasConstraintRate(10);
  optimizer.run(poseKnotFrequency, true, false, false);
  optimizer.run(poseKnotFrequency, false, false, false);
}

TEST(StereoInertialTestSuite, TUMVI) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1/tum_vi.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1/tum_vi_imu.txt";
  int distortionModel = 1;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setFixLandmarks(false);
  optimizer.run(30, true, false, true);
  optimizer.setVisualLoss(new ::ceres::CauchyLoss(1.0));
  optimizer.run(30, false, false, true);
}

TEST(StereoInertialTestSuite, EUROC) {
  // we comment out the euroc mh01 test because the tracks.csv (160MB) is too big to be pushed to github.
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01/euroc.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01/euroc_imu.txt";
  int distortionModel = 0;
  VisualInertialOptimizer optimizer(vimapFolder, cameraParamFile, imuParamFile, distortionModel);
  optimizer.setFixLandmarks(false);
  optimizer.run(10, true, false, true);
  optimizer.setVisualLoss(new ::ceres::CauchyLoss(1.0));
  optimizer.run(10, false, false, true);
}
