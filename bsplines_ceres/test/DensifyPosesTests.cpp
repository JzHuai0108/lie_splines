/**
 * @file This program fuses dense odometry trajectory, sparse keyframe poses optimized by say loop closure, 
 * and IMU data to get a consistent dense trajectory.
 * This problem involves PositionPriorFactor, RotationPriorFactor, RelativeMotionFactor, RelativePoseFactor, and Imu factors.
 * The output is dense poses at say 400 Hz.
 * TODO(jhuai): The resulting trajectory in imu_poses.txt have many large spikes.
 */

#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/DensePosesFactors.h>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/ReprojectionFactors.hpp>
#include <bsplines_ceres/RotationManifold.h>
#include <cmath>
#include <sm/eigen/NumericalDiff.hpp>

#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

#include <ceres/problem.h>
#include <ceres/solver.h>

namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::EuclideanBSpline<4, 6, bsplines::NsecTimePolicy>::TYPE
    TestSplineBias;
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using PositionPriorFactor =
    bsplines::ceres::PositionPriorFactor<TestSpline::SplineOrder,
                                  TestSpline::TimePolicy, TestSpline::scalar_t>;
using RotationPriorFactor =
    bsplines::ceres::RotationPriorFactor<TestSplineSO3::SplineOrder,
                                  TestSplineSO3::TimePolicy,
                                  TestSplineSO3::scalar_t>;
using RelativeMotionFactor =
    bsplines::ceres::RelativeMotionFactor<TestSplineBias::SplineOrder,
                                   TestSplineBias::TimePolicy,
                                   TestSplineBias::scalar_t>;
using RelativeRotationFactor =
    bsplines::ceres::RelativeRotationFactor<TestSplineSO3::SplineOrder,
                                     TestSplineSO3::TimePolicy,
                                     TestSplineSO3::scalar_t>;
using RelativePositionFactor =
    bsplines::ceres::RelativePositionFactor<TestSplineSO3::SplineOrder,
                                     TestSplineSO3::TimePolicy,
                                     TestSplineSO3::scalar_t>;
using AccelT =
    bsplines::ceres::AccelFactorOld<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroT =
    bsplines::ceres::GyroFactorOld<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                         TestSplineSO3::scalar_t>;
size_t rpid = 1;
size_t rmid = 1;
size_t rrid = 1;
size_t aid = 1;
size_t gid = 1;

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

std::pair<PositionPriorFactor *, std::vector<double *>>
addPositionPriorFactor(ceres::Problem &problem, TestSpline &splineT,
                       Eigen::Matrix<double, 3, 1> &measured_pW,
                       spline_time_t measurementTime) {
  PositionPriorFactor *PF(
      new PositionPriorFactor(measurementTime, measured_pW, splineT));
  std::vector<double *> vec;
  std::pair<TestSpline::SegmentConstIterator, TestSpline::SegmentConstIterator> rangeT =
      splineT.getRelevantControlVertexPointers(measurementTime, vec);
  PF->setControlVertexRange(rangeT);
  for (auto it = rangeT.first; it != rangeT.second; ++it) {
    PF->AddParameterBlock(3);
  }
  PF->SetNumResiduals(3);

  problem.AddResidualBlock(
      PF, NULL, vec);
  Eigen::Vector3d residuals;
  PF->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(PF, vec);
}

std::pair<RotationPriorFactor *, std::vector<double *>>
addRotationPriorFactor(ceres::Problem &problem, TestSplineSO3 &splineR,
                       Eigen::Quaterniond &measured_qW,
                       spline_time_t measurementTime) {
  RotationPriorFactor *RF(
      new RotationPriorFactor(measurementTime, measured_qW, splineR));
  std::vector<double *> vec;
  std::pair<TestSplineSO3::SegmentConstIterator, TestSplineSO3::SegmentConstIterator> rangeR =
      splineR.getRelevantControlVertexPointers(measurementTime, vec);
  RF->setControlVertexRange(rangeR);
  for (auto it = rangeR.first; it != rangeR.second; ++it) {
    RF->AddParameterBlock(4);
  }

  RF->SetNumResiduals(3);
  problem.AddResidualBlock(
      RF, NULL, vec);
  Eigen::Vector3d residuals;
  RF->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(RF, vec);
}

std::pair<RelativeMotionFactor *, std::vector<double *>>
addRelativeMotionFactor(ceres::Problem &problem, TestSplineBias &splineb,
                        Eigen::Matrix<double, 6, 1> &measured_bgba,
                        spline_time_t measurementTimeCur,
                        spline_time_t measurementTimeNext) {
  RelativeMotionFactor *RMF(new RelativeMotionFactor(
      measurementTimeCur, measurementTimeNext, measured_bgba, splineb));

  std::vector<double *> vec;
  std::pair<TestSplineBias::SegmentIterator, TestSplineBias::SegmentIterator> rangeBCur =
      splineb.getRelevantControlVertexRange(measurementTimeCur);
  std::pair<TestSplineBias::SegmentIterator, TestSplineBias::SegmentIterator> rangeBNext =
      splineb.getRelevantControlVertexRange(measurementTimeNext);
  size_t addedBlocks = vec.size();
  int secondBlockArrayStartId = splineb.getRelevantControlVertexPointers(rangeBCur, rangeBNext, vec);
  addedBlocks = vec.size() - addedBlocks;
  RMF->setControlVertexRange(rangeBCur, rangeBNext, secondBlockArrayStartId, rmid++, addedBlocks);
  for (size_t k = 0; k < addedBlocks; ++k) {
    RMF->AddParameterBlock(6);
  }

  RMF->SetNumResiduals(6);
  problem.AddResidualBlock(
      RMF, NULL, vec);
  Eigen::Matrix<double, 6, 1> residuals;
  RMF->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(RMF, vec);
}

std::pair<RelativeRotationFactor *, std::vector<double *>>
addRelativeRotationFactor(ceres::Problem &problem, TestSplineSO3 &spliner,
                          Eigen::Quaterniond &measured_relrot,
                          spline_time_t measurementTimeCur,
                          spline_time_t measurementTimeNext) {
  RelativeRotationFactor *RRF(new RelativeRotationFactor(
      measurementTimeCur, measurementTimeNext, measured_relrot, spliner));
  std::vector<double *> vec;
  std::pair<TestSplineSO3::SegmentIterator, TestSplineSO3::SegmentIterator> rangeRCur =
      spliner.getRelevantControlVertexRange(measurementTimeCur);
  std::pair<TestSplineSO3::SegmentIterator, TestSplineSO3::SegmentIterator> rangeRNext =
      spliner.getRelevantControlVertexRange(measurementTimeNext);
  size_t addedBlocks = vec.size();
  int secondBlockArrayStartId = spliner.getRelevantControlVertexPointers(rangeRCur, rangeRNext, vec);
  addedBlocks = vec.size() - addedBlocks;
  for (size_t k = 0; k < addedBlocks; ++k) {
    RRF->AddParameterBlock(4);
  }
  RRF->setControlVertexRange(rangeRCur, rangeRNext, secondBlockArrayStartId, rrid++, (int)vec.size());

  RRF->SetNumResiduals(3);
  problem.AddResidualBlock(
      RRF, NULL, vec);
  Eigen::Vector3d residuals;
  RRF->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(RRF, vec);
}

std::pair<RelativePositionFactor *, std::vector<double *>>
addRelativePositionFactor(ceres::Problem &problem, TestSplineSO3 &spliner,
                          TestSpline &splinet,
                          Eigen::Matrix<double, 3, 1> &measured_relpos,
                          spline_time_t measurementTimeCur,
                          spline_time_t measurementTimeNext) {
  RelativePositionFactor *RPF(
      new RelativePositionFactor(measurementTimeCur, measurementTimeNext,
                                 measured_relpos, spliner, splinet));

  std::vector<double *> vec;
  std::pair<TestSplineSO3::SegmentConstIterator, TestSplineSO3::SegmentConstIterator> rangeR =
      spliner.getRelevantControlVertexPointers(measurementTimeCur, vec);
  for (auto it = rangeR.first; it != rangeR.second; ++it) {
    RPF->AddParameterBlock(4);
  }
  std::pair<TestSpline::SegmentIterator, TestSpline::SegmentIterator> rangeTCur =
      splinet.getRelevantControlVertexRange(measurementTimeCur);
  std::pair<TestSpline::SegmentIterator, TestSpline::SegmentIterator> rangeTNext =
      splinet.getRelevantControlVertexRange(measurementTimeNext);
  size_t addedBlocks = vec.size();
  int secondBlockArrayStartId = splinet.getRelevantControlVertexPointers(rangeTCur, rangeTNext, vec);
  addedBlocks = vec.size() - addedBlocks;
  for (size_t k = 0; k < addedBlocks; ++k) {
    RPF->AddParameterBlock(3);
  }

  RPF->setControlVertexRange(rangeR, rangeTCur,
      rangeTNext, secondBlockArrayStartId, rpid++, addedBlocks + spliner.getSplineOrder());

  RPF->SetNumResiduals(3);
  problem.AddResidualBlock(RPF, NULL, vec);
  Eigen::Vector3d residuals;
  RPF->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(RPF, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, TestSplineBias &splineB,
                    spline_time_t measurementTime, const Eigen::Vector3d &ma) {
  AccelT *AT(new AccelT(measurementTime, ma, splineR, splineT, splineB));
  std::vector<double *> vec;
  std::pair<TestSplineSO3::SegmentConstIterator, TestSplineSO3::SegmentConstIterator> rangeR =
      splineR.getRelevantControlVertexPointers(measurementTime, vec);
  for (auto it = rangeR.first; it != rangeR.second; ++it) {
    AT->AddParameterBlock(4);
  }
  std::pair<TestSpline::SegmentConstIterator, TestSpline::SegmentConstIterator> rangeT =
      splineT.getRelevantControlVertexPointers(measurementTime, vec);
  for (auto it = rangeT.first; it != rangeT.second; ++it) {
    AT->AddParameterBlock(3);
  }
  std::pair<TestSplineBias::SegmentConstIterator, TestSplineBias::SegmentConstIterator> rangeB =
      splineB.getRelevantControlVertexPointers(measurementTime, vec);
  for (auto it = rangeB.first; it != rangeB.second; ++it) {
    AT->AddParameterBlock(6);
  }

  AT->setControlVertexRange(rangeR, rangeT, rangeB, aid++,
                            splineT.getSplineOrder() + splineR.getSplineOrder() + splineB.getSplineOrder());

  AT->SetNumResiduals(3);
  problem.AddResidualBlock(
      AT, NULL, vec);

  Eigen::Vector3d residuals;
  AT->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(AT, vec);
}

std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                   TestSplineBias &splineB, spline_time_t measurementTime,
                   const Eigen::Vector3d &mw) {
  GyroT *GT(new GyroT(measurementTime, mw, splineR, splineB));
  std::vector<double *> vec;
  std::pair<TestSplineSO3::SegmentConstIterator, TestSplineSO3::SegmentConstIterator> rangeR =
      splineR.getRelevantControlVertexPointers(measurementTime, vec);
  for (auto it = rangeR.first; it != rangeR.second; ++it) {
    GT->AddParameterBlock(4);
  }
  std::pair<TestSplineBias::SegmentConstIterator, TestSplineBias::SegmentConstIterator> rangeB =
      splineB.getRelevantControlVertexPointers(measurementTime, vec);
  for (auto it = rangeB.first; it != rangeB.second; ++it) {
    GT->AddParameterBlock(6);
  }
  GT->setControlVertexRange(rangeR, rangeB, gid++,
                            splineR.getSplineOrder() + splineB.getSplineOrder());
  GT->SetNumResiduals(3);
  problem.AddResidualBlock(GT, NULL, vec);
  Eigen::Vector3d residuals;
  GT->Evaluate(vec.data(), residuals.data(), nullptr);
  return std::make_pair(GT, vec);
}

inline std::vector<uint32_t> makePower10() {
  int len = 10;
  std::vector<uint32_t> pow10(len);
  pow10[0] = 1;
  for (int i = 1; i < len; ++i) {
    pow10[i] = pow10[i - 1] * 10;
  }
  return pow10;
}

const std::vector<uint32_t> power10 = makePower10();

std::pair<uint32_t, uint32_t> parseTime(const std::string &time) {
  size_t pos = time.find("."), pos1;
  size_t pad = 0, pow = 1;
  if (pos == std::string::npos) {
    pos = time.length() - 9;
    pos1 = pos;
  } else {
    pos1 = pos + 1;
    pad = 9 - (time.length() - pos1);
    pow = power10[pad];
  }
  std::string trunk = time.substr(0, pos);
  uint32_t sec, nsec;
  std::istringstream ss1(trunk);
  ss1 >> sec;

  std::string residuals = time.substr(pos1);
  std::istringstream ss2(residuals);
  ss2 >> nsec;
  nsec *= pow;
  return std::make_pair(sec, nsec);
}

// TODO: Though the optimization converges, the dense poses have many spikes.
TEST(SplineTest, DensifyPoses) {
  constexpr int kPoseSplineOrder = 4;
  constexpr int kBiasSplineOrder = 4;
  typedef bsplines::EuclideanBSpline<kPoseSplineOrder, 3,
                                     bsplines::NsecTimePolicy>::TYPE TestSpline;
  typedef bsplines::SO3BSpline<kPoseSplineOrder, bsplines::NsecTimePolicy>::TYPE
      TestSplineSO3;
  typedef bsplines::EuclideanBSpline<
      kBiasSplineOrder, 6, bsplines::NsecTimePolicy>::TYPE TestSplineBias;
  TestSpline splineT;
  TestSplineSO3 splineR;
  TestSplineBias splinebgba;

  std::vector<spline_time_t> times;
  std::vector<spline_time_t> keytimes;
  std::vector<spline_time_t> imutimes;
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      Rdata;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      Tdata;
  std::vector<TestSplineBias::point_t,
              Eigen::aligned_allocator<TestSplineBias::point_t>>
      bgbadata;
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      keyRdata;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      keyTdata;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      acc_data;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      gyro_data;
  std::string output_dir =
      "src/lie_splines/bsplines_ceres/test/data/densify_poses";
  std::string pose_path =
      "src/lie_splines/bsplines_ceres/test/data/densify_poses/scan_states.txt";
  std::string imu_path =
      "src/lie_splines/bsplines_ceres/test/data/densify_poses/imu.txt";
  std::string key_pose_path = "src/lie_splines/bsplines_ceres/test/data/"
                              "densify_poses/keyscan_poses.txt";
  std::ifstream infile(pose_path);
  if (!infile) {
    std::cerr << "Failed to open odometry file:" << pose_path << "."
              << std::endl;
    return;
  }
  spline_duration_t onesec = TestSpline::TimePolicy::getOne();
  std::string line;
  while (std::getline(infile, line)) {
    std::stringstream ss(line);
    std::string str;
    getline(ss, str, ' ');

    std::pair<uint32_t, uint32_t> ptime = parseTime(str);

    TestSplineSO3::point_t tempR;
    TestSpline::point_t tempT;
    Eigen::Vector3d tempVel;
    TestSplineBias::point_t tempbias;

    ss >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >>
        tempR[2] >> tempR[3];
    ss >> tempVel[0] >> tempVel[1] >> tempVel[2] >> tempbias[0] >>
        tempbias[1] >> tempbias[2] >> tempbias[3] >> tempbias[4] >> tempbias[5];

    spline_time_t t =
        (spline_time_t)ptime.first * onesec + (spline_time_t)ptime.second;
    times.emplace_back(t);
    Rdata.emplace_back(tempR.normalized());
    Tdata.emplace_back(tempT);
    bgbadata.emplace_back(tempbias);
  }
  infile.close();
  std::ifstream inkey(key_pose_path);
  if (!inkey) {
    std::cerr << "Failed to open key pose file:" << key_pose_path << "."
              << std::endl;
    return;
  }
  std::string keyline;
  while (std::getline(inkey, keyline)) {
    std::stringstream ss(keyline);
    std::string str;
    getline(ss, str, ' ');

    std::pair<uint32_t, uint32_t> ptime = parseTime(str);
    TestSplineSO3::point_t tempR;
    TestSpline::point_t tempT;
    ss >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >>
        tempR[2] >> tempR[3];
    spline_time_t t =
        (spline_time_t)ptime.first * onesec + (spline_time_t)ptime.second;
    keytimes.emplace_back(t);
    keyRdata.emplace_back(tempR.normalized());
    keyTdata.emplace_back(tempT);
  }
  inkey.close();
  std::ifstream in(imu_path);
  if (!in) {
    std::cerr << "Failed to open imu file: " << imu_path << "!" << std::endl;
    return;
  }
  std::string linestr;
  std::getline(in, linestr);
  while (std::getline(in, linestr)) {
    std::stringstream ss(linestr);
    std::string str;
    getline(ss, str, ' ');

    std::pair<uint32_t, uint32_t> ptime = parseTime(str);
    Eigen::Vector3d gyro;
    Eigen::Vector3d acc;
    ss >> gyro[0] >> gyro[1] >> gyro[2] >> acc[0] >> acc[1] >> acc[2];
    spline_time_t t =
        (spline_time_t)ptime.first * onesec + (spline_time_t)ptime.second;
    imutimes.emplace_back(t);
    acc_data.push_back(acc);
    gyro_data.push_back(gyro);
  }
  in.close();
  // initialize 50hz uniform bsplines R,T using odometry data
  int frequency = 50;
  spline_duration_t buffer = 2 * onesec / frequency;
  spline_time_t min_time = times[0] - buffer;
  spline_time_t max_time = times.back() + buffer;
  int numOfSegments = (max_time - min_time) * frequency / onesec;
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, times, Rdata, numOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, times, Tdata, numOfSegments);

  // initialize 20hz uniform biasspline using odometry data
  int biasKnotFrequency = 20;
  spline_duration_t bbuffer = 2 * onesec / biasKnotFrequency;
  spline_time_t bmin_time = times[0] - bbuffer;
  spline_time_t bmax_time = times.back() + bbuffer;
  int numOfSegmentsbias = (bmax_time - bmin_time) * biasKnotFrequency / onesec;
  bsplines::BSplineFitter<TestSplineBias>::initUniformSplineWithInterpolation(
      splinebgba, bmin_time, bmax_time, times, bgbadata, numOfSegmentsbias);
  spline_time_t minvalidtime = splineR.getMinTime();
  spline_time_t maxvalidtimeexclusive = splineR.getMaxTime();
  ::ceres::Problem problem;

  int count = 0;
  bsplines::ceres::RotationManifoldSimplified *so3manifold =
      new bsplines::ceres::RotationManifoldSimplified();
  for (TestSplineSO3::SegmentIterator iter = splineR.firstRelevantSegment();
       iter != splineR.end(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
  }
  SM_ASSERT_EQ(std::runtime_error, count, splineR.getNumControlVertices(),
      "Only need to add R spline control vertices to the problem, right?");
  count = 0;
  for (TestSpline::SegmentIterator iter = splineT.firstRelevantSegment();
       iter != splineT.end(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
  }
  SM_ASSERT_EQ(std::runtime_error, count, splineT.getNumControlVertices(),
       "Only need to add T spline control vertices to the problem, right?");
  count = 0;
  for (TestSplineBias::SegmentIterator iter = splinebgba.firstRelevantSegment();
       iter != splinebgba.end(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 6);
  }
  SM_ASSERT_EQ(std::runtime_error, count, splinebgba.getNumControlVertices(),
      "Only need to add bias spline control vertices to the problem, right?");

  for (size_t i = 0; i < keytimes.size(); i++) {
    spline_time_t measurementTime = keytimes[i];
    Eigen::Matrix<TestSpline::scalar_t, 3, 1> measured_pW = keyTdata[i];
    std::pair<PositionPriorFactor *, std::vector<double *>> res =
        addPositionPriorFactor(problem, splineT, measured_pW, measurementTime);
  }
  for (size_t i = 0; i < keytimes.size(); i++) {
    spline_time_t measurementTime = keytimes[i];
    Eigen::Quaterniond measured_qW(keyRdata[i][3], keyRdata[i][0],
                                   keyRdata[i][1], keyRdata[i][2]);
    std::pair<RotationPriorFactor *, std::vector<double *>> res =
        addRotationPriorFactor(problem, splineR, measured_qW, measurementTime);
  }

  for (size_t i = 0; i < times.size() - 1; i++) {
    spline_time_t measurementTimeCur = times[i];
    spline_time_t measurementTimeNext = times[i + 1];
    Eigen::Quaterniond measured_relrot;
    Eigen::Quaterniond qA(Rdata[i]);
    Eigen::Quaterniond qB(Rdata[i + 1]);
    measured_relrot = qA.conjugate() * qB;
    std::pair<RelativeRotationFactor *, std::vector<double *>> res =
        addRelativeRotationFactor(problem, splineR, measured_relrot,
                                  measurementTimeCur, measurementTimeNext);
  }

  for (size_t i = 0; i < times.size() - 1; i++) {
    spline_time_t measurementTimeCur = times[i];
    spline_time_t measurementTimeNext = times[i + 1];
    Eigen::Matrix<double, 3, 1> measured_relpos = Tdata[i + 1] - Tdata[i];
    std::pair<RelativePositionFactor *, std::vector<double *>> res =
        addRelativePositionFactor(problem, splineR, splineT, measured_relpos,
                                  measurementTimeCur, measurementTimeNext);
  }

  size_t delta = 4;
  std::cout << "add relative biases!" << std::endl;
  for (size_t i = 0; i < times.size() - delta; i += delta) {
    spline_time_t measurementTimeCur = times[i];
    spline_time_t measurementTimeNext = times[i + delta];

    Eigen::Matrix<double, 6, 1> measured_bgba;
    measured_bgba.setZero();
    std::pair<RelativeMotionFactor *, std::vector<double *>> res =
        addRelativeMotionFactor(problem, splinebgba, measured_bgba,
                                measurementTimeCur, measurementTimeNext);
  }

  size_t skip = 100;
  std::cout << "add accelfactors with skip " << skip << std::endl;
  for (size_t i = 0; i < acc_data.size(); i+=skip) {
    spline_time_t measurementTime = imutimes[i];
    if (measurementTime < minvalidtime ||
        measurementTime >= maxvalidtimeexclusive) {
      continue;
    }
    std::pair<AccelT *, std::vector<double *>> res = addAccelMeasurement(
        problem, splineR, splineT, splinebgba, measurementTime, acc_data[i]);
  }

  std::cout << "add gyro factors with skip " << skip << std::endl;
  for (size_t i = 0; i < gyro_data.size(); i+=skip) {
    spline_time_t measurementTime = imutimes[i];
    if (measurementTime < minvalidtime ||
        measurementTime >= maxvalidtimeexclusive) {
      continue;
    }

    std::pair<GyroT *, std::vector<double *>> res_gyro = addGyroMeasurement(
        problem, splineR, splinebgba, measurementTime, gyro_data[i]);
  }
  std::cout << "Start optimization..." << std::endl;
  optimize(problem);
  std::cout << "Finished optimization." << std::endl;

  std::ofstream out;
  std::string pathfile = output_dir + "/imu_poses.txt";
  out.open(pathfile, std::ios::out);
  if (!out) {
    std::cerr << "Failed to open output file: " << pathfile << "." << std::endl;
    return;
  }
  spline_time_t current = minvalidtime;
  spline_duration_t tinterval = onesec / 400;
  while (current < maxvalidtimeexclusive) {
    auto evaluatorR = splineR.template getEvaluatorAt<2>(current);
    auto evaluatorT = splineT.template getEvaluatorAt<2>(current);
    TestSplineSO3::point_t R = evaluatorR.eval();
    TestSpline::point_t t = evaluatorT.eval();
    size_t sec = current / onesec;
    size_t nsec = current % onesec;
    out << sec << "." << std::setw(9) << std::setfill('0') << nsec;
    out << " " << std::fixed << std::setprecision(6) << t[0] << " " << t[1]
        << " " << t[2];
    out << " " << std::fixed << std::setprecision(9) << R[0] << " " << R[1]
        << " " << R[2] << " " << R[3] << "\n";
    current += tinterval;
  }
  out.close();
}

} // namespace
