/**
 * @file   ReprojectionErrorTests.cpp
 * @author ShangJia Liu
 * @date   April 4 2023
 *
 * @brief  ReprojectionErrorTests on Euroc & tumvi datasets
 *
 *
 */
#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/ReprojectionFactors.hpp>
#include <bsplines_ceres/RotationManifold.h>
#include <sm/eigen/NumericalDiff.hpp>
#include <cmath>
#include <unordered_map>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <vio/VimapContainer.h>
#include <string>
#include <vector>
#include <algorithm>

#include <ceres/problem.h>
#include <ceres/solver.h>

namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef bsplines::EuclideanBSpline<4, 6, bsplines::NsecTimePolicy>::TYPE
    TestSplineBias;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using ReprojectionT = bsplines::ReprojectionFactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using AccelT =
    bsplines::AccelFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroT =
    bsplines::GyroFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using ImuBiasT =
    bsplines::ImuBiasFactor<TestSplineBias::SplineOrder, TestSplineBias::TimePolicy,
                          TestSplineBias::scalar_t>;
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
//通过比较数值解和解析解是否相等来判断雅可比的计算是否正确
void compareAnalyticAndNumeric(std::vector<double*> vec, ReprojectionT* RT, int totalvertices,int addedBlockR,int addedBlockT){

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
  Eigen::Matrix<double ,2 ,1>jacsTi;
  std::vector<double *> jacPointers(totalvertices + 1);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointers[i] = jacsR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR + addedBlockT; ++i) {
    jacPointers[i] = jacsT[i - addedBlockR].data();
  }
  jacPointers[totalvertices] = jacsTi.data();
  std::vector<
      Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>>
      jacsNumericR(addedBlockR);
  std::vector<
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>>
      jacsNumericT(addedBlockT);
  Eigen::Matrix<double ,2, 1> jacsNumericTi;
  std::vector<double *> jacPointersNumeric(totalvertices+1);
  for (int i = 0; i < addedBlockR; ++i) {
    jacPointersNumeric[i] = jacsNumericR[i].data();
  }
  for (int i = addedBlockR; i < addedBlockR+addedBlockT; ++i) {
    jacPointersNumeric[i] = jacsNumericT[i - addedBlockR].data();
  }
  jacPointersNumeric[totalvertices] = jacsNumericTi.data();
  RT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  RT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());
  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cout << "residual: " << residual << ", numeric: " << residualNumeric << ".\n";
  }
  for (int i = 0; i < addedBlockR; i++) {
    Eigen::Matrix<double, 2, 4> jacDiff = jacsR[i] - jacsNumericR[i];
    double maxColSum = jacDiff.lpNorm<1>();
    if (maxColSum > 1e-2) {
      std::cout << "rot jac " << i << " maxAbsColSum " << maxColSum
                << " residual: " << residual.transpose() << ".\n"
                << jacsR[i] << "\nnumeric\n"
                << jacsNumericR[i] << "\n";
    }
  }
  for (int i = 0; i < addedBlockT; i++) {
    Eigen::Matrix<double, 2, 3> jacDiff = jacsT[i] - jacsNumericT[i];
    double maxColSum = jacDiff.lpNorm<1>();
    if (maxColSum > 1e-2) {
      std::cout << "trans jac " << i << " maxAbsColSum " << maxColSum
                << " residual: " << residual.transpose() << ".\n"
                << jacsT[i] << "\nnumeric\n"
                << jacsNumericT[i] << "\n";
    }
  }
  Eigen::Matrix<double, 2, 1> jacDiff = jacsTi - jacsNumericTi;
  double maxColSum = jacDiff.lpNorm<1>();
  if(maxColSum > 1e-2){
    std::cout << "timeDelay jac " << " residual: " << residual.transpose() << ".\n"
                << jacsTi << "\nnumeric\n"
                << jacsNumericTi << "\n";
  }

}

std::pair<ReprojectionT *, std::vector<double *>> addReprojectionFactor(
    ceres::Problem &problem, TestSplineSO3 &splineR, TestSpline &splineT,
    double &sensorDelayBlock, Eigen::Vector3d &lmkBlock, 
    ::ceres::Manifold* rotationManifold, 
    ::ceres::LossFunction *lossFunction,
    Eigen::Matrix<double, 8, 1> intrinsics, int distortionModel, Eigen::Matrix<double, 3, 3> R_CB,
    Eigen::Matrix<double, 3, 1> p_CB, spline_time_t measurementTime,
    const Eigen::Vector2d &mz, double sigmaz) {
  ReprojectionT *RT(new ReprojectionT(measurementTime, mz, sigmaz, intrinsics, distortionModel, R_CB, p_CB,
                                      splineR, splineT, rotationManifold));
  // The buffer should be larger than the expected camera delay.
  spline_duration_t buffer(0.05e9);
  auto resb = splineR.clampTime(measurementTime - buffer);
  spline_time_t beginTimeR = resb.first;
  auto rese = splineR.clampTime(measurementTime + buffer);
  spline_time_t endTimeR = rese.first;
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(beginTimeR);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(endTimeR);

  auto restb = splineT.clampTime(measurementTime - buffer);
  spline_time_t beginTimeT = restb.first;
  auto reste = splineT.clampTime(measurementTime + buffer);
  spline_time_t endTimeT = reste.first;
  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(beginTimeT);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  tiT = splineT.getSegmentIterator(endTimeT);

  RT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItT,tiT);
  std::vector<double *> vec;
  auto end = tiR;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RT->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }

  auto endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (auto it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RT->AddParameterBlock(3);
    addedBlockT++;
    totalvertices++;
  }
  vec.emplace_back(&sensorDelayBlock);
  RT->AddParameterBlock(1);
  vec.emplace_back(lmkBlock.data());
  RT->AddParameterBlock(3);
  RT->SetNumResiduals(2);
  problem.AddResidualBlock(RT, lossFunction, vec);
  compareAnalyticAndNumeric(vec, RT, totalvertices, addedBlockR, addedBlockT);
  return std::make_pair(RT, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, TestSplineBias &splineB,
                    Eigen::Matrix<double, 4, 1> intrinsics, spline_time_t measurementTime,
                    const Eigen::Vector3d &ma, 
                    ::ceres::LossFunction *lossFunction) {
  AccelT *AT(new AccelT(measurementTime, ma,intrinsics, splineR, splineT, splineB));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);

  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  tiT = splineT.getSegmentIterator(measurementTime);

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));
  tiB = splineB.getSegmentIterator(measurementTime);

  AT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItT,tiT,
                            firstRelevantControlVertexItB,tiB, aid++,
                            splineT.getSplineOrder() + splineR.getSplineOrder() + splineB.getSplineOrder());
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(4);
    ++addedBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");

  TestSpline::SegmentIterator endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (TestSpline::SegmentIterator it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(3);
    addedBlockT++;
  }

  SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineT.getSplineOrder(),
               "unequal order blocks T");

  TestSplineBias::SegmentIterator endB = tiB;
  endB++;
  int addBlockBias = 0;
  for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != endB; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(6);
    ++addBlockBias;
  }
  if (addBlockBias != splineB.getSplineOrder()) {
    std::cerr << "unequal order block bias " << std::endl;
  }
  AT->SetNumResiduals(3);
  problem.AddResidualBlock(AT, lossFunction, vec);
  return std::make_pair(AT, vec);
}

std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,  TestSplineBias &splineB,
                    Eigen::Matrix<double, 4, 1> intrinsics,
                    spline_time_t measurementTime,
                    const Eigen::Vector3d &mw,
                    ::ceres::LossFunction *lossFunction) {
  GyroT *GT(new GyroT(measurementTime, mw,intrinsics, splineR, splineB));

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));
  tiB = splineB.getSegmentIterator(measurementTime);


  GT->setControlVertexRange(firstRelevantControlVertexItR,tiR,
                            firstRelevantControlVertexItB,tiB, gid++,
                            splineR.getSplineOrder() + splineB.getSplineOrder());
  std::vector<double *> vec;
  TestSplineSO3::SegmentIterator end = tiR;
  ++end;
  int addedBlocks = 0;
  for (TestSplineSO3::SegmentIterator it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(4);
    ++addedBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineR.getSplineOrder(),
               "unequal order blocks R");
  TestSplineBias::SegmentIterator endB = tiB;
  ++endB;
  addedBlocks = 0;
  for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != endB; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(6);
    ++addedBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineB.getSplineOrder(),
               "unequal order blocks bias");
  GT->SetNumResiduals(3);
  problem.AddResidualBlock(GT, lossFunction, vec);
  return std::make_pair(GT, vec);
}

std::pair<ImuBiasT *, std::vector<double *>>
addImuBiasMeasurement(ceres::Problem &problem, TestSplineBias &splineB,Eigen::Matrix<double, 4, 1> intrinsics,
                   double& splineFrequency, spline_time_t measurementTime) {
  ImuBiasT *IT(new ImuBiasT(measurementTime,intrinsics,splineFrequency, splineB));

  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));
  tiB = splineB.getSegmentIterator(measurementTime);


  IT->setControlVertexRange(firstRelevantControlVertexItB,tiB);
  std::vector<double *> vec;
  TestSplineBias::SegmentIterator end = tiB;
  ++end;
  int addedBlocks = 0;
  for (TestSplineBias::SegmentIterator it = firstRelevantControlVertexItB; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    IT->AddParameterBlock(6);
    ++addedBlocks;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlocks, splineB.getSplineOrder(),
               "unequal order blocks bias");
  IT->SetNumResiduals(6);
  problem.AddResidualBlock(IT, NULL, vec);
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
      &rlist) {
  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, 0.017);
  std::normal_distribution<double> trans_distribution(0, 0.02);
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    //double noise = rot_distribution(generator);
    double noise = 0;
    Eigen::Matrix<double, 3, 1> delta;
    TestSplineSO3::point_t q = vmap->vertices()[i].q_WS_.coeffs();
    delta[0] = noise;
    delta[1] = noise;
    delta[2] = noise;
    Eigen::Matrix<double, 4, 1> qplus;
    qplus = hamilton::qplus(hamilton::axisAngle2quat(delta), q);
    qplus.normalize();
    qlist.emplace_back(qplus);
  }

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    //double noise = trans_distribution(generator);
    double noise = 0;
    TestSpline::point_t t = vmap->vertices()[i].p_WS_;
    t[0] += noise;
    t[1] += noise;
    t[2] += noise;
    rlist.emplace_back(t);
  }
}

void initUniformSpline(const std::vector<time_t> &t,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &qlist,
  const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &rlist, int numberOfSegments, TestSplineSO3 &splineR, TestSpline &splineT) {
  time_t buffer = 5e8;
  time_t min_time = t[0] - buffer;
  time_t max_time = t[t.size() - 1] + buffer;
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, t, qlist, numberOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, t, rlist, numberOfSegments);
}
void initNonUniformSpline(const std::vector<time_t> &times,std::vector<time_t> starttoendValidKnots,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &qlist,
    const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &rlist, TestSplineSO3 &splineR, TestSpline &splineT) {
    bsplines::DeltaFreeKnotGenerator<TestSplineSO3::TimePolicy> knotGeneratorR(4,starttoendValidKnots);
    bsplines::DeltaFreeKnotGenerator<TestSpline::TimePolicy> knotGeneratorT(4,starttoendValidKnots);
    bsplines::BSplineFitter<TestSplineSO3>::initSplineWithInterpolation(
        splineR, knotGeneratorR, times, qlist);
    bsplines::BSplineFitter<TestSpline>::initSplineWithInterpolation(
        splineT, knotGeneratorT, times, rlist);
    std::cout<<"Nonuniform spline initializition done!"<<std::endl;
}

void addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, ceres::RotationManifold *so3manifold,
                         TestSpline &splineT) {
  int count = 0;
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
  }
  for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
  }
}

void addSensorDelayBlock(ceres::Problem &problem, double &sensorDelayBlock, bool fixed) {
  problem.AddParameterBlock(&sensorDelayBlock, 1);
  if (fixed)
    problem.SetParameterBlockConstant(&sensorDelayBlock);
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

void addCameraObservations(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,ceres::Problem &problem,
                            TestSplineSO3 &splineR, TestSpline &splineT, double &sensorDelayBlock, double simulatedCameraDelay,
                            ::ceres::Manifold *rotationManifold, ::ceres::LossFunction *lossFunction, 
                            std::vector<std::shared_ptr<Eigen::Vector3d>>& landmarkParamBlocks,Eigen::Matrix<double, 8, 1> intrinsics_left,
                            Eigen::Matrix<double,8,1> intrinsics_right, int distortionModel, Eigen::Matrix<double, 3, 3> R_CB_left,
                            Eigen::Matrix<double, 3, 1> p_CB_left, Eigen::Matrix<double, 3, 3> R_CB_right,
                            Eigen::Matrix<double, 3, 1> p_CB_right, double sigmaz) {
    bool is_mono = true;
    if(vmap->numberCameras() == 2) is_mono = false;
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
    for (size_t i = 0; i < vmap->validKeypoints().size(); ++i) {
      // i enumerates the frames of the left camera in the mono case, 
      // i enumerates the frames of the left and the right camera in the stereo case.
      spline_time_t measurementTime;
      if (!is_mono) {
        measurementTime = times[i/2];
      } else {
        measurementTime = times[i];
      }
      measurementTime += sensorDelayNs;
      //判断一个 landmark是否在同一帧的同一frame中被观测到了两次，如果是则剔除。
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
                                      *landmarkParamBlocks[k], rotationManifold, lossFunction, 
                                      intrinsics_left, distortionModel, R_CB_left, p_CB_left, measurementTime,
                                      mz, sigmaz);
            uniqueObs++;
        } else {
            std::pair<ReprojectionT *, std::vector<double *>> res =
                addReprojectionFactor(problem, splineR, splineT, sensorDelayBlock,
                                      *landmarkParamBlocks[k], rotationManifold, lossFunction, 
                                      intrinsics_right, distortionModel, R_CB_right, p_CB_right, measurementTime,
                                      mz, sigmaz);
            uniqueObs++;
        }
      }
    }
    std::cout << "Discard " << dupObs << " duplicate observations, keep "
              << uniqueObs << " unique observations." << std::endl;
}

void addAccelFactors(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,std::vector<spline_time_t> imu_t,
                     ceres::Problem &problem,TestSplineSO3 &splineR, TestSpline &splineT,TestSplineBias &splineB,
                     Eigen::Matrix<double,4,1> intrinsics_imu,
                     std::vector<std::shared_ptr<Eigen::Vector3d>>& accbiasArray,
                     ::ceres::LossFunction *lossFunction){
    time_t min_time = times[0];
    time_t max_time = times[times.size() - 1];
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imu_t[i];
      if (measurementTime < min_time || measurementTime > max_time) {
        continue;
      }
      std::shared_ptr<Eigen::Vector3d> ma(new Eigen::Vector3d());
      (*ma)[0] = vmap->imuData()[i].a_[0];
      (*ma)[1] = vmap->imuData()[i].a_[1];
      (*ma)[2] = vmap->imuData()[i].a_[2];
      std::shared_ptr<Eigen::Vector3d> accbias(new Eigen::Vector3d());
      (*accbias)[0] = 0;
      (*accbias)[1] = 0;
      (*accbias)[2] = 0;
      accbiasArray.emplace_back(accbias);
      std::pair<AccelT *, std::vector<double *>> res =
          addAccelMeasurement(problem, splineR, splineT,splineB, intrinsics_imu,measurementTime, *ma, lossFunction);
    }
}

void addGyroFactors(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,std::vector<spline_time_t> imu_t,
                     ceres::Problem &problem,TestSplineSO3 &splineR,TestSplineBias &splineB,
                     Eigen::Matrix<double,4,1> intrinsics_imu,
                     std::vector<std::shared_ptr<Eigen::Vector3d>>& gyrobiasArray, ::ceres::LossFunction *lossFunction){
    time_t min_time = times[0];
    time_t max_time = times[times.size() - 1];
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      spline_time_t measurementTime = imu_t[i];
      if (measurementTime < min_time || measurementTime > max_time) {
        continue;
      }
      std::shared_ptr<Eigen::Vector3d> mw(new Eigen::Vector3d());
      (*mw)[0] = vmap->imuData()[i].w_[0];
      (*mw)[1] = vmap->imuData()[i].w_[1];
      (*mw)[2] = vmap->imuData()[i].w_[2];

      std::shared_ptr<Eigen::Vector3d> gyrobias(new Eigen::Vector3d());
      (*gyrobias)[0] = 0;
      (*gyrobias)[1] = 0;
      (*gyrobias)[2] = 0;
      gyrobiasArray.emplace_back(gyrobias);
      std::pair<GyroT *, std::vector<double *>> res_gyro =
          addGyroMeasurement(problem,splineR,splineB, intrinsics_imu, measurementTime, *mw, lossFunction);
    }
}
void addImuBiasFactors(std::vector<time_t> times,
                     ceres::Problem &problem,TestSplineBias &splineB, double splineFrequency,
                     Eigen::Matrix<double,4,1> intrinsics_imu){
    time_t min_time = times[0];
    time_t max_time = times[times.size() - 1];
    std::vector<time_t> biasTime;
    time_t current = min_time;
    biasTime.emplace_back(current);
    while(current + 1e9/splineFrequency <= max_time){
        current += 1e9/splineFrequency;
        biasTime.emplace_back(current);
    }
    for (size_t i = 0; i < biasTime.size(); i++) {
      spline_time_t measurementTime = biasTime[i];
      std::pair<ImuBiasT *, std::vector<double *>> res_gyro =
          addImuBiasMeasurement(problem,splineB, intrinsics_imu, splineFrequency, measurementTime);
    }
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

void initImuParams(std::string imuParamFile,Eigen::Matrix<double, 4, 1> &intrinsics_imu) {
  std::ifstream in(imuParamFile);
  std::string line;
  getline(in,line);//jump the first row
  while(getline(in,line)){
      std::stringstream ss(line);
      for(int i = 0 ; i < 4; ++i){
        ss >> intrinsics_imu(i,0);
      }
  }
  in.close();
}
void saveResults(std::shared_ptr<vio::VimapContainer> vmap, std::string save_name, std::vector<time_t> times, TestSplineSO3 &splineR, TestSpline &splineT){
    std::ofstream outcsv1;
    outcsv1.open(save_name, std::ios::out);
    if (!outcsv1) {
      std::cout << "文件打开失败！" << std::endl;
    }
    outcsv1 << std::fixed;

    for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
      auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      outcsv1 << times[i] * 1e-9  << " ";
      outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3];
      outcsv1 << std::endl;
    }
    outcsv1.close();
}
//计算相邻两帧图像之间的平均光流矢量
Eigen::Vector2d computeAverageOpticFlow(std::shared_ptr<vio::VimapContainer> vmap, int currentVertex){
    int nextVertex = currentVertex + 1;
    Eigen::Vector2d averageOpticFlow(0.0,0.0);
    //假设数据集只有一个frame，因为需要验证不均匀B样条可以解决退化运动场景的EuRoC数据集只有一个frame
    //construct a map in the next vertex: lmid -> keypoint id
    std::unordered_map<int,int> Xid2Keypointid;
    for (size_t i = 0; i < vmap->validKeypoints()[nextVertex].corners.size(); i++) {
        int lmid = vmap->validKeypoints()[nextVertex].corner_ids[i];
        Xid2Keypointid[lmid] = i;
    }
    std::vector<std::pair<Eigen::Vector2d,Eigen::Vector2d>> matchedKeypoints;
    for (size_t i = 0; i < vmap->validKeypoints()[currentVertex].corners.size(); i++){
        Eigen::Vector2d mzCurrent = vmap->validKeypoints()[currentVertex].corners[i];
        int lmid = vmap->validKeypoints()[currentVertex].corner_ids[i];
        if(Xid2Keypointid.find(lmid) == Xid2Keypointid.end())continue;
        Eigen::Vector2d mzNext = vmap->validKeypoints()[nextVertex].corners[Xid2Keypointid[lmid]];
        std::pair<Eigen::Vector2d,Eigen::Vector2d> matchedKeypoint(mzCurrent,mzNext);
        matchedKeypoints.emplace_back(matchedKeypoint);
    }
    int num = matchedKeypoints.size();
    //compute the average optic flow
    for (int i = 0; i < num; i++){
        Eigen::Vector2d mzCurrent = matchedKeypoints[i].first;
        Eigen::Vector2d mzNext = matchedKeypoints[i].second;
        Eigen::Vector2d opticflow = mzNext - mzCurrent;
        averageOpticFlow[0] += opticflow[0];
        averageOpticFlow[1] += opticflow[1];
    }
    if(num == 0) return averageOpticFlow;
    averageOpticFlow[0] /= num;
    averageOpticFlow[1] /= num;
    return averageOpticFlow;
}

void adaptiveChooseKnots(std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> times, std::vector<time_t>& starttoendValidKnots,
                         int knotFrequency){
    //首先计算所有数据中前后相邻两帧中的平均光流
    std::vector<double> averageOpticFlows;
    for(size_t i = 0; i < times.size() -1; ++i){
        Eigen::Vector2d opticFlow = computeAverageOpticFlow(vmap,i);
        double p = sqrt(opticFlow[0]*opticFlow[0] + opticFlow[1]*opticFlow[1]);
        double delta = (times[i+1] - times[i])*1e-9;
        p /= delta;
        averageOpticFlows.emplace_back(p);
    }
    //计算90分位作为阈值
    std::sort(averageOpticFlows.begin(),averageOpticFlows.end());
    double threshold = averageOpticFlows[int(averageOpticFlows.size()*0.1)];
    //double threshold = -1.0;
    for(size_t i = 0; i < times.size() - 1; ++i){
        time_t currentTime = times[i];
        starttoendValidKnots.emplace_back(currentTime);
        time_t nextTime = times[i+1];
        time_t delta = (nextTime - currentTime);
        Eigen::Vector2d opticFlow = computeAverageOpticFlow(vmap,i);
        double p = sqrt(opticFlow[0]*opticFlow[0] + opticFlow[1]*opticFlow[1]);
        size_t numOfKnots = size_t(delta*1e-9*knotFrequency);
        if(p < threshold){
            spline_time_t validknot = currentTime + int(delta/2);
            starttoendValidKnots.emplace_back(validknot);
        }
        else{
            for(size_t j = 1; j <= numOfKnots; ++j){
                spline_time_t validknot = currentTime + int(1e9/knotFrequency)*j;
                starttoendValidKnots.emplace_back(validknot);
            }
        }
    }
    starttoendValidKnots.emplace_back(times[times.size()-1]);
    std::cout<<"number of nonuniform knots is:"<<starttoendValidKnots.size()<<std::endl;
}

void visualOpt(const std::string &vimapFolder,const std::string &cameraParamFile, 
        int distortionModel,
        int initialKnotFrequency, bool uniform, bool autodiff) {
    std::cout << "vimapFolder: " << vimapFolder << "\ncameraParamFile: " << cameraParamFile
              << ", distortionModel " << distortionModel
              << "\ninitialKnotFrequency " << initialKnotFrequency
              << ", uniform bsplines? " << uniform << ", autodiff mode? " << autodiff << std::endl;
    srand(47);
    double sigmaz = 1.2;
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::vector<spline_time_t> times;
    loadData(vimapFolder, vmap, times);

    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>>
        qlist;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>>
        rlist;
    getInitialNoisyPoses(vmap,qlist,rlist);
    TestSplineSO3 splineR;
    TestSpline splineT;
    int numberOfSegments = int((times[times.size()-1] - times[0]) * initialKnotFrequency * 1e-9);
    std::cout<<"number of proposal segments:"<<numberOfSegments<<std::endl;
    std::string save_name;
    if (uniform) {
    	initUniformSpline(times, qlist, rlist, numberOfSegments, splineR, splineT);
	    save_name = "vertices_after_optimization_stereo_uniform.txt";
    } else {
    	std::vector<time_t> starttoendValidKnots;
	    adaptiveChooseKnots(vmap,times,starttoendValidKnots,initialKnotFrequency);
	    initNonUniformSpline(times,starttoendValidKnots,qlist,rlist,splineR,splineT);
	    save_name = "vertices_after_optimization_stereo_nonuniform.txt";
    }

    ceres::Problem problem;
    ::ceres::Manifold *rotationManifold = nullptr;
    if (autodiff) {
      rotationManifold = new ceres::EigenQuaternionManifold();
    } else {
      rotationManifold = new ceres::RotationManifold();
    }
    ceres::LossFunction *lossFunction(new ceres::CauchyLoss(1.0));
    double initSensorDelay = 0.0;
    double simulatedSensorDelay = 0.0;
    double sensorDelayBlock = initSensorDelay;
    ceres::RotationManifold *so3manifold = new ceres::RotationManifold();
    std::vector<std::shared_ptr<Eigen::Vector3d>> landmarkParamBlocks;
    for(size_t i = 0; i < vmap->landmarks().size(); ++i){
        std::shared_ptr<Eigen::Vector3d> pointW(new Eigen::Vector3d());
        (*pointW)[0] = vmap->landmarks()[i].position[0];
        (*pointW)[1] = vmap->landmarks()[i].position[1];
        (*pointW)[2] = vmap->landmarks()[i].position[2];
        landmarkParamBlocks.emplace_back(pointW);
    }

    addParameterBlocks(problem, splineR, so3manifold, splineT);
    addSensorDelayBlock(problem, sensorDelayBlock, true);
    addLandmarkBlocks(problem, landmarkParamBlocks, false);
    Eigen::Matrix<double, 3, 3> R_CB_left;
    Eigen::Matrix<double, 3, 1> p_CB_left;
    Eigen::Matrix<double, 8, 1> intrinsics_left;
    Eigen::Matrix<double, 3, 3> R_CB_right;
    Eigen::Matrix<double, 3, 1> p_CB_right;
    Eigen::Matrix<double, 8, 1> intrinsics_right;
    initCameraParams(cameraParamFile, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);

    addCameraObservations(vmap,times,problem,splineR,splineT,sensorDelayBlock, simulatedSensorDelay, 
                          rotationManifold, lossFunction,
                          landmarkParamBlocks,intrinsics_left,intrinsics_right, distortionModel,
                          R_CB_left,p_CB_left,R_CB_right,p_CB_right, sigmaz);
    std::cout << "Optimizing the problem..." << std::endl;
    optimize(problem);

    saveResults(vmap,save_name,times,splineR,splineT);
}

TEST(ReprojectionErrorTestSuite, UniformVsNonuniform) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/tum_vi.txt";
  int distortionModel = 1;

  // TODO(jhuai): The optimization resulting trajectories for tumvi room1 have many spikes despite ceres reported convergence.
  // The trajectories for euroc mh_01 look good.
  visualOpt(vimapFolder, cameraParamFile, distortionModel, 20, false, false);
  visualOpt(vimapFolder, cameraParamFile, distortionModel, 20, true, false);

  vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01";
  cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc.txt";
  distortionModel = 0;
  visualOpt(vimapFolder, cameraParamFile, distortionModel, 20, false, false);
  visualOpt(vimapFolder, cameraParamFile, distortionModel, 20, true, false);
}

// TODO(jhuai): The optimization resulting trajectories for both euroc mh_01 and tumvi room1 look good, 
// but the uniform case does not converge.
void visualIneritialOpt(
  const std::string &vimapFolder, const std::string &cameraParamFile, const std::string &imuParamFile,
  int distortionModel, int initialKnotFrequency, bool uniform, bool autodiff) {
  std::cout << "vimapFolder " << vimapFolder << "\n";
  std::cout << "CameraParamFile" << cameraParamFile << "\n";
  std::cout << "ImuParamFile" << imuParamFile << "\n";
  std::cout << "distortion model " << distortionModel << "\n";
  std::cout << "Uniform bsplines? " << uniform << ", autodiff mode? " << autodiff << std::endl;
  srand(47);
  double sigmaz = 1.2;
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<spline_time_t> times;
  loadData(vimapFolder, vmap, times);
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      qlist;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      rlist;
  getInitialNoisyPoses(vmap,qlist,rlist);
  TestSplineSO3 splineR;
  TestSpline splineT;
  TestSplineBias splinebabg;
  int numberOfSegments = int((times[times.size()-1] - times[0]) * initialKnotFrequency * 1e-9);
  std::string save_name = "vertices_after_optimization_stereo_inertial_nonuniform.txt";
  if (uniform) {
    initUniformSpline(times, qlist, rlist, numberOfSegments, splineR, splineT);
    save_name = "vertices_after_optimization_stereo_inertial_uniform.txt";
  } else {
    std::vector<time_t> starttoendValidKnots;
    adaptiveChooseKnots(vmap,times,starttoendValidKnots,initialKnotFrequency);
    initNonUniformSpline(times,starttoendValidKnots,qlist,rlist,splineR,splineT);
    save_name = "vertices_after_optimization_stereo_inertial_nonuniform.txt";
  }
  std::cout<<"numberOfSegments:"<<numberOfSegments<<std::endl;
  // initialize 10hz uniform biasspline using odometry data
  int biasfrequency = 10;
  spline_duration_t onesec = TestSpline::TimePolicy::getOne();
  spline_duration_t bbuffer = 2 * onesec / biasfrequency;
  spline_time_t bmin_time = times[0] - bbuffer;
  spline_time_t bmax_time = times.back() + bbuffer;
  int numOfSegmentsbias = (bmax_time - bmin_time) * biasfrequency / onesec;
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
      splinebabg, bmin_time, bmax_time, times, babgdata, numOfSegmentsbias);

  ceres::Problem problem;
  ::ceres::Manifold *rotationManifold = nullptr;
  if (autodiff) {
    rotationManifold = new ceres::EigenQuaternionManifold();
  } else {
    rotationManifold = new ceres::RotationManifold();
  }
  ceres::LossFunction *lossFunction(new ceres::CauchyLoss(1.0));
  ceres::LossFunction *huberLoss(new ceres::HuberLoss(2.0));
  double initSensorDelay = 0.0;
  double simulatedCameraDelay = 0.1;
  double sensorDelayBlock = initSensorDelay;
  ceres::RotationManifold *so3manifold =
      new ceres::RotationManifold();
  std::vector<std::shared_ptr<Eigen::Vector3d>> landmarkParamBlocks;
  for(size_t i = 0; i < vmap->landmarks().size(); ++i){
      std::shared_ptr<Eigen::Vector3d> pointW(new Eigen::Vector3d());
      (*pointW)[0] = vmap->landmarks()[i].position[0];
      (*pointW)[1] = vmap->landmarks()[i].position[1];
      (*pointW)[2] = vmap->landmarks()[i].position[2];
      landmarkParamBlocks.emplace_back(pointW);
  }
  addParameterBlocks(problem, splineR, so3manifold, splineT);
  addSensorDelayBlock(problem, sensorDelayBlock, false);
  addLandmarkBlocks(problem, landmarkParamBlocks, false);

  Eigen::Matrix<double, 3, 3> R_CB_left;
  Eigen::Matrix<double, 3, 1> p_CB_left;
  Eigen::Matrix<double, 8, 1> intrinsics_left;
  Eigen::Matrix<double, 3, 3> R_CB_right;
  Eigen::Matrix<double, 3, 1> p_CB_right;
  Eigen::Matrix<double, 8, 1> intrinsics_right;
  Eigen::Matrix<double, 4, 1> intrinsics_imu;
  initCameraParams(cameraParamFile, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);
  initImuParams(imuParamFile,intrinsics_imu);
  addCameraObservations(vmap,times,problem,splineR,splineT,sensorDelayBlock, simulatedCameraDelay, 
                        rotationManifold, lossFunction,
                        landmarkParamBlocks,intrinsics_left,intrinsics_right, distortionModel,
                        R_CB_left,p_CB_left,R_CB_right,p_CB_right, sigmaz);

  std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
  std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;
  std::vector<spline_time_t> imu_t;
  for (size_t i = 0; i < vmap->imuData().size(); i++) {
    imu_t.push_back((int64_t)vmap->imuData()[i].sec_ * onesec + (int64_t)vmap->imuData()[i].nsec_);
  }
  addAccelFactors(vmap,times,imu_t,problem,splineR,splineT,splinebabg,intrinsics_imu,accbiasArray, huberLoss);
  addGyroFactors(vmap,times,imu_t,problem,splineR,splinebabg,intrinsics_imu,gyrobiasArray, huberLoss);
  addImuBiasFactors(times,problem,splinebabg,biasfrequency,intrinsics_imu);
  std::cout << "Optimizing problem..." << std::endl;
  optimize(problem);
  std::cout << "Estimated sensor delay:" << sensorDelayBlock << ", expected " << simulatedCameraDelay << std::endl;
  saveResults(vmap,save_name,times,splineR,splineT);
}

TEST(StereoInertialTestSuite, NonUniformSpline) {
  std::string vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_tumviroom1";
  std::string cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/tum_vi.txt";
  std::string imuParamFile = "src/lie_splines/bsplines_ceres/test/data/tum_vi_imu.txt";
  int distortionModel = 1;
  int initialKnotFrequency = 20;
  visualIneritialOpt(vimapFolder, cameraParamFile, imuParamFile, distortionModel, initialKnotFrequency, true, false);
  visualIneritialOpt(vimapFolder, cameraParamFile, imuParamFile, distortionModel, initialKnotFrequency, false, false);

  vimapFolder = "src/lie_splines/bsplines_ceres/test/data/maplab_eurocmh01";
  cameraParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc.txt";
  imuParamFile = "src/lie_splines/bsplines_ceres/test/data/euroc_imu.txt";
  distortionModel = 0;
  visualIneritialOpt(vimapFolder, cameraParamFile, imuParamFile, distortionModel, initialKnotFrequency, true, false);
  visualIneritialOpt(vimapFolder, cameraParamFile, imuParamFile, distortionModel, initialKnotFrequency, false, false);
}
