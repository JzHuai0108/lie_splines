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
//#include <bsplines_ceres/SO3RelMotion.hpp>
#include <bsplines_ceres/ReprojectionFactors.hpp>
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
namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef bsplines::EuclideanBSpline<4, 6, bsplines::NsecTimePolicy>::TYPE
    TestSplineBias;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using ReprojectionT = bsplines::Reprojectionfactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using AccelT =
    bsplines::Accelfactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroT =
    bsplines::Gyrofactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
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
void compareAnalyticAndNumeric(std::vector<double*> vec, ReprojectionT* RT, int totalvertices){

  Eigen::Vector2d residual;
  Eigen::Vector2d residualNumeric;

  std::vector<
      Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>>
      jacsR(4);
  std::vector<
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>>
      jacsT(4);
  std::vector<double *> jacPointers(totalvertices);
  for (int i = 0; i < 4; ++i) {
    jacPointers[i] = jacsR[i].data();
  }
  for (int i = 4; i < 8; ++i) {
    jacPointers[i] = jacsT[i - 4].data();
  }
  std::vector<
      Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>>
      jacsNumericR(4);
  std::vector<
      Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>>
      jacsNumericT(4);
  std::vector<double *> jacPointersNumeric(totalvertices);
  for (int i = 0; i < 4; ++i) {
    jacPointersNumeric[i] = jacsNumericR[i].data();
  }
  for (int i = 4; i < 8; ++i) {
    jacPointersNumeric[i] = jacsNumericT[i - 4].data();
  }

  RT->Evaluate(&vec[0], residual.data(), jacPointers.data());
  RT->EvaluateNumericJacobian(&vec[0], residualNumeric.data(),
                                  jacPointersNumeric.data());
  if (!(residual - residualNumeric).isMuchSmallerThan(1, 1e-3)) {
    std::cout << "residual: " << residual << ", numeric: " << residualNumeric << ".\n";
  }
  for (int i = 0; i < 4; i++) {
    Eigen::Matrix<double, 2, 4> jacDiff = jacsR[i] - jacsNumericR[i];
    double maxColSum = jacDiff.lpNorm<1>();
    if (maxColSum > 1e-2) {
      std::cout << "rot jac " << i << " maxAbsColSum " << maxColSum
                << " residual: " << residual.transpose() << ".\n"
                << jacsR[i] << "\nnumeric\n"
                << jacsNumericR[i] << "\n";
    }
  }
  for (int i = 0; i < 4; i++) {
    Eigen::Matrix<double, 2, 3> jacDiff = jacsT[i] - jacsNumericT[i];
    double maxColSum = jacDiff.lpNorm<1>();
    if (maxColSum > 1e-2) {
      std::cout << "trans jac " << i << " maxAbsColSum " << maxColSum
                << " residual: " << residual.transpose() << ".\n"
                << jacsT[i] << "\nnumeric\n"
                << jacsNumericT[i] << "\n";
    }
  }
}

std::pair<ReprojectionT *, std::vector<double *>> addReprojectionFactor(
    ceres::Problem &problem, TestSplineSO3 &splineR, TestSpline &splineT,
    double &sensorDelay, Eigen::Vector3d &vectorX,
    Eigen::Matrix<double, 8, 1> intrinsics, Eigen::Matrix<double, 3, 3> R_CB,
    Eigen::Matrix<double, 3, 1> p_CB, spline_time_t measurementTime,
    const Eigen::Vector2d &mz, int distortionModel) {
  ReprojectionT *RT(new ReprojectionT(measurementTime, mz, intrinsics, R_CB, p_CB,
                                      splineR, splineT,distortionModel));
  // consider the time delay of the sensor
  spline_duration_t delay(sensorDelay);
  spline_time_t t = measurementTime + delay;
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(t);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(t);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  // spline2条，一条表示R，一条表示T。
  RT->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItT);
  std::vector<double *> vec;
  //首先处理RSpline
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
  SM_ASSERT_EQ(std::runtime_error, addedBlockR, 4, "unequal order blocks R!");
  //然后处理Tspline
  auto endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (auto it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RT->AddParameterBlock(3);
    addedBlockT++;
    totalvertices++;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlockT, 4, "unequal order blocks T!");
  vec.emplace_back(&sensorDelay);
  RT->AddParameterBlock(1);
  vec.emplace_back(vectorX.data());
  RT->AddParameterBlock(3);
  RT->SetNumResiduals(2);
  RT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      RT, /*NULL,*/
      RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL, vec);
  problem.SetParameterBlockConstant(&sensorDelay);
  problem.SetParameterBlockConstant(vectorX.data());
  //通过比较数值解和解析解是否相等来判断雅可比的计算是否正确
  //compareAnalyticAndNumeric(vec, RT, totalvertices);
  return std::make_pair(RT, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, TestSplineBias &splineB,double& sensorDelay, spline_time_t measurementTime,
                    const Eigen::Vector3d &ma) {
  spline_duration_t delay(sensorDelay);
  spline_time_t t = measurementTime + delay;
  AccelT *AT(new AccelT(t, ma, splineR, splineT, splineB));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(t);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(t);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(t);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));

  AT->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItT,
                            firstRelevantControlVertexItB, aid++,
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
  vec.emplace_back(&sensorDelay);
  AT->AddParameterBlock(1);
  AT->SetNumResiduals(3);
  AT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      AT, AT->cauchyLossFunctionPtr_ ? AT->cauchyLossFunctionPtr_ : NULL, vec);
  problem.SetParameterBlockConstant(&sensorDelay);
  return std::make_pair(AT, vec);
}

std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,  TestSplineBias &splineB,
                   double& sensorDelay, spline_time_t measurementTime,
                    const Eigen::Vector3d &mw) {
  spline_duration_t delay(sensorDelay);
  spline_time_t t = measurementTime + delay;
  GyroT *GT(new GyroT(t, mw, splineR, splineB));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(t);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(t);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));

  GT->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItB, gid++,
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
  vec.emplace_back(&sensorDelay);
  GT->AddParameterBlock(1);
  GT->SetNumResiduals(3);
  GT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      GT, GT->cauchyLossFunctionPtr_ ? GT->cauchyLossFunctionPtr_ : NULL, vec);
  problem.SetParameterBlockConstant(&sensorDelay);
  return std::make_pair(GT, vec);
}

} // namespace

void loadData(const std::string &folder,
              std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> &t) {
  vmap->loadVimapFromFolder(folder);
  vmap->check();

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    t.push_back(vmap->vertices()[i].time_ns);
  }
}
void addError(std::shared_ptr<vio::VimapContainer> vmap,
    std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT) {
  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, 0.017);
  std::normal_distribution<double> trans_distribution(0, 0.02);
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    //double noise = rot_distribution(generator);
    double noise = 0;
    Eigen::Matrix<double, 3, 1> delta;
    TestSplineSO3::point_t r = vmap->vertices()[i].q_WS_.coeffs();
    delta[0] = noise;
    delta[1] = noise;
    delta[2] = noise;
    Eigen::Matrix<double, 4, 1> Rplus;
    Rplus = hamilton::qplus(hamilton::axisAngle2quat(delta), r);
    Rplus.normalize();
    tempR.emplace_back(Rplus);
  }

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    //double noise = trans_distribution(generator);
    double noise = 0;
    TestSpline::point_t t = vmap->vertices()[i].p_WS_;
    t[0] += noise;
    t[1] += noise;
    t[2] += noise;
    tempT.emplace_back(t);
  }
}

void initUniformSpline(const std::vector<time_t> &t,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
  const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT, int numberOfSegments, TestSplineSO3 &splineR, TestSpline &splineT) {
  time_t buffer = 3e8;
  time_t min_time = t[0] - buffer;
  time_t max_time = t[t.size() - 1] + buffer;
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, t, tempR, numberOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, t, tempT, numberOfSegments);
}
void initNonUniformSpline(const std::vector<time_t> &times,std::vector<time_t> starttoendValidKnots,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
    const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT, TestSplineSO3 &splineR, TestSpline &splineT) {
    bsplines::DeltaFreeKnotGenerator<TestSplineSO3::TimePolicy> knotGeneratorR(4,starttoendValidKnots);
    bsplines::DeltaFreeKnotGenerator<TestSpline::TimePolicy> knotGeneratorT(4,starttoendValidKnots);
    bsplines::BSplineFitter<TestSplineSO3>::initSplineWithInterpolation(
        splineR, knotGeneratorR, times, tempR);
    bsplines::BSplineFitter<TestSpline>::initSplineWithInterpolation(
        splineT, knotGeneratorT, times, tempT);
    std::cout<<"Nonuniform spline initializition done!"<<std::endl;
}

void addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, bsplines::RotationLocalParamization *so3manifold,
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
bool checkReprojectionError(Eigen::Vector2d mz,std::shared_ptr<Eigen::Vector3d> VectorX,
                            TestSplineSO3::point_t R,TestSpline::point_t T,
                            Eigen::Matrix<double, 3, 3> R_CB, Eigen::Matrix<double, 3, 1> p_CB,
                            Eigen::Matrix<double, 8, 1> intrinsics){
    //calculate the reprojection error:
    double u = mz[0];
    double v = mz[1];
    Eigen::Matrix<double,3,1> vectorX ;
    vectorX[0] = (*VectorX)[0];
    vectorX[1] = (*VectorX)[1];
    vectorX[2] = (*VectorX)[2];
    Eigen::Quaterniond q_WB(R);
    Eigen::Matrix<double, 3, 3> R_WB = q_WB.toRotationMatrix();
    Eigen::Matrix<double,3,1> p_WB = T;
    Eigen::Matrix<double, 3, 3> R_BW = R_WB.transpose();
    Eigen::Matrix<double, 3, 1> p_BX_W = vectorX - p_WB;
    Eigen::Matrix<double, 3, 1> p = R_CB * R_BW * p_BX_W + p_CB;

    /*double invz = 1.0 / p[2];
    double xp = p[0] * invz;
    double yp = p[1] * invz;
    double r2 = xp * xp + yp * yp;

    const double &l1 = intrinsics[2]; // k1
    const double &l2 = intrinsics[3]; // k2
                // Compute final projected point position
    const double &focal_x = intrinsics[0];
    const double &focal_y = intrinsics[1];
                // std::cout<<"xp:"<<xp<<" "<<"yp:"<<yp<<std::endl;
    double x_dis = xp * (1.0 + r2 * (l1 + l2 * r2)) +
                                    2 * intrinsics[4] * xp * yp +
                                    intrinsics[5] * (r2 + 2 * xp * xp);
    double y_dis = yp * (1.0 + r2 * (l1 + l2 * r2)) +
                                    2 * intrinsics[5] * xp * yp +
                                    intrinsics[4] * (r2 + 2 * yp * yp);
    x_dis = focal_x * x_dis + intrinsics[6];
    y_dis = focal_y * y_dis + intrinsics[7];
    Eigen::Matrix<double, 2, 1> predicted_z;
    Eigen::Matrix<double, 2, 1> measured_z_;
    measured_z_[0] = u;
    measured_z_[1] = v;
    predicted_z[0] = x_dis;
    predicted_z[1] = y_dis;*/
    Eigen::Matrix<double,2,1> measured_z_;
    Eigen::Matrix<double,2,1> predicted_z;
    measured_z_[0] = u;
    measured_z_[1] = v;
    Eigen::Matrix<double,2,1> proj;
    const double fx = intrinsics[0];
    const double fy = intrinsics[1];
    const double cx = intrinsics[2];
    const double cy = intrinsics[3];
    const double k1 = intrinsics[4];
    const double k2 = intrinsics[5];
    const double k3 = intrinsics[6];
    const double k4 = intrinsics[7];

    const double x = p[0];
    const double y = p[1];
    const double z = p[2];

    const double r2 = x * x + y * y;
    const double r = sqrt(r2);
    if(r > 1e-5){
        const double theta = atan2(r, z);
        const double theta2 = theta * theta;

        double r_theta = k4 * theta2;
        r_theta += k3;
        r_theta *= theta2;
        r_theta += k2;
        r_theta *= theta2;
        r_theta += k1;
        r_theta *= theta2;
        r_theta += 1;
        r_theta *= theta;

        const double mx = x * r_theta / r;
        const double my = y * r_theta / r;
        proj[0] = fx * mx + cx;
        proj[1] = fy * my + cy;
    }
    else{
        proj[0] = fx * x / z + cx;
        proj[1] = fy * y / z + cy;
    }
    predicted_z[0] = proj[0];
    predicted_z[1] = proj[1];
    Eigen::Matrix<double, 2, 1> reproRes;
    reproRes = predicted_z - measured_z_;
    if(abs(reproRes[0]) >= 50 || abs(reproRes[1]) >= 50)return false;
    else return true;
}
void addReprojectionFactors(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,ceres::Problem &problem,
                            TestSplineSO3 &splineR, TestSpline &splineT, double &sensorDelay,
                            std::vector<std::shared_ptr<Eigen::Vector3d>>& VectorXArray,Eigen::Matrix<double, 8, 1> intrinsics_left,
                            Eigen::Matrix<double,8,1> intrinsics_right,Eigen::Matrix<double, 3, 3> R_CB_left,
                            Eigen::Matrix<double, 3, 1> p_CB_left, Eigen::Matrix<double, 3, 3> R_CB_right,
                            Eigen::Matrix<double, 3, 1> p_CB_right, int distortionModel, bool hasImu){
    bool is_mono = true;
    if(vmap->numberCameras() == 2) is_mono = false;
    //construct a map from landmark_index to the index of the landmarks array
    std::unordered_map<int,int> findLandmark;
    for(size_t i = 0; i < vmap->landmarks().size(); i++){
        findLandmark[vmap->landmarks()[i].landmark_index] = i;
    }
    int numOfMeasurements = 0;
    int validNumOfMeasurements = 0;
    int errorNum = 0;
    std::vector<int> numOfMeasurementsInFrame(times.size(),0);
    for (size_t i = 0; i < vmap->validKeypoints().size(); ++i) {
      spline_time_t measurementTime;
      if(!is_mono){
             measurementTime = times[i/2];
      }
      else{
             measurementTime = times[i];
      }
      auto evaluatorR = splineR.template getEvaluatorAt<2>(measurementTime);
      auto evaluatorT = splineT.template getEvaluatorAt<2>(measurementTime);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      //判断一个 landmark是否在同一帧的同一frame中被观测到了两次，如果是则剔除。
      std::vector<int> leftCamLandmarkId;
      std::vector<int> rightCamLandmarkId;
      for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
        numOfMeasurements++;
        Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
        size_t Xid = vmap->validKeypoints()[i].corner_ids[j];
        if(vmap->validKeypoints()[i].cam_id == 0){
            if(std::find(leftCamLandmarkId.begin(),leftCamLandmarkId.end(),Xid) == leftCamLandmarkId.end()){
                leftCamLandmarkId.push_back(Xid);
            }
            else{
                std::cout << " error! Same landmark has been observed twice in the same frame of the same vertex!" << std::endl;
                errorNum++;
                continue;
            }
        }
        auto iter = findLandmark.find(Xid);
        if(iter == findLandmark.end())std::cout<<"can't find a match!"<<std::endl;
        int k = iter->second;
        if(vmap->validKeypoints()[i].cam_id == 0){
            /*if(!checkReprojectionError(mz,VectorXArray[k],R,T,R_CB_left,p_CB_left,intrinsics_left)){
                //std::cout << " too much reprojection error! " << std::endl;
                continue;
            }*/
            if(!hasImu){
                R_CB_left.setIdentity();
                p_CB_left.setZero();
            }
            std::pair<ReprojectionT *, std::vector<double *>> res =
                addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                      *VectorXArray[k], intrinsics_left, R_CB_left, p_CB_left, measurementTime,
                                      mz,distortionModel);
        }
        else{
            /*if(!checkReprojectionError(mz,VectorXArray[k],R,T,R_CB_right,p_CB_right,intrinsics_right)){
                //std::cout << " too much reprojection error! " << std::endl;
                continue;
            }*/
            if(!hasImu){
                R_CB_right.setIdentity();
                p_CB_right.setZero();
            }
            std::pair<ReprojectionT *, std::vector<double *>> res =
                addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                      *VectorXArray[k], intrinsics_right, R_CB_right, p_CB_right, measurementTime,
                                      mz,distortionModel);
        }
        validNumOfMeasurements++;
        numOfMeasurementsInFrame[i/2]++;
      }
    }
    std::cout << "number of measurements:" << numOfMeasurements << std::endl;
    std::cout << "number of the same landmark been observed in the same frame of the same vertex: " << errorNum << std::endl;
    std::cout << "number of valid measurements:" << validNumOfMeasurements << std::endl;
    std::sort(numOfMeasurementsInFrame.begin(),numOfMeasurementsInFrame.end());
    for(int i = 0; i < 20 ; ++i){
        std::cout << i + 1 << "th from the bottom of the numbers of measurements in a vertex:" << numOfMeasurementsInFrame[i] <<  std::endl;
    }

}
void addAccelFactors(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,std::vector<spline_time_t> imu_t,
                     ceres::Problem &problem,TestSplineSO3 &splineR, TestSpline &splineT,TestSplineBias &splineB, double &sensorDelayImu,
                     std::vector<std::shared_ptr<Eigen::Vector3d>>& accbiasArray){
    time_t buffer = 3e8;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size() - 1] + buffer;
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
          addAccelMeasurement(problem, splineR, splineT,splineB, sensorDelayImu, measurementTime, *ma);
    }
}
void addGyroFactors(std::shared_ptr<vio::VimapContainer> vmap,std::vector<time_t> times,std::vector<spline_time_t> imu_t,
                     ceres::Problem &problem,TestSplineSO3 &splineR,TestSplineBias &splineB, double &sensorDelayImu,
                     std::vector<std::shared_ptr<Eigen::Vector3d>>& gyrobiasArray){
    time_t buffer = 3e8;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size() - 1] + buffer;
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
          addGyroMeasurement(problem,splineR,splineB, sensorDelayImu, measurementTime, *mw);
    }
}
void initCameraParams(std::string paramsFolder,Eigen::Matrix<double, 3, 3> &R_CB_left,
                      Eigen::Matrix<double, 3, 1> &p_CB_left, Eigen::Matrix<double,3,3> &R_CB_right,
                      Eigen::Matrix<double, 3, 1> &p_CB_right,Eigen::Matrix<double, 8, 1> &intrinsics_left,
                      Eigen::Matrix<double, 8, 1> &intrinsics_right) {
  Eigen::Matrix<double, 4, 4> TBC_left;TBC_left.setIdentity();
  Eigen::Matrix<double, 4, 4> TBC_right;TBC_right.setIdentity();
  std::ifstream in(paramsFolder);
  std::string line;
  //getline(in,line);//jump the first row
  int i = 0;
  while(getline(in,line)){
      std::stringstream ss(line);
      if(i%5 <= 3){
        for(int j = 0; j < 4; ++j){
            if(i/5 == 0)ss >> TBC_left(i,j);
            else ss >> TBC_right(i%5,j);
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
      //if(abs(T[0]) > 2 || abs(T[1]) > 2 || abs(T[2]) > 2) continue;
      outcsv1 << times[i]  << " ";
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
    //construct a map in the next vertex: Xid -> keypoint id
    std::unordered_map<int,int> Xid2Keypointid;
    for (size_t i = 0; i < vmap->validKeypoints()[nextVertex].corners.size(); i++) {
        int Xid = vmap->validKeypoints()[nextVertex].corner_ids[i];
        Xid2Keypointid[Xid] = i;
    }
    std::vector<std::pair<Eigen::Vector2d,Eigen::Vector2d>> matchedKeypoints;
    for (size_t i = 0; i < vmap->validKeypoints()[currentVertex].corners.size(); i++){
        Eigen::Vector2d mzCurrent = vmap->validKeypoints()[currentVertex].corners[i];
        int Xid = vmap->validKeypoints()[currentVertex].corner_ids[i];
        if(Xid2Keypointid.find(Xid) == Xid2Keypointid.end())continue;
        Eigen::Vector2d mzNext = vmap->validKeypoints()[nextVertex].corners[Xid2Keypointid[Xid]];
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
    time_t buffer = 3e8;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size() - 1] + buffer;
    starttoendValidKnots.emplace_back(min_time);
    starttoendValidKnots.emplace_back(times[0]);

        //spline_time_t validknot = min_time + (i + 1) * 1e8;
        //starttoendValidKnots.emplace_back(validknot);
    //首先计算所有数据中前后相邻两帧中的平均光流
    std::vector<double> averageOpticFlows(times.size()-1);
    for(size_t i = 0; i < times.size() -1; ++i){
        Eigen::Vector2d opticFlow = computeAverageOpticFlow(vmap,i);
        double p = sqrt(opticFlow[0]*opticFlow[0] + opticFlow[1]*opticFlow[1]);
        averageOpticFlows.emplace_back(p);
    }
    //计算90分位作为阈值
    std::sort(averageOpticFlows.begin(),averageOpticFlows.end());
    double threshold = averageOpticFlows[int(averageOpticFlows.size()*0.1)];
    for(size_t i = 0; i < times.size() - 1; ++i){
        time_t currentTime = times[i];
        time_t nextTime = times[i+1];
        time_t delta = (nextTime - currentTime);
        Eigen::Vector2d opticFlow = computeAverageOpticFlow(vmap,i);
        double p = sqrt(opticFlow[0]*opticFlow[0] + opticFlow[1]*opticFlow[1]);
        size_t numOfKnots = size_t(delta*1e-9)*knotFrequency;
        if(p < threshold){
            spline_time_t validknot = currentTime + int(delta/2);
            starttoendValidKnots.emplace_back(validknot);
        }
        else{
            for(size_t j = 0; j < numOfKnots; ++j){
                spline_time_t validknot = currentTime + int(1e9/knotFrequency)*j;
                starttoendValidKnots.emplace_back(validknot);
            }
        }
    }
    starttoendValidKnots.emplace_back(max_time);
    std::cout<<"number of nonuniform knots is:"<<starttoendValidKnots.size()<<std::endl;
}

void uniformVisualOptimization(const std::string &folder,const std::string& paramsFolder, int knotFrequency, int distortionModel=0, bool hasImu = false) {
  std::cout << "\nFolder: " << folder << ", knotFrequency " << knotFrequency << ".\n";
  unsigned seed;
  seed = 47;
  srand(seed);
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<time_t> times;
  loadData(folder, vmap, times);
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  addError(vmap,tempR,tempT);
  TestSplineSO3 splineR;
  TestSpline splineT;
  int numberOfSegments = int((times[times.size()-1] - times[0]) * knotFrequency * 1e-9);
  std::cout << "Number of uniform segments " << numberOfSegments << "\n";
  initUniformSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);
  for (size_t i = 0; i < 20; ++i) {
    std::cout << times[i]  << " ";
    auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
    auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
    TestSplineSO3::point_t R = evaluatorR.eval();
    TestSpline::point_t T = evaluatorT.eval();
    std::cout << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
            << " " << R[2] << " " << R[3];
    std::cout << std::endl;
  }

  ceres::Problem problem;
  double sensorDelay = 0;
  bsplines::RotationLocalParamization *so3manifold =
      new bsplines::RotationLocalParamization();
  addParameterBlocks(problem, splineR, so3manifold, splineT);
  problem.AddParameterBlock(&sensorDelay, 1);

  Eigen::Matrix<double, 3, 3> R_CB_left;
  Eigen::Matrix<double, 3, 1> p_CB_left;
  Eigen::Matrix<double, 8, 1> intrinsics_left;
  Eigen::Matrix<double, 3, 3> R_CB_right;
  Eigen::Matrix<double, 3, 1> p_CB_right;
  Eigen::Matrix<double, 8, 1> intrinsics_right;
  initCameraParams(paramsFolder, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);
  //首先把所有的landmarks加入这个数组中，避免在加入factor的时候重复加入landmark当作需要优化的parameters
  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
  for(size_t i = 0; i < vmap->landmarks().size(); ++i){
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      (*VectorX)[0] = vmap->landmarks()[i].position[0];
      (*VectorX)[1] = vmap->landmarks()[i].position[1];
      (*VectorX)[2] = vmap->landmarks()[i].position[2];
      VectorXArray.emplace_back(VectorX);
  }
  addReprojectionFactors(vmap,times,problem,splineR,splineT,sensorDelay,VectorXArray,intrinsics_left,intrinsics_right,
                         R_CB_left,p_CB_left,R_CB_right,p_CB_right,distortionModel,hasImu);
  std::cout << "Optimizing the problem..." << std::endl;
  optimize(problem);
  std::string save_name = "vertices_after_optimzation.txt";
  saveResults(vmap,save_name,times,splineR,splineT);
}

void nonuniformVisualOptimization(const std::string &folder,const std::string &paramsFolder, int initialKnotFrequency,int distortionModel = 0, bool hasImu = false) {
    std::cout << "\nFolder: " << folder << ", initialKnotFrequency " << initialKnotFrequency << ".\n";
    unsigned seed;
    seed = 47;
    srand(seed);
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::vector<spline_time_t> times;
    loadData(folder, vmap, times);
    int numberOfSegments = int((times[times.size()-1] - times[0]) * initialKnotFrequency * 1e-9);
    std::cout<<"number of proposal segments:"<<numberOfSegments<<std::endl;
    std::vector<time_t> starttoendValidKnots;
    adaptiveChooseKnots(vmap,times,starttoendValidKnots,numberOfSegments);
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>>
        tempR;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>>
        tempT;
    addError(vmap,tempR,tempT);
    TestSplineSO3 splineR;
    TestSpline splineT;
    initNonUniformSpline(times,starttoendValidKnots,tempR,tempT,splineR,splineT);

    ceres::Problem problem;
    double sensorDelay = 0;
    bsplines::RotationLocalParamization *so3manifold =
        new bsplines::RotationLocalParamization();
    addParameterBlocks(problem, splineR, so3manifold, splineT);
    problem.AddParameterBlock(&sensorDelay, 1);
    Eigen::Matrix<double, 3, 3> R_CB_left;
    Eigen::Matrix<double, 3, 1> p_CB_left;
    Eigen::Matrix<double, 8, 1> intrinsics_left;
    Eigen::Matrix<double, 3, 3> R_CB_right;
    Eigen::Matrix<double, 3, 1> p_CB_right;
    Eigen::Matrix<double, 8, 1> intrinsics_right;
    initCameraParams(paramsFolder, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);

    std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
    //首先把所有的landmarks加入这个数组中，避免在加入factor的时候重复加入landmark当作需要优化的parameters
    for(size_t i = 0; i < vmap->landmarks().size(); ++i){
        std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
        (*VectorX)[0] = vmap->landmarks()[i].position[0];
        (*VectorX)[1] = vmap->landmarks()[i].position[1];
        (*VectorX)[2] = vmap->landmarks()[i].position[2];
        VectorXArray.emplace_back(VectorX);
    }
    addReprojectionFactors(vmap,times,problem,splineR,splineT,sensorDelay,VectorXArray,intrinsics_left,intrinsics_right,
                           R_CB_left,p_CB_left,R_CB_right,p_CB_right,distortionModel,hasImu);
    std::cout << "Optimizing the problem..." << std::endl;
    optimize(problem);
    std::string save_name = "vertices_after_optimization_Stereo_nonuniform.txt";
    saveResults(vmap,save_name,times,splineR,splineT);
}

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInitAndNonUniformSpline) {
  std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH01/Stereo";
  //std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/MH01";
  //std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/euroc.txt";
  std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/euroc_undistort.txt";
  //std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/room1";
  //std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/tum_vi.txt";
  //nonuniformVisualOptimization(folder, 5);
  int distortionModel = 0;
  bool hasImu = false;
  nonuniformVisualOptimization(folder, paramsFolder, 20,distortionModel,hasImu);
  //nonuniformVisualOptimization(folder, 20);
}

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInit) {
  //std::string folder = "../../../src/aslam_splines/bsplines_ceres/test/data/maplab_EuRoC_MH01";
  std::string folder = "../../../src/aslam_splines/bsplines_ceres/test/data/MH02/Stereo";
  //std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/room1";
  //std::string folder = "../../../src/aslam_splines/bsplines_ceres/test/maplab/MH01";
  //std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/tum_vi.txt";
  //uniformVisualOptimization(folder, 5);
  //uniformVisualOptimization(folder, 10);
  std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/euroc_undistort.txt";
  //std::string paramsFolder = "../../../src/aslam_splines/bspliens_ceres/test/data/euroc.txt";
  int distortionModel = 0;
  bool hasImu = false;
  uniformVisualOptimization(folder, paramsFolder, 20, distortionModel, hasImu);
  //uniformVisualOptimization(folder, 40);
}

TEST(StereoInertialTestSuite, OptimizeFromORBSLAMInit) {
  std::string folder =
        "../../../src/aslam_splines/bsplines_ceres/test/maplab/room1_old";
  std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/tum_vi.txt";
  int knotFrequency = 20;
  std::cout << "folder " << folder << std::endl;
  std::cout << "paramsFolder" << paramsFolder << std::endl;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<spline_time_t> times;
  loadData(folder, vmap, times);
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  addError(vmap,tempR,tempT);
  TestSplineSO3 splineR;
  TestSpline splineT;
  TestSplineBias splinebabg;
  int numberOfSegments = int((times[times.size()-1] - times[0]) * knotFrequency * 1e-9);
  std::cout << "Number of uniform segments " << numberOfSegments << "\n";
  initUniformSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);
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
  for(size_t i = 0; i < vmap->vertices().size(); ++i){
      TestSplineBias::point_t tempbias;
      tempbias[0] = vmap->vertices()[i].accelBias_[0];
      tempbias[1] = vmap->vertices()[i].accelBias_[1];
      tempbias[2] = vmap->vertices()[i].accelBias_[2];
      tempbias[3] = vmap->vertices()[i].gyroBias_[0];
      tempbias[4] = vmap->vertices()[i].gyroBias_[1];
      tempbias[5] = vmap->vertices()[i].gyroBias_[2];
  }
  bsplines::BSplineFitter<TestSplineBias>::initUniformSplineWithInterpolation(
      splinebabg, bmin_time, bmax_time, times, babgdata, numOfSegmentsbias);

  ceres::Problem problem;
  double sensorDelayCamera = 0;
  double sensorDelayImu = 0 ;
  int distortionModel = 1;
  bool hasImu = true;
  bsplines::RotationLocalParamization *so3manifold =
      new bsplines::RotationLocalParamization();
  addParameterBlocks(problem, splineR, so3manifold, splineT);
  problem.AddParameterBlock(&sensorDelayCamera, 1);
  problem.AddParameterBlock(&sensorDelayImu, 1);
  Eigen::Matrix<double, 3, 3> R_CB_left;
  Eigen::Matrix<double, 3, 1> p_CB_left;
  Eigen::Matrix<double, 8, 1> intrinsics_left;
  Eigen::Matrix<double, 3, 3> R_CB_right;
  Eigen::Matrix<double, 3, 1> p_CB_right;
  Eigen::Matrix<double, 8, 1> intrinsics_right;
  initCameraParams(paramsFolder, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);
  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
  //首先把所有的landmarks加入这个数组中，避免在加入factor的时候重复加入landmark当作需要优化的parameters
  for(size_t i = 0; i < vmap->landmarks().size(); ++i){
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      (*VectorX)[0] = vmap->landmarks()[i].position[0];
      (*VectorX)[1] = vmap->landmarks()[i].position[1];
      (*VectorX)[2] = vmap->landmarks()[i].position[2];
      VectorXArray.emplace_back(VectorX);
  }
  addReprojectionFactors(vmap,times,problem,splineR,splineT,sensorDelayCamera,VectorXArray,intrinsics_left,intrinsics_right,
                         R_CB_left,p_CB_left,R_CB_right,p_CB_right,distortionModel, hasImu);
  //优化 accelfactor, Gyrofactor
  std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
  std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;
  std::vector<spline_time_t> imu_t;
  for (size_t i = 0; i < vmap->imuData().size(); i++) {
    imu_t.push_back(vmap->imuData()[i].sec_ * 1e9 + vmap->imuData()[i].nsec_);
  }
  addAccelFactors(vmap,times,imu_t,problem,splineR,splineT,splinebabg,sensorDelayImu,accbiasArray);
  addGyroFactors(vmap,times,imu_t,problem,splineR,splinebabg,sensorDelayImu,gyrobiasArray);
  optimize(problem);
  std::cout << "SensorDelay:" << sensorDelayCamera << std::endl;
  std::string save_name = "vertices_after_optimization_Stereo_Intertial.txt";
  saveResults(vmap,save_name,times,splineR,splineT);
}

TEST(StereoInertialTestSuite, OptimizeFromORBSLAMInitWithNonUniformSpline) {
  std::string folder =
        "../../../src/aslam_splines/bsplines_ceres/test/maplab/room1";
  std::string paramsFolder = "../../../src/aslam_splines/bsplines_ceres/test/data/tum_vi.txt";
  int intialKnotFrequency = 10;
  std::cout << "folder " << folder << std::endl;
  std::cout << "paramsFolder" << paramsFolder << std::endl;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<spline_time_t> times;
  loadData(folder, vmap, times);
  int numberOfSegments = int((times[times.size()-1] - times[0]) * intialKnotFrequency * 1e-9);
  std::cout<<"numberOfSegments:"<<numberOfSegments<<std::endl;
  std::vector<time_t> starttoendValidKnots;
  adaptiveChooseKnots(vmap,times,starttoendValidKnots,numberOfSegments);
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  addError(vmap,tempR,tempT);
  TestSplineSO3 splineR;
  TestSpline splineT;
  TestSplineBias splinebabg;
  initNonUniformSpline(times,starttoendValidKnots,tempR,tempT,splineR,splineT);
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
  for(size_t i = 0; i < vmap->vertices().size(); ++i){
      TestSplineBias::point_t tempbias;
      tempbias[0] = vmap->vertices()[i].accelBias_[0];
      tempbias[1] = vmap->vertices()[i].accelBias_[1];
      tempbias[2] = vmap->vertices()[i].accelBias_[2];
      tempbias[3] = vmap->vertices()[i].gyroBias_[0];
      tempbias[4] = vmap->vertices()[i].gyroBias_[1];
      tempbias[5] = vmap->vertices()[i].gyroBias_[2];
  }
  bsplines::BSplineFitter<TestSplineBias>::initUniformSplineWithInterpolation(
      splinebabg, bmin_time, bmax_time, times, babgdata, numOfSegmentsbias);

  ceres::Problem problem;
  double sensorDelayCamera = 0;
  double sensorDelayImu = 0 ;
  int distortionModel = 1;
  bool hasImu = true;
  bsplines::RotationLocalParamization *so3manifold =
      new bsplines::RotationLocalParamization();
  addParameterBlocks(problem, splineR, so3manifold, splineT);
  //problem.AddParameterBlock(&sensorDelayCamera, 1);
  //problem.AddParameterBlock(&sensorDelayImu, 1);
  Eigen::Matrix<double, 3, 3> R_CB_left;
  Eigen::Matrix<double, 3, 1> p_CB_left;
  Eigen::Matrix<double, 8, 1> intrinsics_left;
  Eigen::Matrix<double, 3, 3> R_CB_right;
  Eigen::Matrix<double, 3, 1> p_CB_right;
  Eigen::Matrix<double, 8, 1> intrinsics_right;
  initCameraParams(paramsFolder, R_CB_left, p_CB_left, R_CB_right, p_CB_right, intrinsics_left, intrinsics_right);
  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
  //首先把所有的landmarks加入这个数组中，避免在加入factor的时候重复加入landmark当作需要优化的parameters
  for(size_t i = 0; i < vmap->landmarks().size(); ++i){
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      (*VectorX)[0] = vmap->landmarks()[i].position[0];
      (*VectorX)[1] = vmap->landmarks()[i].position[1];
      (*VectorX)[2] = vmap->landmarks()[i].position[2];
      VectorXArray.emplace_back(VectorX);
  }
  addReprojectionFactors(vmap,times,problem,splineR,splineT,sensorDelayCamera,VectorXArray,intrinsics_left,intrinsics_right,
                         R_CB_left,p_CB_left,R_CB_right,p_CB_right,distortionModel,hasImu);
  //优化 accelfactor, Gyrofactor
  std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
  std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;
  std::vector<spline_time_t> imu_t;
  for (size_t i = 0; i < vmap->imuData().size(); i++) {
    imu_t.push_back(vmap->imuData()[i].sec_ * 1e9 + vmap->imuData()[i].nsec_);
  }
  addAccelFactors(vmap,times,imu_t,problem,splineR,splineT,splinebabg,sensorDelayImu,accbiasArray);
  addGyroFactors(vmap,times,imu_t,problem,splineR,splinebabg,sensorDelayImu,gyrobiasArray);
  optimize(problem);
  std::cout << "SensorDelay:" << sensorDelayCamera << std::endl;
  std::string save_name = "vertices_after_optimization_Stereo_Intertial_nonuniform.txt";
  saveResults(vmap,save_name,times,splineR,splineT);
}



