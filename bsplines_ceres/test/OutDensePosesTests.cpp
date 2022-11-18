#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <bsplines_ceres/DensePosesFactors.h>
#include <sm/eigen/NumericalDiff.hpp>
#include <cmath>

#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <vio/VimapContainer.h>
#include <string>
#include <vector>
namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::EuclideanBSpline<4, 6, bsplines::NsecTimePolicy>::TYPE
    TestSplineBias;
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using PositionPriorFactor =
    bsplines::PositionPriorfactor<TestSpline::SplineOrder, TestSpline::TimePolicy,
                            TestSpline::scalar_t>;
using RotationPriorFactor = bsplines::RotationPriorfactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using RelativeMotionFactor = bsplines::RelativeMotionfactor<TestSplineBias::SplineOrder,
                                                   TestSplineBias::TimePolicy,
                                                   TestSplineBias::scalar_t>;
using RelativeRotationFactor = bsplines::RelativeRotationfactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using RelativePositionFactor = bsplines::RelativePositionfactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using AccelT =
    bsplines::AccelFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroT =
    bsplines::GyroFactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;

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
std::pair<PositionPriorFactor*, std::vector<double *>> addPositionPriorFactor(
    ceres::Problem &problem, TestSpline &splineT,
    Eigen::Matrix<double, 3, 1> &measured_pW, spline_time_t measurementTime) {
  PositionPriorFactor *PF(new PositionPriorFactor(measurementTime,measured_pW,splineT));
  TestSpline::SegmentIterator tiT =
      splineT.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator firstRelevantControlVertexItR(
      splineT.getFirstRelevantSegmentByLast(tiT));
  // spline1条，表示T，
  PF->setControlVertexRange(firstRelevantControlVertexItR);

  std::vector<double *> vec;
  //处理TSpline
  auto end = tiT;
  ++end;
  int addedBlockT = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    PF->AddParameterBlock(3);
    ++addedBlockT;
    totalvertices++;
  }
  SM_ASSERT_EQ(std::runtime_error, addedBlockT, 4, "unequal order blocks R!");

  PF->SetNumResiduals(3);
  // RT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);

  problem.AddResidualBlock(
      PF, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
  return std::make_pair(PF, vec);
}

std::pair<RotationPriorFactor*, std::vector<double *>>
addRotationPriorFactor(ceres::Problem &problem, TestSplineSO3 &splineR,Eigen::Quaterniond &measured_qW,
                    spline_time_t measurementTime) {
  RotationPriorFactor *RF(new RotationPriorFactor(measurementTime,measured_qW, splineR));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);

  RF->setControlVertexRange(firstRelevantControlVertexItR);
  std::vector<double *> vec;
  auto end = tiR;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RF->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }


  RF->SetNumResiduals(3);
  problem.AddResidualBlock(
      RF, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
  return std::make_pair(RF, vec);
}

std::pair<RelativeMotionFactor*, std::vector<double *>>
addRelativeMotionFactor(ceres::Problem &problem, TestSplineBias &splineb,Eigen::Matrix<double,6,1> &measured_bias,
                    spline_time_t measurementTimeCur, spline_time_t measurementTimeNext) {
  RelativeMotionFactor *RMF(new RelativeMotionFactor(measurementTimeCur,measurementTimeNext,measured_bias, splineb));
  TestSplineBias::SegmentIterator tiCur =
      splineb.getSegmentIterator(measurementTimeCur);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItCur(
      splineb.getFirstRelevantSegmentByLast(tiCur));
  TestSplineBias::SegmentIterator tiNext =
      splineb.getSegmentIterator(measurementTimeNext);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItNext(
      splineb.getFirstRelevantSegmentByLast(tiNext));
  int sensorParameterIndex = std::distance(tiCur, tiNext);


  RMF->setControlVertexRange(firstRelevantControlVertexItCur, firstRelevantControlVertexItNext, sensorParameterIndex > 4 ? 4 :sensorParameterIndex);
  std::vector<double *> vec;
  auto end = tiCur;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItCur; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RMF->AddParameterBlock(6);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }
  auto start = tiCur;
  ++start;
  //考虑控制点不重叠的情况
  if(sensorParameterIndex > 4){
      start = firstRelevantControlVertexItNext;
      sensorParameterIndex = 4;
  }
  end = tiNext;
  ++end;
  for (auto it = start; it != end; ++it){
      vec.emplace_back(it->getControlVertex().data());
      RMF->AddParameterBlock(6);
  }

  RMF->SetNumResiduals(6);
  problem.AddResidualBlock(
      RMF, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
//  Eigen::Matrix<double, 6, 1> res;
//  RMF->Evaluate(vec.data(), res.data(), nullptr);
  return std::make_pair(RMF, vec);
}
std::pair<RelativeRotationFactor*, std::vector<double *>>
addRelativeRotationFactor(ceres::Problem &problem, TestSplineSO3 &spliner,Eigen::Quaterniond &measured_relrot,
                    spline_time_t measurementTimeCur, spline_time_t measurementTimeNext) {
  RelativeRotationFactor *RRF(new RelativeRotationFactor(measurementTimeCur,measurementTimeNext,measured_relrot, spliner));
  TestSplineSO3::SegmentIterator tiCur =
      spliner.getSegmentIterator(measurementTimeCur);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItCur(
      spliner.getFirstRelevantSegmentByLast(tiCur));
  TestSplineSO3::SegmentIterator tiNext =
      spliner.getSegmentIterator(measurementTimeNext);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItNext(
      spliner.getFirstRelevantSegmentByLast(tiNext));
  int sensorParameterIndex = std::distance(tiCur, tiNext);
// sensorParameterIndex <= 4
  RRF->setControlVertexRange(firstRelevantControlVertexItCur, firstRelevantControlVertexItNext, sensorParameterIndex > 4 ? 4 :sensorParameterIndex);
  std::vector<double *> vec;
  auto end = tiCur;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItCur; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RRF->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }
  auto start = tiCur;
  ++start;
  //考虑控制点不重叠的情况
  if(sensorParameterIndex > 4){
      start = firstRelevantControlVertexItNext;
      sensorParameterIndex = 4;
  }
  end = tiNext;
  ++end;
  for (auto it = start; it != end; ++it){
      vec.emplace_back(it->getControlVertex().data());
      RRF->AddParameterBlock(4);
  }

  RRF->SetNumResiduals(3);
  problem.AddResidualBlock(
      RRF, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
//  Eigen::Matrix<double, 3, 1> res;
//  RRF->Evaluate(vec.data(), res.data(), nullptr);
  return std::make_pair(RRF, vec);
}
std::pair<RelativePositionFactor*, std::vector<double *>>
addRelativePositionFactor(ceres::Problem &problem, TestSplineSO3 &spliner, TestSpline &splinet, Eigen::Matrix<double,3,1> &measured_relpos,
                    spline_time_t measurementTimeCur, spline_time_t measurementTimeNext) {
  RelativePositionFactor *RPF(new RelativePositionFactor(measurementTimeCur,measurementTimeNext,measured_relpos, spliner,splinet));
  TestSplineSO3::SegmentIterator tiR =
      spliner.getSegmentIterator(measurementTimeCur);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      spliner.getFirstRelevantSegmentByLast(tiR));
  TestSpline::SegmentIterator tiCur =
      splinet.getSegmentIterator(measurementTimeCur);
  TestSpline::SegmentIterator firstRelevantControlVertexItCur(
      splinet.getFirstRelevantSegmentByLast(tiCur));
  TestSpline::SegmentIterator tiNext =
      splinet.getSegmentIterator(measurementTimeNext);
  TestSpline::SegmentIterator firstRelevantControlVertexItNext(
      splinet.getFirstRelevantSegmentByLast(tiNext));
  int sensorParameterIndex = std::distance(tiCur, tiNext);

  RPF->setControlVertexRange(firstRelevantControlVertexItR,firstRelevantControlVertexItCur, firstRelevantControlVertexItNext, sensorParameterIndex > 4 ? 4 :sensorParameterIndex);
  std::vector<double *> vec;
  auto endR = tiR;
  ++endR;
  for (auto it = firstRelevantControlVertexItR; it!=endR; ++it){
      vec.emplace_back(it->getControlVertex().data());
      RPF->AddParameterBlock(4);
  }
  auto end = tiCur;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItCur; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    RPF->AddParameterBlock(3);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }
  auto start = tiCur;
  ++start;
  //考虑控制点不重叠的情况
  if(sensorParameterIndex > 4){
      start = firstRelevantControlVertexItNext;
      sensorParameterIndex = 4;
  }
  end = tiNext;
  ++end;
  for (auto it = start; it != end; ++it){
      vec.emplace_back(it->getControlVertex().data());
      RPF->AddParameterBlock(3);
  }

  RPF->SetNumResiduals(3);
  problem.AddResidualBlock(
      RPF, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
//  Eigen::Matrix<double, 3, 1> res;
//  RPF->Evaluate(vec.data(), res.data(), nullptr);
  return std::make_pair(RPF, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT,TestSplineBias &splineB,spline_time_t measurementTime,
                    const Eigen::Vector3d &ma) {
  AccelT *AT(new AccelT(measurementTime, ma, splineR, splineT,splineB));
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


  AT->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItT,firstRelevantControlVertexItB);
  std::vector<double *> vec;
  auto end = tiR;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }

  auto endT = tiT;
  endT++;
  int addedBlockT = 0;
  for (auto it = firstRelevantControlVertexItT; it != endT; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    AT->AddParameterBlock(3);
    addedBlockT++;
    totalvertices++;
  }
  if (addedBlockT != 4) {
    std::cout << "unequalt order blocks T" << std::endl;
  }

  auto endB = tiB;
  endB++;
  int addBlockBias = 0;
  for ( auto it = firstRelevantControlVertexItB; it!= endB; ++it){
      vec.emplace_back(it->getControlVertex().data());
      AT->AddParameterBlock(6);
      ++addBlockBias;
  }
  if (addBlockBias != 4) {
    std::cout << "unequalt order block bias " << std::endl;
  }

  AT->SetNumResiduals(3);
  AT->cauchyLossFunctionPtr_ = nullptr; //  new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      AT, AT->cauchyLossFunctionPtr_ ? AT->cauchyLossFunctionPtr_ : NULL, vec);

  return std::make_pair(AT, vec);
}
std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,TestSplineBias &splineB,
                    spline_time_t measurementTime,
                    const Eigen::Vector3d &mw) {
  GyroT *GT(new GyroT(measurementTime, mw, splineR,splineB));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator tiB =
      splineB.getSegmentIterator(measurementTime);
  TestSplineBias::SegmentIterator firstRelevantControlVertexItB(
      splineB.getFirstRelevantSegmentByLast(tiB));


  GT->setControlVertexRange(firstRelevantControlVertexItR,firstRelevantControlVertexItB);
  std::vector<double *> vec;
  auto end = tiR;
  ++end;
  int addedBlockR = 0;
  int totalvertices = 0;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    vec.emplace_back(it->getControlVertex().data());
    GT->AddParameterBlock(4);
    ++addedBlockR;
    totalvertices++;
  }
  if (addedBlockR != 4) {
    std::cout << "unequalt order blocks R" << std::endl;
  }

  auto endB = tiB;
  ++endB;
  for (auto it = firstRelevantControlVertexItB; it != endB; ++it){
      vec.emplace_back(it->getControlVertex().data());
      GT->AddParameterBlock(6);
  }

  GT->SetNumResiduals(3);
  GT->cauchyLossFunctionPtr_ = nullptr; // new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      GT, GT->cauchyLossFunctionPtr_ ? GT->cauchyLossFunctionPtr_ : NULL, vec);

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

TEST(SplineTest,OutDensePoses){
    //read timestamps, R,T,bg,ba from pos_log.txt; read imu_data from imu.txt
    typedef bsplines::EuclideanBSpline<4,3,bsplines::NsecTimePolicy>::TYPE
            TestSpline;
    typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
    typedef bsplines::EuclideanBSpline<4,6,bsplines::NsecTimePolicy>::TYPE
            TestSplineBias;
    TestSpline splineT;
    TestSplineSO3 splineR;
    TestSplineBias splinebias;
    std::vector<spline_time_t> times;
    std::vector<spline_time_t> keytimes;
    std::vector<spline_time_t> imu_t;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>> Rdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>> Tdata;
    std::vector<TestSplineBias::point_t,
            Eigen::aligned_allocator<TestSplineBias::point_t>> biasdata;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>> keyRdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>> keyTdata;
    std::vector<std::shared_ptr<Eigen::Vector3d>> acc_datas;
    std::vector<std::shared_ptr<Eigen::Vector3d>> gyro_datas;
    std::string pose_path = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/Optimized_poses/odometry.txt";
    std::string imu_path = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/Optimized_poses/imu.txt";
    std::string key_pose_path = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/Optimized_poses/optimized_poses.txt";
    std::ifstream infile(pose_path);
    if(!infile){
        std::cout<<"There is not a pose file!"<<std::endl;
    }
    std::string line;
    while(std::getline(infile,line)){
        //默认按照空格分割字符
        std::stringstream ss(line);
        std::string str;
        getline(ss, str, ' ');

        std::pair<uint32_t, uint32_t> ptime = parseTime(str);

        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        Eigen::Vector3d jump;
        TestSplineBias::point_t tempbias;

        ss >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        ss >> jump[0] >> jump[1] >> jump[2] >> tempbias[3] >> tempbias[4] >> tempbias[5] >> tempbias[0] >> tempbias[1] >> tempbias[2];

        spline_time_t t = (spline_time_t)ptime.first * 1000000000 + (spline_time_t)ptime.second;
        times.emplace_back(t);
        Rdata.emplace_back(tempR);
        Tdata.emplace_back(tempT);
        biasdata.emplace_back(tempbias);
    }
    infile.close();
    std::ifstream inkey(key_pose_path);
    if(!inkey){
        std::cout<<"There is not a key pose file!"<<std::endl;
    }
    std::string keyline;
    while(std::getline(inkey,keyline)){
        std::stringstream ss(keyline);
        std::string str;
        getline(ss, str, ' ');

        std::pair<uint32_t, uint32_t> ptime = parseTime(str);
        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        ss  >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        spline_time_t t = (spline_time_t)ptime.first * 1000000000 + (spline_time_t)ptime.second;
        keytimes.emplace_back(t);
        keyRdata.emplace_back(tempR);
        keyTdata.emplace_back(tempT);
    }
    inkey.close();
    std::ifstream in(imu_path);
    if(!in){
        std::cout<<"There is not a imu file!"<<std::endl;
    }
    std::string linestr;
    std::getline(in,linestr);
    while(std::getline(in,linestr)){
        std::stringstream ss(linestr);
        std::string str;
        getline(ss, str, ' ');

        std::pair<uint32_t, uint32_t> ptime = parseTime(str);
        std::shared_ptr<Eigen::Vector3d> gyro_data(new Eigen::Vector3d());
        std::shared_ptr<Eigen::Vector3d> acc_data(new Eigen::Vector3d());
        ss >> (*gyro_data)[0] >> (*gyro_data)[1] >> (*gyro_data)[2] >> (*acc_data)[0] >> (*acc_data)[1] >> (*acc_data)[2];
        spline_time_t t = (spline_time_t)ptime.first * 1000000000 + (spline_time_t)ptime.second;
        imu_t.emplace_back(t);
        acc_datas.emplace_back(acc_data);
        gyro_datas.emplace_back(gyro_data);
    }
    in.close();
    //initialize 50hz uniform bsplines R,T using pos_log data
    //initialize 20hz uniform dimension6 biasspline using pos_log data
    int frequency = 50;
    time_t buffer = 4 * 1e9 / frequency;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size()-1] + buffer;
    int numOfSegments = long(times[times.size()-1] - times[0]) * frequency / 1000000000;
    int biasfrequency = 20;
    int numOfSegmentsbias = long(times[times.size()-1] - times[0]) * biasfrequency / 1000000000;
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        splineR, min_time, max_time, times, Rdata, numOfSegments);
    //splineR.initConstantUniformSpline(min_time, max_time, numOfSegments, Eigen::Quaterniond::Identity().coeffs());

    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        splineT, min_time, max_time, times, Tdata, numOfSegments);
    //splineT.initConstantUniformSpline(min_time, max_time, numOfSegments, Eigen::Vector3d::Zero());

    time_t bbuffer =  1000000000 / biasfrequency * 5;
    time_t bmin_time = times[0] - bbuffer;
    time_t bmax_time = times[times.size()-1] + bbuffer;
    bsplines::BSplineFitter<TestSplineBias>::initUniformSplineWithInterpolation(
        splinebias,min_time, max_time, times, biasdata, numOfSegments);
    //splinebias.initConstantUniformSpline(bmin_time, bmax_time, numOfSegmentsbias, Eigen::Matrix<double, 6, 1>::Zero());

    ::ceres::Problem::Options problemOptions;

//      problemOptions.manifold_ownership =
//          ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
//      problemOptions.loss_function_ownership =
//          ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
//      problemOptions.cost_function_ownership =
//          ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
//      //problemOptions.enable_fast_parameter_block_removal = true;
      ::ceres::Problem problem(problemOptions);

    int count = 0;
    bsplines::RotationLocalParamization *so3manifold =
        new bsplines::RotationLocalParamization();
    for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
         iter++, count++) {
      problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
    }
    for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd();
         iter++, count++) {
      problem.AddParameterBlock(iter->getControlVertex().data(), 3);
    }
    for (auto iter = splinebias.getAbsoluteBegin(); iter != splinebias.getAbsoluteEnd(); iter++, count++){
        problem.AddParameterBlock(iter->getControlVertex().data(),6);
    }
    //optimize PostionPriorFactor, RotationPriorFactor
    for(size_t i = 0; i < keytimes.size(); i++){
        spline_time_t measurementTime = keytimes[i];
        Eigen::Matrix<double,3,1> measured_pW = keyTdata[i];
        std::pair<PositionPriorFactor*, std::vector<double *>> res =
            addPositionPriorFactor(problem, splineT, measured_pW, measurementTime);
    }
    for(size_t i = 0; i < keytimes.size(); i++){
        spline_time_t measurementTime = keytimes[i];
        Eigen::Quaterniond measured_qW(keyRdata[i][3],keyRdata[i][0],keyRdata[i][1],keyRdata[i][2]);
        std::pair<RotationPriorFactor*, std::vector<double *>> res =
            addRotationPriorFactor(problem, splineR, measured_qW, measurementTime);
    }
    //optimize RelativeRotationFactor , RelativePositionFactor
    for(size_t i = 0; i < times.size() -1 ; i++){
        spline_time_t measurementTimeCur = times[i];
        spline_time_t measurementTimeNext = times[i+1];
        Eigen::Quaterniond measured_relrot;
        Eigen::Quaterniond qA(Rdata[i]);
        Eigen::Quaterniond qB(Rdata[i+1]);
        measured_relrot = qA.conjugate() * qB;
        std::pair<RelativeRotationFactor*, std::vector<double*>> res =
              addRelativeRotationFactor(problem,splineR,measured_relrot,measurementTimeCur,measurementTimeNext);
    }

    for(size_t i = 0; i < times.size() - 1; i++){
        spline_time_t measurementTimeCur = times[i];
        spline_time_t measurementTimeNext = times[i+1];
        Eigen::Matrix<double,3,1> measured_relpos = Tdata[i+1] - Tdata[i];
        std::pair<RelativePositionFactor*, std::vector<double*>> res =
              addRelativePositionFactor(problem,splineR,splineT,measured_relpos,measurementTimeCur,measurementTimeNext);
    }
    //optimize RelativeMotionFactor
    size_t delta = 4;
    for(size_t i = 0; i < times.size() - delta; i+=delta){
        spline_time_t measurementTimeCur = times[i];
        spline_time_t measurementTimeNext = times[i+delta];

        Eigen::Matrix<double,6,1> measured_bias;
        measured_bias.setZero();
        std::pair<RelativeMotionFactor*, std::vector<double*>> res =
              addRelativeMotionFactor(problem,splinebias,measured_bias,measurementTimeCur,measurementTimeNext);
    }
    //optimize accelfactor, Gyrofactor

//    for (size_t i = 0; i < acc_datas.size(); i++) {
//      spline_time_t measurementTime = imu_t[i];
//      if (measurementTime < times[0] || measurementTime > times[times.size()-1]) {
//        continue;
//      }
//      std::pair<AccelT *, std::vector<double *>> res =
//          addAccelMeasurement(problem, splineR, splineT, splinebias, measurementTime, *acc_datas[i]);
//    }

//    for (size_t i = 0; i < gyro_datas.size(); i++) {
//      spline_time_t measurementTime = imu_t[i];
//      if (measurementTime < times[0] || measurementTime > times[times.size()-1]) {
//        continue;
//      }

//      std::pair<GyroT *, std::vector<double *>> res_gyro =
//          addGyroMeasurement(problem,splineR,splinebias,measurementTime, *gyro_datas[i]);
//    }
    std::cout << "start optimization" << std::endl;
    optimize(problem);
    std::cout << "finished optimize" << std::endl;
    //saving the results

    std::ofstream out;

    std::string pathfile = "dense_poses_400hz.txt";
    out.open(pathfile, std::ios::out);
    if (!out) {
      std::cout << "文件打开失败！" << std::endl;
    }
    out << std::fixed;
    time_t start = splineT.getMinTime() + 1000000000;
    time_t end = splineT.getMaxTime() - 1000000000;
    time_t current = start;
    while(current <= end){
        auto evaluatorR = splineR.template getEvaluatorAt<2>(current);
        auto evaluatorT = splineT.template getEvaluatorAt<2>(current);
        TestSplineSO3::point_t R = evaluatorR.eval();
        TestSpline::point_t t = evaluatorT.eval();
        out << current <<" ";
        out << t[0] << " " << t[1] << " " << t[2] << " " ;
        out << R[0] << " " << R[1] << " " << R[2] << " "
                        << R[3];
        out << std::endl;
        current += 1000000000/400;
    }
    out.close();
}

} // namespace
