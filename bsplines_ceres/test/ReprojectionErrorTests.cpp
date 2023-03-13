
#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/SO3RelMotion.hpp>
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
typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using PositionPriorT =
    bsplines::PositionPrior<TestSpline::SplineOrder, TestSpline::TimePolicy,
                            TestSpline::scalar_t>;
using ReprojectionT = bsplines::Reprojectionfactor<TestSplineSO3::SplineOrder,
                                                   TestSplineSO3::TimePolicy,
                                                   TestSplineSO3::scalar_t>;
using AccelT =
    bsplines::Accelfactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
                          TestSplineSO3::scalar_t>;
using GyroT =
    bsplines::Gyrofactor<TestSplineSO3::SplineOrder, TestSplineSO3::TimePolicy,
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
std::pair<ReprojectionT *, std::vector<double *>> addReprojectionFactor(
    ceres::Problem &problem, TestSplineSO3 &splineR, TestSpline &splineT,
    double &sensorDelay, Eigen::Vector3d &vectorX,
    Eigen::Matrix<double, 8, 1> intrinsics, Eigen::Matrix<double, 3, 3> R_CB,
    Eigen::Matrix<double, 3, 1> p_CB, spline_time_t measurementTime,
    const Eigen::Vector2d &mz) {
  ReprojectionT *RT(new ReprojectionT(measurementTime, mz, intrinsics, R_CB, p_CB,
                                      splineR, splineT));
  // find the necessary vertices
  // spline_duration_t buffer(0);
  // spline_duration_t delay(sensorDelay);
  // spline_time_t beginTimeR = splineR.clampTime(measurementTime + delay -
  // buffer); spline_time_t endTimeR = splineR.clampTime(measurementTime + delay
  // + buffer); spline_time_t beginTimeT = splineR.clampTime(measurementTime +
  // delay - buffer); spline_time_t endTimeT = splineR.clampTime(measurementTime
  // + delay + buffer);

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
  //RT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      RT, NULL,
      /*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
  problem.SetParameterBlockConstant(&sensorDelay);
  problem.SetParameterBlockConstant(vectorX.data());

  /*{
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
  }*/
  return std::make_pair(RT, vec);
}

std::pair<AccelT *, std::vector<double *>>
addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    TestSpline &splineT, double& sensorDelay, spline_time_t measurementTime, Eigen::Vector3d &bias,
                    const Eigen::Vector3d &ma) {
  spline_duration_t delay(sensorDelay);
  spline_time_t t = measurementTime + delay;
  AccelT *AT(new AccelT(measurementTime, ma, splineR, splineT));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(t);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(t);
  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(t);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  tiT = splineT.getSegmentIterator(t);

  AT->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItT);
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
  vec.emplace_back(bias.data());
  AT->AddParameterBlock(3);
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
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR, double& sensorDelay,
                    spline_time_t measurementTime, Eigen::Vector3d &bias,
                    const Eigen::Vector3d &mw) {
  spline_duration_t delay(sensorDelay);
  spline_time_t t = measurementTime + delay;
  GyroT *GT(new GyroT(t, mw, splineR));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(t);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(t);


  GT->setControlVertexRange(firstRelevantControlVertexItR);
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

  vec.emplace_back(bias.data());
  GT->AddParameterBlock(3);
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

TEST(ReprojectionErrorTestSuite, LoadVimap) {
  std::string folder =
      "src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo";
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;
}

void generateData(std::vector<time_t> &t,
                  std::vector<TestSplineSO3::point_t,
                              Eigen::aligned_allocator<TestSplineSO3::point_t>>
                      &tempR,
                  std::vector<TestSpline::point_t,
                              Eigen::aligned_allocator<TestSpline::point_t>>
                      &tempT) {
  TestSpline::point_t p;
  p.setZero();
  int numberOfInterpolationPoints = 50;
  for (int i = 0; i < numberOfInterpolationPoints; i++) {
    p = p + 0.1 * TestSpline::tangent_vector_t::Random(3);
    tempT.push_back(p);
  }

  for (int i = 0; i < numberOfInterpolationPoints; i++) {
    auto q = Eigen::Quaternion<double>::UnitRandom();
    tempR.push_back(q.coeffs());
    t.push_back(1e8 * i + 1e9);
  }
}

void loadData(const std::string &folder,
              std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> &t,
    std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT) {
  vmap->loadVimapFromFolder(folder);
  vmap->check();

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    t.push_back(vmap->vertices()[i].time_ns);
  }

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

void initSpline(const std::vector<time_t> &t,
    const std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
  const std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT, int numberOfSegments, TestSplineSO3 &splineR, TestSpline &splineT) {
  double lambda = 0.0001;
  time_t buffer = 3e8;
  time_t min_time = t[0] - buffer;
  time_t max_time = t[t.size() - 1] + buffer;

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, t, tempR, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, t, tempT, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);

  /*bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, t, tempR, numberOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, t, tempT, numberOfSegments);*/
}

void addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, bsplines::RotationLocalParamization *so3manifold,
                         TestSpline &splineT, double &sensorDelay) {
  int count = 0;
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
  }
  for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
  }

  problem.AddParameterBlock(&sensorDelay, 1);
}

void initCameraParams(Eigen::Matrix<double, 3, 3> &R_CB,
                          Eigen::Matrix<double, 3, 1> &p_CB,
                      Eigen::Matrix<double, 8, 1> &intrinsics) {
  Eigen::Matrix<double, 4, 4> TBC;
  /*TBC(0, 0) = 0.0148655429818;
  TBC(0, 1) = -0.999880929698;
  TBC(0, 2) = 0.00414029679422;
  TBC(0, 3) = -0.0216401454975;
  TBC(1, 0) = 0.999557249008;
  TBC(1, 1) = 0.0149672133247;
  TBC(1, 2) = 0.025715529948;
  TBC(1, 3) = -0.064676986768;
  TBC(2, 0) = -0.0257744366974;
  TBC(2, 1) = 0.00375618835797;
  TBC(2, 2) = 0.999660727178;
  TBC(2, 3) = 0.00981073058949;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;*/
  // TUM VI TBC
  TBC(0, 0) = -0.999525037971;
  TBC(0, 1) = 0.007501920432;
  TBC(0, 2) = -0.029890126429;
  TBC(0, 3) = 0.04557484;
  TBC(1, 0) = 0.02961533994;
  TBC(1, 1) = -0.034397359988;
  TBC(1, 2) = -0.998969345509;
  TBC(1, 3) = -0.07116180;
  TBC(2, 0) = -0.008522329983;
  TBC(2, 1) = -0.999380079257;
  TBC(2, 2) =  0.034158850624;
  TBC(2, 3) = -0.04468125;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;
  Eigen::Matrix<double, 4, 4> T_CB = TBC.inverse();
  R_CB = T_CB.block(0, 0, 3, 3);
  p_CB = T_CB.block(0, 3, 3, 1);

  // intrinsics << 458.654,457.296,-0.28340811,0.07395907,0.00019359,1.76187114*1e-5,367.215,248.375;
  //intrinsics << 458.654, 457.296, 0.0, 0.0, 0.0, 0.0, 367.215, 248.375;
  //TUM VI
  intrinsics << 190.97847715128717, 190.9733070521226,0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
      0.00020293673591811182, 254.93170605935475, 256.8974428996504;
}

TEST(ReprojectionErrorTestSuite, OptimizeWithRandomInit) {
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::default_random_engine generator;
  std::normal_distribution<double> landmark_noise(0.0, 0.5);


  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<time_t> times;
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;

  generateData(times, tempR, tempT);
  int numberOfSegments = 100;

  TestSplineSO3 splineR;
  TestSpline splineT;
  initSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);

  ceres::Problem problem;
  double sensorDelay = 0;
  bsplines::RotationLocalParamization *so3manifold =
      new bsplines::RotationLocalParamization();
  addParameterBlocks(problem, splineR, so3manifold, splineT, sensorDelay);

  Eigen::Matrix<double, 3, 3> R_CB;
  Eigen::Matrix<double, 3, 1> p_CB;
  Eigen::Matrix<double, 8, 1> intrinsics;
  initCameraParams(R_CB, p_CB, intrinsics);

  std::vector<ReprojectionT *> reprojectionErrors;
  std::vector<std::vector<double *>> parameters;
  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < times.size(); ++i) {
    spline_time_t measurementTime = times[i];
    auto evaluatorT = splineT.template getEvaluatorAt<2>(times[i]);
    Eigen::Vector3d t = evaluatorT.eval();
    auto evaluatorR = splineR.template getEvaluatorAt<2>(times[i]);
    TestSplineSO3::point_t R = evaluatorR.eval();
    Eigen::Map<Eigen::Quaternion<double>> q(R.data());
    Eigen::Matrix3d R_WB = q.toRotationMatrix();
    Eigen::Matrix4d T;
    T.block(0, 0, 3, 3) = R_WB * R_CB.transpose();
    T.block(0, 3, 3, 1) = t + R_WB * p_CB;
    T(3, 0) = 0;
    T(3, 1) = 0;
    T(3, 2) = 0;
    T(3, 3) = 1;

    for (size_t j = 0; j < 10; j++) {
      Eigen::Vector2d tempMz;
      tempMz[0] = rand() % 750 + 1;
      tempMz[1] = rand() % 480 + 1;
      double tempDepth = rand() % 100 + 1;
      double cu = intrinsics[6];
      double cv = intrinsics[7];
      double fx = intrinsics[0];
      double fy = intrinsics[1];
      double x_dis = (tempMz[0] - cu) / fx;
      double y_dis = (tempMz[1] - cv) / fy;
      double Px = x_dis * tempDepth;
      double Py = y_dis * tempDepth;
      Eigen::Vector4d P;
      P[0] = Px;
      P[1] = Py;
      P[2] = tempDepth;
      P[3] = 1;
      Eigen::Vector4d X;
      X = T * P;
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      double noise = landmark_noise(generator);
      (*VectorX)[0] = X[0] + noise;
      (*VectorX)[1] = X[1] + noise;
      (*VectorX)[2] = X[2] + noise;
      VectorXArray.push_back(VectorX);
      std::pair<ReprojectionT *, std::vector<double *>> res =
          addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                *VectorX, intrinsics, R_CB, p_CB,
                                measurementTime, tempMz);
      reprojectionErrors.push_back(res.first);
      parameters.emplace_back(res.second);
    }
  }

  optimize(problem);
}

void uniformVisualOptimization(const std::string &folder, int knotFrequency) {
  std::cout << "\nFolder: " << folder << ", knotFrequency " << knotFrequency << ".\n";
  unsigned seed;
  seed = 47;
  srand(seed);
  std::default_random_engine generator;
  std::normal_distribution<double> image_noise(0.0, 2.0);

  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::vector<time_t> times;
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  loadData(folder, vmap, times, tempR, tempT);

  TestSplineSO3 splineR;
  TestSpline splineT;
  int numberOfSegments = int((times[times.size()-1] - times[0]) * knotFrequency * 1e-9);
  std::cout << "Number of uniform segments " << numberOfSegments << "\n";
  initSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);

  ceres::Problem problem;
  double sensorDelay = 0;
  bsplines::RotationLocalParamization *so3manifold =
      new bsplines::RotationLocalParamization();
  addParameterBlocks(problem, splineR, so3manifold, splineT, sensorDelay);

  Eigen::Matrix<double, 3, 3> R_CB;
  Eigen::Matrix<double, 3, 1> p_CB;
  Eigen::Matrix<double, 8, 1> intrinsics;
  initCameraParams(R_CB, p_CB, intrinsics);

  std::vector<ReprojectionT *> reprojectionErrors;
  std::vector<std::vector<double *>> parameters;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < times.size(); ++i) {
    //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
      spline_time_t measurementTime;
      if(vmap->vertices().size() != vmap->validKeypoints().size()){
           measurementTime = times[i/2];
      }
      else{
           measurementTime = times[i];
     }
    for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
      Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
      //double noise = image_noise(generator);
      double noise = 0;
      mz[0] += noise;
      mz[1] += noise;
      size_t Xid = vmap->validKeypoints()[i].corner_ids[j];
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      for (size_t k = 0; k < vmap->landmarks().size(); k++) {
        if (Xid == vmap->landmarks()[k].landmark_index) {
          (*VectorX)[0] = vmap->landmarks()[k].position[0];
          (*VectorX)[1] = vmap->landmarks()[k].position[1];
          (*VectorX)[2] = vmap->landmarks()[k].position[2];
          VectorXArray.emplace_back(VectorX);
          break;
        }
      }
      std::pair<ReprojectionT *, std::vector<double *>> res =
          addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                *VectorX, intrinsics, R_CB, p_CB, measurementTime,
                                mz);

      reprojectionErrors.push_back(res.first);
      parameters.emplace_back(res.second);
    }
  }

  optimize(problem);
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimization.txt";
  outcsv1.open(pathfile, std::ios::out);
  if (!outcsv1) {
    std::cout << "文件打开失败！" << std::endl;
  }
  outcsv1 << std::fixed;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    outcsv1 << times[i]  << " ";

    auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
    auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
    TestSplineSO3::point_t R = evaluatorR.eval();
    TestSpline::point_t T = evaluatorT.eval();
    outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
            << " " << R[2] << " " << R[3];
    outcsv1 << std::endl;
  }
  outcsv1.close();
}

void nonuniformVisualOptimization(const std::string &folder, int initialKnotFrequency) {
    std::cout << "\nFolder: " << folder << ", initialKnotFrequency " << initialKnotFrequency << ".\n";
    TestSpline splineT;
    TestSplineSO3 splineR;
    TestSpline uniformSplineT;
    TestSplineSO3 uniformSplineR;
    unsigned seed;
    seed = 47;
    srand(seed);
    std::default_random_engine generator;
    std::normal_distribution<double> rot_distribution(0, 0.017);
    std::normal_distribution<double> trans_distribution(0, 0.02);
    std::normal_distribution<double> image_noise(0.0, 2.0);

    double sensorDelay = 0;
    Eigen::Matrix<double, 8, 1> intrinsics;
    //intrinsics << 458.654, 457.296, 0, 0, 0, 0, 367.215, 248.375;
    //intrinsics << 458.654,457.296,-0.28340811,0.07395907,0.00019359,1.76187114*1e-5,367.215,248.375;
    //TUM VI
    intrinsics << 190.97847715128717, 190.9733070521226,0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
        0.00020293673591811182, 254.93170605935475, 256.8974428996504;
    // camera extrinsics with repect to the body frame in EuRoC
    Eigen::Matrix<double, 4, 4> TBC;
    /*TBC(0, 0) = 0.0148655429818;
    TBC(0, 1) = -0.999880929698;
    TBC(0, 2) = 0.00414029679422;
    TBC(0, 3) = -0.0216401454975;
    TBC(1, 0) = 0.999557249008;
    TBC(1, 1) = 0.0149672133247;
    TBC(1, 2) = 0.025715529948;
    TBC(1, 3) = -0.064676986768;
    TBC(2, 0) = -0.0257744366974;
    TBC(2, 1) = 0.00375618835797;
    TBC(2, 2) = 0.999660727178;
    TBC(2, 3) = 0.00981073058949;
    TBC(3, 0) = 0.0;
    TBC(3, 1) = 0.0;
    TBC(3, 2) = 0.0;
    TBC(3, 3) = 1.0;*/
    // TUM VI TBC
    TBC(0, 0) = -0.999525037971;
    TBC(0, 1) = 0.007501920432;
    TBC(0, 2) = -0.029890126429;
    TBC(0, 3) = 0.04557484;
    TBC(1, 0) = 0.02961533994;
    TBC(1, 1) = -0.034397359988;
    TBC(1, 2) = -0.998969345509;
    TBC(1, 3) = -0.07116180;
    TBC(2, 0) = -0.008522329983;
    TBC(2, 1) = -0.999380079257;
    TBC(2, 2) =  0.034158850624;
    TBC(2, 3) = -0.04468125;
    TBC(3, 0) = 0.0;
    TBC(3, 1) = 0.0;
    TBC(3, 2) = 0.0;
    TBC(3, 3) = 1.0;
    Eigen::Matrix<double, 4, 4> T_CB = TBC.inverse();
    Eigen::Matrix<double, 3, 3> R_CB = T_CB.block(0, 0, 3, 3);
    Eigen::Matrix<double, 3, 1> p_CB = T_CB.block(0, 3, 3, 1);

    double lambda = 0.0001;
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    vmap->loadVimapFromFolder(folder);
    std::vector<spline_time_t> times;
    for (size_t i = 0; i < vmap->vertices().size(); i++) {
      times.push_back(vmap->vertices()[i].time_ns);
    }
    time_t buffer = 3 * 1e9 / 10;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size() - 1] + buffer;
    int numberOfSegments = int((max_time - min_time) * initialKnotFrequency / 1e9);
    std::cout<<"number of proposal segments:"<<numberOfSegments<<std::endl;
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>>
            uniformR;
    for(size_t i = 0; i < vmap->vertices().size(); i++){
        uniformR.emplace_back(vmap->vertices()[i].q_WS_.coeffs().normalized());
    }
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>>
            uniformT;
    for(size_t i = 0; i < vmap->vertices().size(); i++){
        uniformT.emplace_back(vmap->vertices()[i].p_WS_);
    }
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        uniformSplineR, min_time, max_time, times, uniformR, int(numberOfSegments * 0.7));
    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        uniformSplineT, min_time, max_time, times, uniformT, int(numberOfSegments * 0.7));
    std::cout<<"uniform spline initializition done!"<<std::endl;
    std::vector<spline_time_t> imu_t;
    for (size_t i = 0; i < vmap->imuData().size(); i++) {
      imu_t.push_back(vmap->imuData()[i].sec_ * 1e9 + vmap->imuData()[i].nsec_);
    }
    std::vector<double> acc_metrics(numberOfSegments);
    std::vector<double> numofknots;
    std::vector<double> accs;
    std::vector<double> gyros;
    spline_time_t imu_index = 0;
//    std::cout<<"acc_metrics:"<<std::endl;
    for (int i = 0; i < numberOfSegments; i++){
        time_t start = min_time + i * 1e8;
        time_t end = min_time + (i + 1) * 1e8;
        while(imu_index < (int)imu_t.size() && imu_t[imu_index] < start) imu_index++;
        double acc_metric = 0;
        double gyro_metric = 0;
        int num = 0;
        while(imu_index < (int)imu_t.size() && imu_t[imu_index] < end){
            //计算1个segment里面的所有imu数据的加速度模的平均值作为量度来判断是否这个segment需要设置节点
            Eigen::Matrix<double,3,1> ma;
            ma[0] = vmap->imuData()[imu_index].a_[0];
            ma[1] = vmap->imuData()[imu_index].a_[1];
            ma[2] = vmap->imuData()[imu_index].a_[2];
            auto evaluatorR = uniformSplineR.template getEvaluatorAt<2>(imu_t[imu_index]);
            auto evaluatorT = uniformSplineT.template getEvaluatorAt<2>(imu_t[imu_index]);
            TestSpline::point_t a_w = evaluatorT.evalD(2);
            TestSpline::point_t w = evaluatorR.evalAngularVelocityLocal();
//            std::cout<<"a_w:"<<a_w.transpose()<<", w:"<<w.transpose()<<"\n";
            double norm_a = sqrt(a_w[0]*a_w[0] + a_w[1]*a_w[1] + a_w[2]*a_w[2]);
            double norm_w = sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
            acc_metric += norm_a;
            gyro_metric += norm_w;
            num++;
            imu_index++;
        }
        if (num == 0) {
          num = 1;
        }
        acc_metric /= num;
        gyro_metric /= num;
        accs.emplace_back(acc_metric);
        gyros.emplace_back(gyro_metric);
        acc_metrics[i] = acc_metric + gyro_metric;
//        std::cout<<acc_metric<<std::endl;
    }
    std::ofstream outcsv;
    std::string pathfile_knot = "knotdensity.txt";
    outcsv.open(pathfile_knot, std::ios::out);
    if (!outcsv) {
      std::cout << "文件打开失败！" << std::endl;
    }
    outcsv << std::fixed;
    double threshold = 0.01; //acc_norm therehold
    std::vector<time_t> starttoendValidKnots;
    starttoendValidKnots.emplace_back(min_time);
    double n = 0;
    for (int i = 0; i < numberOfSegments - 1; i++){
        if((i%10)==0){
            outcsv<<n;
            outcsv<<std::endl;
            n = 0;
        }
        if(acc_metrics[i] < threshold) continue;
        spline_time_t validknot = min_time + (i + 1) * 1e8;
        starttoendValidKnots.emplace_back(validknot);
        n++;
    }
    outcsv.close();
    std::ofstream outcsvacc;
    std::ofstream outcsvgyro;
    std::string result1 = "acc_data.txt";
    std::string result2 = "gyro_data.txt";
    outcsvacc.open(result1, std::ios::out);
    outcsvgyro.open(result2, std::ios::out);
    if(!outcsvacc){
        std::cout<<"error";
    }
    if(!outcsvgyro){
        std::cout<<"error";
    }
    double temp_a = 0;
    double temp_g = 0;
    for (int i = 0; i < numberOfSegments - 1; i++){
        temp_a += accs[i];
        temp_g += gyros[i];
        if((i+1)%10 == 0){
            temp_a /= 10.0;
            temp_g /= 10.0;
            outcsvacc<<temp_a<<std::endl;
            outcsvgyro<<temp_g<<std::endl;
            temp_a = 0;
            temp_g = 0;
        }
    }
    outcsvacc.close();
    outcsvgyro.close();
    starttoendValidKnots.emplace_back(max_time);
    std::cout<<"number of nonuniform knots is:"<<starttoendValidKnots.size()<<std::endl;
    bsplines::DeltaFreeKnotGenerator<TestSplineSO3::TimePolicy> knotGeneratorR(4,starttoendValidKnots);
    bsplines::DeltaFreeKnotGenerator<TestSpline::TimePolicy> knotGeneratorT(4,starttoendValidKnots);

    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>>
        tempR;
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

    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>>
        tempT;
    for (size_t i = 0; i < vmap->vertices().size(); i++) {
      //double noise = trans_distribution(generator);
      double noise = 0;
      TestSpline::point_t t = vmap->vertices()[i].p_WS_;
      t[0] += noise;
      t[1] += noise;
      t[2] += noise;
      tempT.emplace_back(t);
    }

    bsplines::BSplineFitter<TestSplineSO3>::initSplineWithInterpolation(
        splineR, knotGeneratorR, times, tempR);
    bsplines::BSplineFitter<TestSpline>::initSplineWithInterpolation(
        splineT, knotGeneratorT, times, tempT);

    /*bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        splineR, min_time, max_time, times, tempR, numberOfSegments);
    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        splineT, min_time, max_time, times, tempT, numberOfSegments);*/


    /*bsplines::BSplineFitter<TestSplineSO3>::initSpline(
        splineR, knotGeneratorR, times, tempR, lambda,
        bsplines::FittingBackend::DENSE);
    bsplines::BSplineFitter<TestSpline>::initSpline(
        splineT, knotGeneratorT, times, tempT, lambda,
        bsplines::FittingBackend::DENSE);*/
    std::cout<<"Nonuniform spline initializition done!"<<std::endl;
    ceres::Problem problem;
    int count = 0;
    bsplines::RotationLocalParamization *so3manifold =
        new bsplines::RotationLocalParamization();
    for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
         iter++, count++) {
      problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
    }

    std::ofstream outcsv2;

    std::string pathfile2 = "maplab.txt";
    outcsv2.open(pathfile2, std::ios::out);
    if (!outcsv2) {
      std::cout << "文件打开失败！" << std::endl;
    }

    outcsv2 << std::fixed;
    for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      outcsv2 << times[i]  << " ";

      auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
      auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      outcsv2 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3];
      outcsv2 << std::endl;
    }
    outcsv2.close();

    std::vector<ReprojectionT *> reprojectionErrors;
    std::vector<std::vector<double*>> parameters;

    std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
    //R_CB.setIdentity();
    //p_CB.setZero();

    for (size_t i = 0; i < vmap->validKeypoints().size(); ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间  
      //需要加入 numofcamera 的判断，因为当只有一个相机的时候，times和validkeypoints的意义对应的，但是如果是2的话就不是了
      spline_time_t measurementTime;
      if(vmap->vertices().size() != vmap->validKeypoints().size()){
           measurementTime = times[i/2];
      }
      else{
           measurementTime = times[i];
     }
      auto evaluatorR = splineR.template getEvaluatorAt<2>(measurementTime);
      auto evaluatorT = splineT.template getEvaluatorAt<2>(measurementTime);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
        Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
        //double noise = image_noise(generator);
        double noise = 0;
        mz[0] += noise;
        mz[1] += noise;
        size_t Xid = vmap->validKeypoints()[i].corner_ids[j];
        // std::cout<<"Xid:"<<Xid<<std::endl;
        bool is_find = false;
        std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
        for (size_t k = 0; k < vmap->landmarks().size(); k++) {
          if (Xid == vmap->landmarks()[k].landmark_index) {
            (*VectorX)[0] = vmap->landmarks()[k].position[0];
            (*VectorX)[1] = vmap->landmarks()[k].position[1];
            (*VectorX)[2] = vmap->landmarks()[k].position[2];
            is_find = true;
            // std::cout<<"VectorX:"<<VectorX<<std::endl;
            VectorXArray.emplace_back(VectorX);
            break;
          }
        }
        if(Xid == size_t(-1)) is_find = false;
        // handle the exception in the maplab2.0 case
        if(!is_find){
            std::cout<<"can't find match!" << std::endl;
            continue;
         }
        // Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);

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

        double invz = 1.0 / p[2];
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
        predicted_z[1] = y_dis;
        Eigen::Matrix<double, 2, 1> reproRes;
        reproRes = predicted_z - measured_z_;
        if(abs(reproRes[0]) >= 10 || abs(reproRes[1]) >= 10){
                    std::cout<< "res:" << reproRes << std::endl;
                    std::cout << "this observations is invalid!" << std::endl;
                    continue;
        }

        std::pair<ReprojectionT *, std::vector<double *>> res =
            addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                  *VectorX, intrinsics, R_CB, p_CB, measurementTime,
                                  mz);

        reprojectionErrors.push_back(res.first);
        parameters.emplace_back(res.second);
      }
    }
    std::cout << "Optimizing the problem..." << std::endl;

    optimize(problem);
    std::ofstream outcsv1;

    std::string pathfile = "vertices_after_optimization_Stereo_nonuniform.txt";
    outcsv1.open(pathfile, std::ios::out);
    if (!outcsv1) {
      std::cout << "文件打开失败！" << std::endl;
    }
    std::cout << "Saving optimized vertices...\n";
    outcsv1 << std::fixed;
    for (size_t i = 0; i < vmap->vertices().size(); ++i) {

      auto evaluatorR = splineR.template getEvaluatorAt<2>(times[i]);
      auto evaluatorT = splineT.template getEvaluatorAt<2>(times[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      if(abs(T[0]) > 2 || abs(T[1]) > 2 || abs(T[2]) > 2) continue;
      outcsv1 << times[i]  << " ";
      outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3];
      outcsv1 << std::endl;
    }
    outcsv1.close();
}

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInitAndNonUniformSpline) {
  //std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH01/Stereo";
  //std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/MH01";
  std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/room1";
  //nonuniformVisualOptimization(folder, 5);
  nonuniformVisualOptimization(folder, 10);
  //nonuniformVisualOptimization(folder, 20);
}

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInit) {
  //std::string folder = "../../../src/aslam_splines/bsplines_ceres/test/data/MH01/Stereo";
  std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/room1";
  //uniformVisualOptimization(folder, 5);
  //uniformVisualOptimization(folder, 10);
  uniformVisualOptimization(folder, 20);
  //uniformVisualOptimization(folder, 40);
}

TEST(StereoInertialTestSuite, OptimizeFromORBSLAMInit) {
  TestSpline splineT;
  TestSplineSO3 splineR;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, 0.017);
  std::normal_distribution<double> trans_distribution(0, 0.02);
  std::normal_distribution<double> image_noise(0.0, 2.0);

  double lambda = 0.0001;
  std::string folder =
      "../../../src/aslam_splines/bsplines_ceres/test/maplab/room1";
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;
  //  std::shared_ptr<vio::VimapContainer> vmap(new
  //  vio::VimapContainer(folder));
  // if(!vmap->createValidKeypoints())std::cout<<"create error!"<<std::endl;
  std::vector<spline_time_t> times;
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    times.push_back(vmap->vertices()[i].time_ns);
  }
  // int numberOfSegments=100;
  int numberOfSegments = int((times[times.size()-1] - times[0]) * 1e-8);
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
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

    tempR.emplace_back(Rplus);
  }

  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    //double noise = trans_distribution(generator);
    double noise = 0;
    TestSpline::point_t t = vmap->vertices()[i].p_WS_;
    t[0] += noise;
    t[1] += noise;
    t[2] += noise;
    tempT.emplace_back(t);
  }
  //如何把读进来的四元数转换为point_t??
  // problem: 如何得到times以及numofsegments还有temp呢？？
  time_t buffer = 3 * 1e9 / 10;
  time_t min_time = times[0] - buffer;
  time_t max_time = times[times.size() - 1] + buffer;
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, times, tempR, numberOfSegments);

  /*(bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, times, tempR, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);*/
  // splineR.print();
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorR.eval()<<std::endl;
    std::cout<<std::endl;
  }*/
  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << std::endl;
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, times, tempT, numberOfSegments);
  /*bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, times, tempT, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);*/

  ceres::Problem problem;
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
  // ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelayCamera = 0;
  double sensorDelayImu = 0 ;
  Eigen::Matrix<double, 8, 1> intrinsics;
  //TUM VI
  intrinsics << 190.97847715128717, 190.9733070521226,0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
      0.00020293673591811182, 254.93170605935475, 256.8974428996504;
  //intrinsics << 458.654, 457.296, 0, 0, 0, 0, 367.215, 248.375;
  // camera extrinsics with repect to the body frame in MH03
  Eigen::Matrix<double, 4, 4> TBC;
  /*TBC(0, 0) = 0.0148655429818;
  TBC(0, 1) = -0.999880929698;
  TBC(0, 2) = 0.00414029679422;
  TBC(0, 3) = -0.0216401454975;
  TBC(1, 0) = 0.999557249008;
  TBC(1, 1) = 0.0149672133247;
  TBC(1, 2) = 0.025715529948;
  TBC(1, 3) = -0.064676986768;
  TBC(2, 0) = -0.0257744366974;
  TBC(2, 1) = 0.00375618835797;
  TBC(2, 2) = 0.999660727178;
  TBC(2, 3) = 0.00981073058949;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;*/

  // TUM VI TBC
  TBC(0, 0) = -0.999525037971;
  TBC(0, 1) = 0.007501920432;
  TBC(0, 2) = -0.029890126429;
  TBC(0, 3) = 0.04557484;
  TBC(1, 0) = 0.02961533994;
  TBC(1, 1) = -0.034397359988;
  TBC(1, 2) = -0.998969345509;
  TBC(1, 3) = -0.07116180;
  TBC(2, 0) = -0.008522329983;
  TBC(2, 1) = -0.999380079257;
  TBC(2, 2) =  0.034158850624;
  TBC(2, 3) = -0.04468125;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;


  Eigen::Matrix<double, 4, 4> T_CB = TBC.inverse();
  Eigen::Matrix<double, 3, 3> R_CB = T_CB.block(0, 0, 3, 3);
  Eigen::Matrix<double, 3, 1> p_CB = T_CB.block(0, 3, 3, 1);

  problem.AddParameterBlock(&sensorDelayCamera, 1);
  std::vector<ReprojectionT *> reprojectionErrors;
  // std::vector<std::vector<double*>> parameters;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
      spline_time_t measurementTime;
      if(vmap->vertices().size() != vmap->validKeypoints().size()){
           measurementTime = times[i/2];
      }
      else{
           measurementTime = times[i];
     }
    for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
      Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
      //double noise = image_noise(generator);
      double noise = 0;
      mz[0] += noise;
      mz[1] += noise;
      size_t Xid = vmap->validKeypoints()[i].corner_ids[j];
      // std::cout<<"Xid:"<<Xid<<std::endl;
      // std::cout<<"Vmap->landmarks.size():"<<vmap->landmarks().size()<<std::endl;
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      for (size_t k = 0; k < vmap->landmarks().size(); k++) {
        if (Xid == vmap->landmarks()[k].landmark_index) {
          (*VectorX)[0] = vmap->landmarks()[k].position[0];
          (*VectorX)[1] = vmap->landmarks()[k].position[1];
          (*VectorX)[2] = vmap->landmarks()[k].position[2];
          // std::cout<<"VectorX:"<<VectorX<<std::endl;
          VectorXArray.emplace_back(VectorX);
          break;
        }
      }
      // Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);
      std::pair<ReprojectionT *, std::vector<double *>> res =
          addReprojectionFactor(problem, splineR, splineT, sensorDelayCamera,
                                *VectorX, intrinsics, R_CB, p_CB, measurementTime,
                                mz);

      reprojectionErrors.push_back(res.first);
      // parameters.emplace_back(res.second);
    }
  }

  //优化 accelfactor, Gyrofactor
  std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
  std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;
  std::vector<spline_time_t> imu_t;
  for (size_t i = 0; i < vmap->imuData().size(); i++) {
    // std::cout<<"imu_time:"<<vmap->imuData().size()<<std::endl;
    imu_t.push_back(vmap->imuData()[i].sec_ * 1e9 + vmap->imuData()[i].nsec_);
  }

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
        addAccelMeasurement(problem, splineR, splineT, sensorDelayImu, measurementTime, *accbias, *ma);
  }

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
        addGyroMeasurement(problem,splineR, sensorDelayImu, measurementTime,*gyrobias, *mw);
  }

  optimize(problem);
  std::cout << "SensorDelay:" << sensorDelayCamera << std::endl;
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimization_Stereo_Intertial.txt";
  outcsv1.open(pathfile, std::ios::out);
  if (!outcsv1) {
    std::cout << "文件打开失败！" << std::endl;
  }
  outcsv1 << std::fixed;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    outcsv1 << times[i] << " ";

    auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
    auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
    TestSplineSO3::point_t R = evaluatorR.eval();
    TestSpline::point_t T = evaluatorT.eval();
    outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
            << " " << R[2] << " " << R[3];
    outcsv1 << std::endl;
  }
  outcsv1.close();
}

TEST(StereoInertialTestSuite, OptimizeFromORBSLAMInitWithNonUniformSpline) {
  TestSpline splineT;
  TestSplineSO3 splineR;
  TestSpline uniformSplineT;
  TestSplineSO3 uniformSplineR;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, 0.017);
  std::normal_distribution<double> trans_distribution(0, 0.02);
  std::normal_distribution<double> image_noise(0.0, 2.0);

  double lambda = 0.0001;
  std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/maplab/room1";
  //std::string folder = "src/aslam_splines/bsplines_ceres/test/maplab/room1";
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;
  std::vector<spline_time_t> times;
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    times.push_back(vmap->vertices()[i].time_ns);
  }
  time_t buffer = 3 * 1e9 / 10;
  time_t min_time = times[0] - buffer;
  time_t max_time = times[times.size() - 1] + buffer;
  int numberOfSegments = int((max_time - min_time) * 1e-8);
  std::cout<<"numberOfSegments:"<<numberOfSegments<<std::endl;
  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
          uniformR;
  for(size_t i = 0; i < vmap->vertices().size(); i++){
      uniformR.emplace_back(vmap->vertices()[i].q_WS_.coeffs());
  }
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
          uniformT;
  for(size_t i = 0; i < vmap->vertices().size(); i++){
      uniformT.emplace_back(vmap->vertices()[i].p_WS_);
  }
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      uniformSplineR, min_time, max_time, times, uniformR, numberOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      uniformSplineT, min_time, max_time, times, uniformT, numberOfSegments);

  /*bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      uniformSplineR, min_time, max_time, times, uniformR, 1150, lambda,
      bsplines::FittingBackend::DENSE);
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      uniformSplineT, min_time, max_time, times, uniformT, 1150, lambda,
      bsplines::FittingBackend::DENSE);*/
  std::vector<spline_time_t> imu_t;
  for (size_t i = 0; i < vmap->imuData().size(); i++) {
    imu_t.push_back(vmap->imuData()[i].sec_ * 1e9 + vmap->imuData()[i].nsec_);
  }
  std::vector<double> acc_metrics(numberOfSegments);
  spline_time_t imu_index = 0;
//  std::cout<<"acc_metrics:"<<std::endl;
  for (int i = 0; i < numberOfSegments; i++){
      time_t start = min_time + i * 1e8;
      time_t end = min_time + (i + 1) * 1e8;
      while(imu_index < imu_t.size() && imu_t[imu_index] < start) imu_index++;
      double acc_metric = 0;
      int num = 0;
      while(imu_index < (int)imu_t.size() && imu_t[imu_index] < end){
          //计算1个segment里面的所有imu数据的加速度模的平均值作为量度来判断是否这个segment需要设置节点
          Eigen::Matrix<double,3,1> ma;
          ma[0] = vmap->imuData()[imu_index].a_[0];
          ma[1] = vmap->imuData()[imu_index].a_[1];
          ma[2] = vmap->imuData()[imu_index].a_[2];
          auto evaluatorR = uniformSplineR.template getEvaluatorAt<2>(imu_t[imu_index]);
          auto evaluatorT = uniformSplineT.template getEvaluatorAt<2>(imu_t[imu_index]);
          TestSpline::point_t a_w = evaluatorT.evalD(2);
          std::cout<<"a_w:"<<a_w.transpose()<<std::endl;
          double norm_a = sqrt(a_w[0]*a_w[0] + a_w[1]*a_w[1] + a_w[2]*a_w[2]);
          // TODO(jhuai): shangjia, consider angular rate.
          acc_metric += norm_a;
          num++;
          imu_index++;
      }
      if (num == 0) {
        num = 1;
      }
      acc_metric /= num;
      acc_metrics[i] = acc_metric;
//      std::cout<<acc_metric<<std::endl;
  }
  double threshold = 0.1; //acc_norm therehold
  std::vector<time_t> starttoendValidKnots;
  starttoendValidKnots.emplace_back(min_time);
  for (int i = 0; i < numberOfSegments - 1; i++){
      if(acc_metrics[i] < threshold) continue;
      spline_time_t validknot = min_time + (i + 1) * 1e8;
      starttoendValidKnots.emplace_back(validknot);
  }
  starttoendValidKnots.emplace_back(max_time);
  std::cout<<"nonuniform knots number is:"<<starttoendValidKnots.size()<<std::endl;
  bsplines::DeltaFreeKnotGenerator<TestSplineSO3::TimePolicy> knotGeneratorR(4,starttoendValidKnots);
  bsplines::DeltaFreeKnotGenerator<TestSpline::TimePolicy> knotGeneratorT(4,starttoendValidKnots);



  std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      tempR;
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    double noise = rot_distribution(generator);
    // double noise = 0;
    Eigen::Matrix<double, 3, 1> delta;
    TestSplineSO3::point_t r = vmap->vertices()[i].q_WS_.coeffs();
    delta[0] = noise;
    delta[1] = noise;
    delta[2] = noise;
    Eigen::Matrix<double, 4, 1> Rplus;
    Rplus = hamilton::qplus(hamilton::axisAngle2quat(delta), r);

    tempR.emplace_back(Rplus);
  }

  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      tempT;
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    double noise = trans_distribution(generator);
    // double noise = 0;
    TestSpline::point_t t = vmap->vertices()[i].p_WS_;
    t[0] += noise;
    t[1] += noise;
    t[2] += noise;
    tempT.emplace_back(t);
  }



  bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
      splineR, min_time, max_time, times, tempR, numberOfSegments);
  bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
      splineT, min_time, max_time, times, tempT, numberOfSegments);

  /*bsplines::BSplineFitter<TestSplineSO3>::initSpline(
      splineR, knotGeneratorR, times, tempR, lambda,
      bsplines::FittingBackend::DENSE);
  bsplines::BSplineFitter<TestSpline>::initSpline(
      splineT, knotGeneratorT, times, tempT, lambda,
      bsplines::FittingBackend::DENSE);*/

  ceres::Problem problem;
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
  // ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelay = 0;
  Eigen::Matrix<double, 8, 1> intrinsics;

  //EuRoC intrinsics
  //intrinsics << 458.654, 457.296, 0, 0, 0, 0, 367.215, 248.375;
  //TUM VI
  intrinsics << 190.97847715128717, 190.9733070521226,0.0034823894022493434, 0.0007150348452162257, -0.0020532361418706202,
      0.00020293673591811182, 254.93170605935475, 256.8974428996504;

  // camera extrinsics with repect to the body frame in MH03
  Eigen::Matrix<double, 4, 4> TBC;
  // EuRoC TBC
  /*TBC(0, 0) = 0.0148655429818;
  TBC(0, 1) = -0.999880929698;
  TBC(0, 2) = 0.00414029679422;
  TBC(0, 3) = -0.0216401454975;
  TBC(1, 0) = 0.999557249008;
  TBC(1, 1) = 0.0149672133247;
  TBC(1, 2) = 0.025715529948;
  TBC(1, 3) = -0.064676986768;
  TBC(2, 0) = -0.0257744366974;
  TBC(2, 1) = 0.00375618835797;
  TBC(2, 2) = 0.999660727178;
  TBC(2, 3) = 0.00981073058949;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;*/

  // TUM VI TBC
  TBC(0, 0) = -0.999525037971;
  TBC(0, 1) = 0.007501920432;
  TBC(0, 2) = -0.029890126429;
  TBC(0, 3) = 0.04557484;
  TBC(1, 0) = 0.02961533994;
  TBC(1, 1) = -0.034397359988;
  TBC(1, 2) = -0.998969345509;
  TBC(1, 3) = -0.07116180;
  TBC(2, 0) = -0.008522329983;
  TBC(2, 1) = -0.999380079257;
  TBC(2, 2) =  0.034158850624;
  TBC(2, 3) = -0.04468125;
  TBC(3, 0) = 0.0;
  TBC(3, 1) = 0.0;
  TBC(3, 2) = 0.0;
  TBC(3, 3) = 1.0;

  Eigen::Matrix<double, 4, 4> T_CB = TBC.inverse();
  Eigen::Matrix<double, 3, 3> R_CB = T_CB.block(0, 0, 3, 3);
  Eigen::Matrix<double, 3, 1> p_CB = T_CB.block(0, 3, 3, 1);

  problem.AddParameterBlock(&sensorDelay, 1);
  std::vector<ReprojectionT *> reprojectionErrors;
  // std::vector<std::vector<double*>> parameters;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
    spline_time_t measurementTime = times[i];
    for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
      Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
      double noise = image_noise(generator);
      mz[0] += noise;
      mz[1] += noise;
      size_t Xid = vmap->validKeypoints()[i].corner_ids[j];
      // std::cout<<"Xid:"<<Xid<<std::endl;
      // std::cout<<"Vmap->landmarks.size():"<<vmap->landmarks().size()<<std::endl;
      std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
      for (size_t k = 0; k < vmap->landmarks().size(); k++) {
        if (Xid == vmap->landmarks()[k].landmark_index) {
          (*VectorX)[0] = vmap->landmarks()[k].position[0];
          (*VectorX)[1] = vmap->landmarks()[k].position[1];
          (*VectorX)[2] = vmap->landmarks()[k].position[2];
          // std::cout<<"VectorX:"<<VectorX<<std::endl;
          VectorXArray.emplace_back(VectorX);
          break;
        }
      }
      // Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);
      std::pair<ReprojectionT *, std::vector<double *>> res =
          addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                *VectorX, intrinsics, R_CB, p_CB, measurementTime,
                                mz);

      reprojectionErrors.push_back(res.first);
      // parameters.emplace_back(res.second);
    }
  }

  //优化 accelfactor, Gyrofactor
  std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
  std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;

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
        addAccelMeasurement(problem, splineR, splineT, sensorDelay, measurementTime, *accbias, *ma);
  }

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
        addGyroMeasurement(problem,splineR, sensorDelay, measurementTime,*gyrobias, *mw);
  }

  optimize(problem);
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimization_Stereo_Intertial_nonuniform.txt";
  outcsv1.open(pathfile, std::ios::out);
  if (!outcsv1) {
    std::cout << "文件打开失败！" << std::endl;
  }
  outcsv1 << std::fixed;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    outcsv1 << times[i] << " ";

    auto evaluatorR = splineR.template getEvaluatorAt<5>(times[i]);
    auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
    TestSplineSO3::point_t R = evaluatorR.eval();
    TestSpline::point_t T = evaluatorT.eval();
    outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
            << " " << R[2] << " " << R[3];
    outcsv1 << std::endl;
  }
  outcsv1.close();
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
TEST(SplineTest, initsplineWithInterpolation){
    std::string folder = "aslam_splines/bsplines_ceres/test/data/MH05/Stereo";
    int initialKnotFrequency = 10;
    TestSpline splineT;
    TestSplineSO3 splineR;
    TestSpline uniformSplineT;
    TestSplineSO3 uniformSplineR;
    unsigned seed;
    seed = 47;
    srand(seed);
    std::default_random_engine generator;
    std::normal_distribution<double> rot_distribution(0, 0.017);
    std::normal_distribution<double> trans_distribution(0, 0.02);
    std::normal_distribution<double> image_noise(0.0, 2.0);

    // double sensorDelay = 0;
    Eigen::Matrix<double, 8, 1> intrinsics;
    intrinsics << 458.654, 457.296, 0, 0, 0, 0, 367.215, 248.375;
    // camera extrinsics with repect to the body frame in MH03
    Eigen::Matrix<double, 4, 4> TBC;
    TBC(0, 0) = 0.0148655429818;
    TBC(0, 1) = -0.999880929698;
    TBC(0, 2) = 0.00414029679422;
    TBC(0, 3) = -0.0216401454975;
    TBC(1, 0) = 0.999557249008;
    TBC(1, 1) = 0.0149672133247;
    TBC(1, 2) = 0.025715529948;
    TBC(1, 3) = -0.064676986768;
    TBC(2, 0) = -0.0257744366974;
    TBC(2, 1) = 0.00375618835797;
    TBC(2, 2) = 0.999660727178;
    TBC(2, 3) = 0.00981073058949;
    TBC(3, 0) = 0.0;
    TBC(3, 1) = 0.0;
    TBC(3, 2) = 0.0;
    TBC(3, 3) = 1.0;
    Eigen::Matrix<double, 4, 4> T_CB = TBC.inverse();
    // Eigen::Matrix<double, 3, 3> R_CB = T_CB.block(0, 0, 3, 3);
    // Eigen::Matrix<double, 3, 1> p_CB = T_CB.block(0, 3, 3, 1);

    // double lambda = 0.0001;
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    vmap->loadVimapFromFolder(folder);
    std::vector<spline_time_t> times;
    for (size_t i = 0; i < vmap->vertices().size(); i++) {
      times.push_back(vmap->vertices()[i].time_ns);
    }
    time_t buffer = 3 * 1e9 / 10;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size() - 1] + buffer;
    int numberOfSegments = int((max_time - min_time) * initialKnotFrequency / 1e9);
    std::cout<<"number of proposal segments:"<<numberOfSegments<<std::endl;
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>>
            uniformR;
    for(size_t i = 0; i < vmap->vertices().size(); i++){
        uniformR.emplace_back(vmap->vertices()[i].q_WS_.coeffs().normalized());
    }
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>>
            uniformT;
    for(size_t i = 0; i < vmap->vertices().size(); i++){
        uniformT.emplace_back(vmap->vertices()[i].p_WS_);
    }
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        uniformSplineR, min_time, max_time, times, uniformR, int(numberOfSegments));
    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        uniformSplineT, min_time, max_time, times, uniformT, int(numberOfSegments));
    for (size_t i = 0; i < vmap->vertices().size(); ++i) {

      auto evaluatorR = uniformSplineR.template getEvaluatorAt<1>(times[i]);
      auto evaluatorT = uniformSplineT.template getEvaluatorAt<1>(times[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      std::cout << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3];
      std::cout << std::endl;
    }
}

TEST(SplineTest,IMUAccAndGyro){
    //read data file and initiate  bsplines R and T
    typedef bsplines::EuclideanBSpline<4,3,bsplines::NsecTimePolicy>::TYPE
            TestSpline;
    typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
    typedef TestSpline::TimePolicy::time_t spline_time_t;
    TestSplineSO3 splineR;
    TestSpline splineT;
    std::string datapath = "aslam_splines/bsplines_ceres/test/data/traj_GT_1127.txt";
    std::ifstream infile(datapath);
    if(!infile){
        std::cout<<"there is not a file!"<<std::endl;
    }
    std::string line;
    std::getline(infile,line);
    std::vector<spline_time_t> times;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>>
            Rdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>>
            Tdata;
    while(std::getline(infile,line)){
        std::stringstream ss(line);
        //stringstream 默认按照空格分割字符串
        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        double time;
        spline_time_t tempt;
        ss >> time >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        tempt = time * 1e9;
        times.emplace_back(tempt);
        Rdata.emplace_back(tempR.normalized());
        Tdata.emplace_back(tempT);
    }
    std::cout<<"data load done!"<<std::endl;
    Eigen::Vector3d gw(0, 0, -9.8);
    {
    std::ofstream out;
    std::string pathfile = "IMU_Acc_Gyro_numeric.txt";
    out.open(pathfile, std::ios::out);
    if(!out){
        std::cout<<"file open error!"<<std::endl;
    }
    std::cout<<"Saving results ... "<<std::endl;
    out<< std::fixed;
    out << "#" << "timestamp(ns)"<<" "<<"ax"<<" "<<"ay"<<" "<<"az"<<" "<<"wx"<<" "<<"wy"<<" "<<"wz"<<std::endl;
   
    int i = 1;
    time_t start = times[0];

    for (; i < Rdata.size() - 1; ++i) {
        time_t t = times[i];
        Eigen::Vector3d g = hamilton::quat2AxisAngle(hamilton::qplus(hamilton::quatInv(Rdata[i-1]), Rdata[i]));
        g /= ((times[i] - times[i-1]) * 1e-9);
        Eigen::Vector3d aw = (Tdata[i + 1] + Tdata[i-1] - 2 * Tdata[i]) / (((times[i] - times[i-1]) * 1e-9) * ((times[i] - times[i-1]) * 1e-9));
        aw -= gw;
        Eigen::Vector3d a = hamilton::quatRotate(hamilton::quatInv(Rdata[i]), aw);

        out << t <<" "<< a[0] << " " << a[1] << " " << a[2] << " ";
        out << g[0] << " " <<g[1] << " " << g[2] << std::endl;
    }
    out.close();
    }

    //Eigen::Vector4d dR = hamilton::qplus(hamilton::quatInv(Rdata[0]),Rdata[1]);
    //dR.normalize();
    //Eigen::Vector3d omega = hamilton::quat2AxisAngle(dR) * 24;
    //std::cout << "omega:" << omega.transpose() << std::endl;
    int KnotFrequency = 10;
    int numberOfSegments = int((times[times.size()-1]-times[0])* KnotFrequency  * 1e-9);
    time_t buffer = 3/10 * 1e9;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size()-1] + buffer;
    // bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
    //     splineR, min_time, max_time, times, Rdata, numberOfSegments);
    // bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
    //     splineT, min_time, max_time, times, Tdata, numberOfSegments);

    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR, min_time, max_time, times, Rdata, numberOfSegments, 0.1,bsplines::FittingBackend::DENSE);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT, min_time, max_time, times, Tdata, numberOfSegments, 0.1,bsplines::FittingBackend::DENSE);
    //calculate accleration and Angular Velocity
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> accs;
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> gyros;
    time_t start = times[0];
    time_t end = times[times.size()-1];
    int frequency = 100;
    time_t delta_t = 1e9 / frequency;
    time_t cur = start;
    while(cur <= end){
        auto evaluatorR = splineR.template getEvaluatorAt<2>(cur);
        auto evaluatorT = splineT.template getEvaluatorAt<2>(cur);
        TestSpline::point_t a_w = evaluatorT.evalD(2); // a_w = R_wb * a_imu + gw;
        a_w -= gw;
        TestSpline::point_t w = evaluatorR.evalAngularVelocityLocal();
        TestSplineSO3::point_t q_wb = evaluatorR.eval();
        accs.emplace_back(hamilton::quatRotate(hamilton::quatInv(q_wb), a_w));
        gyros.emplace_back(w);
        cur += delta_t;
    }

    //Save the result
    std::ofstream out;
    std::string pathfile = "IMU_Acc_Gyro_fit.txt";
    out.open(pathfile, std::ios::out);
    if(!out){
        std::cout<<"file open error!"<<std::endl;
    }
    std::cout<<"Saving results ... "<<std::endl;
    out<< std::fixed;
    out << "#" << "timestamp(ns)"<<" "<<"ax"<<" "<<"ay"<<" "<<"az"<<" "<<"wx"<<" "<<"wy"<<" "<<"wz"<<std::endl;
    cur = start;
    int index = 0;
    while(cur <= end){
        time_t t = cur;
        out << t <<" "<< accs[index][0] << " " << accs[index][1] << " " << accs[index][2] << " ";
        out << gyros[index][0] << " " <<gyros[index][1] << " " << gyros[index][2] << std::endl;
        index++;
        cur += delta_t;
    }
    out.close();
}


