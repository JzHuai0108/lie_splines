
#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <sm/eigen/NumericalDiff.hpp>

#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <vio/VimapContainer.h>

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

  // auto evaluatorR = splineR.template getEvaluatorAt<5>(measurementTime);
  // auto evaluatorT = splineT.template getEvaluatorAt<4>(measurementTime);
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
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
    //疑问：这里的data是转换成了旋转角的形式吗？因为原本的vertex也就是point_t是3*3的旋转矩阵。我怀疑是转换成了四元数的格式。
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
  // RT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);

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
                    TestSpline &splineT, spline_time_t measurementTime, Eigen::Vector3d &bias,
                    const Eigen::Vector3d &ma) {
  AccelT *AT(new AccelT(measurementTime, ma, splineR, splineT));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
  TestSpline::SegmentIterator firstRelevantControlVertexItT(
      splineT.getFirstRelevantSegmentByLast(tiT));
  tiT = splineT.getSegmentIterator(measurementTime);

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
  AT->SetNumResiduals(3);
  AT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      AT, AT->cauchyLossFunctionPtr_ ? AT->cauchyLossFunctionPtr_ : NULL, vec);

  return std::make_pair(AT, vec);
}

std::pair<GyroT *, std::vector<double *>>
addGyroMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                    spline_time_t measurementTime, Eigen::Vector3d &bias,
                    const Eigen::Vector3d &mw) {
  GyroT *GT(new GyroT(measurementTime, mw, splineR));
  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurementTime);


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
  GT->SetNumResiduals(3);
  GT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
  problem.AddResidualBlock(
      GT, GT->cauchyLossFunctionPtr_ ? GT->cauchyLossFunctionPtr_ : NULL, vec);

  return std::make_pair(GT, vec);
}

} // namespace

TEST(ReprojectionErrorTestSuite, LoadVimap) {
  std::string folder =
      "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH03";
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
    auto temp = Eigen::Quaternion<double>::UnitRandom();
    tempR.push_back(temp.coeffs());
    t.push_back(1e8 * i + 1e9);
  }
}

void loadData(std::shared_ptr<vio::VimapContainer> vmap, std::vector<time_t> &t,
    std::vector<TestSplineSO3::point_t,
              Eigen::aligned_allocator<TestSplineSO3::point_t>>
      &tempR,
  std::vector<TestSpline::point_t,
              Eigen::aligned_allocator<TestSpline::point_t>>
      &tempT) {
  std::string folder = "/media/jhuai/docker/bsplines_ws/src/aslam_splines/"
                       "bsplines_ceres/test/data/MH03";

  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;

  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    t.push_back(vmap->vertices()[i].time_ns);
  }

  std::default_random_engine generator;
  std::normal_distribution<double> rot_distribution(0, 0.017);
  std::normal_distribution<double> trans_distribution(0, 0.02);
  for (size_t i = 0; i < vmap->vertices().size(); i++) {
    double noise = rot_distribution(generator);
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
    double noise = trans_distribution(generator);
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
  double lambda = 0.01;
  time_t buffer = 3e8;
  time_t min_time = t[0] - buffer;
  time_t max_time = t[t.size() - 1] + buffer;

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, t, tempR, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, t, tempT, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
}

void  addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, TestSpline &splineT, double &sensorDelay) {
  int count = 0;
  static bsplines::RotationLocalParamization *temp =
      new bsplines::RotationLocalParamization();
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, temp);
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
  R_CB = T_CB.block(0, 0, 3, 3);
  p_CB = T_CB.block(0, 3, 3, 1);

  // intrinsics << 458.654,457.296,-0.28340811,0.07395907,0.00019359,1.76187114*1e-5,367.215,248.375;
  intrinsics << 458.654, 457.296, 0.0, 0.0, 0.0, 0.0, 367.215, 248.375;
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

//  loadData(vmap, times, tempR, tempT);
  generateData(times, tempR, tempT);
  int numberOfSegments = 100;

  TestSplineSO3 splineR;
  TestSpline splineT;
  initSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);

  ceres::Problem problem;
  double sensorDelay = 0;
  addParameterBlocks(problem, splineR, splineT, sensorDelay);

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


TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInit) {
  unsigned seed;
  seed = 47; // time(0);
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
  loadData(vmap, times, tempR, tempT);

  TestSplineSO3 splineR;
  TestSpline splineT;
  int numberOfSegments = 1500;
  initSpline(times, tempR, tempT, numberOfSegments, splineR, splineT);

  ceres::Problem problem;
  double sensorDelay = 0;
  addParameterBlocks(problem, splineR, splineT, sensorDelay);

  Eigen::Matrix<double, 3, 3> R_CB;
  Eigen::Matrix<double, 3, 1> p_CB;
  Eigen::Matrix<double, 8, 1> intrinsics;
  initCameraParams(R_CB, p_CB, intrinsics);

  std::vector<ReprojectionT *> reprojectionErrors;
  std::vector<std::vector<double *>> parameters;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < times.size(); ++i) {
    //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
    spline_time_t measurementTime = times[i];
    for (size_t j = 0; j < vmap->validKeypoints()[i].corners.size(); j++) {
      Eigen::Vector2d mz = vmap->validKeypoints()[i].corners[j];
      double noise = image_noise(generator);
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

  std::string pathfile = "vertices_after_optimiztion.txt";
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
      "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH03";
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
  int numberOfSegments = 10 * 115;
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
  //如何把读进来的四元数转换为point_t??
  // problem: 如何得到times以及numofsegments还有temp呢？？
  time_t buffer = 3 * 1 / 10 * 1e9;
  time_t min_time = times[0] - buffer;
  time_t max_time = times[times.size() - 1] + buffer;

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, times, tempR, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  // splineR.print();
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorR.eval()<<std::endl;
    std::cout<<std::endl;
  }*/
  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << std::endl;
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, times, tempT, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  /*for(size_t i=0;i<times.size();i++){
    auto evaluatorT = splineT.template getEvaluatorAt<5>(times[i]);
    std::cout<<evaluatorT.eval()<<std::endl;
    std::cout<<std::endl;
  }*/

  //  int64_t measurement_time = times[3];
  //  bsplines::EuclideanBSpline<4,3, bsplines::NsecTimePolicy>::SegmentIterator
  //  tiT = splineT.getSegmentIterator(measurement_time);
  //  bsplines::EuclideanBSpline<4,3, bsplines::NsecTimePolicy>::SegmentIterator
  //  firstRelevantControlVertexItT(splineT.getFirstRelevantSegmentByLast(tiT));
  //  tiT=splineT.getSegmentIterator(measurement_time);
  //  bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::SegmentIterator tiR =
  //  splineR.getSegmentIterator(measurement_time); bsplines::SO3BSpline<4,
  //  bsplines::NsecTimePolicy>::SegmentIterator
  //  firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
  //  tiR = splineR.getSegmentIterator(measurement_time);
  //  double **parameters = new double*[2 * 4];
  //  for(int i = 0; i < 4; i++){
  //      parameters[i] = new double[4]();
  //  }
  //  for(int i = 4; i < 2 * 4; i++){
  //      parameters[i] = new double[3]();
  //  }
  //  auto end = tiR;
  //  end++;
  //  int index = 0;
  //  std::vector<Eigen::Quaterniond> q_W;
  //  std::vector<Eigen::Vector3d> t_W;
  //  for(auto it = firstRelevantControlVertexItR; it!= end; ++it){
  //      parameters[index][0] = it->getControlVertex()[0];
  //      parameters[index][1] = it->getControlVertex()[1];
  //      parameters[index][2] = it->getControlVertex()[2];
  //      parameters[index][3] = it->getControlVertex()[3];
  //      q_W.push_back(Eigen::Quaterniond(it->getControlVertex()[3],it->getControlVertex()[0],it->getControlVertex()[1],it->getControlVertex()[2]));
  //      index++;
  //  }
  //  auto endT = tiT;
  //  endT++;
  //  for(auto it = firstRelevantControlVertexItT; it!= endT; ++it){
  //      parameters[index][0] = it->getControlVertex()[0];
  //      parameters[index][1] = it->getControlVertex()[1];
  //      parameters[index][2] = it->getControlVertex()[2];
  //      t_W.push_back(Eigen::Vector3d(it->getControlVertex()[0],it->getControlVertex()[1],it->getControlVertex()[2]));
  //      index++;
  //  }
  //  auto evaluatorR = splineR.template
  //  getEvaluatorAt<2>(measurement_time/*,parameters,firstRelevantControlVertexItR,4*/);
  //  auto evaluatorT = splineT.template
  //  getEvaluatorAt<2>(measurement_time/*,parameters+4,firstRelevantControlVertexItT,4*/);
  //  typename bsplines::SO3BSpline<4,bsplines::NsecTimePolicy>::TYPE::point_t R
  //  = evaluatorR.eval(); typename bsplines::EuclideanBSpline<4,3,
  //  bsplines::NsecTimePolicy>::TYPE::point_t T = evaluatorT.evalD(0); typename
  //  bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE::point_t
  //  a = evaluatorT.evalD(2); std::cout<<"T:"<<T<<std::endl;
  //  std::cout<<"a:"<<a<<std::endl;

  ceres::Problem problem;
  int count = 0;
  bsplines::RotationLocalParamization *temp =
      new bsplines::RotationLocalParamization();
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4, temp);
  }
  for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd();
       iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3);
  }
  // ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelay = 0;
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
        addAccelMeasurement(problem, splineR, splineT, measurementTime, *accbias, *ma);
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
        addGyroMeasurement(problem,splineR,measurementTime,*gyrobias, *mw);
  }

  optimize(problem);
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimiztion_Stereo_Intertial.txt";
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
