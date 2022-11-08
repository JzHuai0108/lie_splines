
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

  TestSplineSO3::SegmentIterator tiR =
      splineR.getSegmentIterator(measurementTime);
  TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(
      splineR.getFirstRelevantSegmentByLast(tiR));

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
}

void  addParameterBlocks(ceres::Problem &problem, TestSplineSO3 &splineR, bsplines::RotationLocalParamization *so3manifold,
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

  std::string pathfile = "vertices_after_optimization.txt";
  outcsv1.open(pathfile, std::ios::out);
  if (!outcsv1) {
    std::cout << "文件打开失败！" << std::endl;
  }
  outcsv1 << std::fixed;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
    outcsv1 << times[i] * 1e-9 << " ";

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
        uniformR.emplace_back(vmap->vertices()[i].q_WS_.coeffs());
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
    double threshold = 0.10; //acc_norm therehold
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

    bsplines::BSplineFitter<TestSplineSO3>::initSplineWithInterpolation(
        splineR, knotGeneratorR, times, tempR);
    bsplines::BSplineFitter<TestSpline>::initSplineWithInterpolation(
        splineT, knotGeneratorT, times, tempT);
    std::cout<<"Nonuniform spline initializition done!"<<std::endl;
    ceres::Problem problem;
    int count = 0;
    bsplines::RotationLocalParamization *so3manifold =
        new bsplines::RotationLocalParamization();
    for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd();
         iter++, count++) {
      problem.AddParameterBlock(iter->getControlVertex().data(), 4, so3manifold);
    }

    std::vector<ReprojectionT *> reprojectionErrors;
    std::vector<std::vector<double*>> parameters;

    std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;
    R_CB.setIdentity();
    p_CB.setZero();
   
    for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间  
      spline_time_t measurementTime = times[i];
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
            addReprojectionFactor(problem, splineR, splineT, sensorDelay,
                                  *VectorX, intrinsics, R_CB, p_CB, measurementTime,
                                  mz);

        reprojectionErrors.push_back(res.first);
        parameters.emplace_back(res.second);
      }
    }
    std::cout << "Optimizing the problem...\n";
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
      outcsv1 << times[i] * 1e-9 << " ";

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

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInitAndNonUniformSpline) {
  std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo";
  nonuniformVisualOptimization(folder, 5);
  nonuniformVisualOptimization(folder, 10);
  nonuniformVisualOptimization(folder, 20);
}

TEST(ReprojectionErrorTestSuite, OptimizeWithORBSLAMInit) {
  std::string folder = "src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo";
  uniformVisualOptimization(folder, 5);
  uniformVisualOptimization(folder, 10);
  uniformVisualOptimization(folder, 20);
  uniformVisualOptimization(folder, 40);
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
      "src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo_inertial";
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
  time_t buffer = 3 * 1e9 / 10;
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
  std::string folder =
      "src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo_inertial";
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
  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      uniformSplineR, min_time, max_time, times, uniformR, 1150, lambda,
      bsplines::FittingBackend::DENSE);
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      uniformSplineT, min_time, max_time, times, uniformT, 1150, lambda,
      bsplines::FittingBackend::DENSE);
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
      while(imu_t[imu_index] < start) imu_index++;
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



  bsplines::BSplineFitter<TestSplineSO3>::initSpline(
      splineR, knotGeneratorR, times, tempR, lambda,
      bsplines::FittingBackend::DENSE);

  std::cout << std::endl;
  std::cout << std::endl;
  std::cout << std::endl;
  bsplines::BSplineFitter<TestSpline>::initSpline(
      splineT, knotGeneratorT, times, tempT, lambda,
      bsplines::FittingBackend::DENSE);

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
    std::string folder = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH05/Stereo";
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
        uniformR.emplace_back(vmap->vertices()[i].q_WS_.coeffs());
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
    std::string datapath = "/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/traj_1004_GT.txt";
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
        Rdata.emplace_back(tempR);
        Tdata.emplace_back(tempT);
    }
    std::cout<<"data load done!"<<std::endl;

    //Eigen::Vector4d dR = hamilton::qplus(hamilton::quatInv(Rdata[0]),Rdata[1]);
    //dR.normalize();
    //Eigen::Vector3d omega = hamilton::quat2AxisAngle(dR) * 24;
    //std::cout << "omega:" << omega.transpose() << std::endl;

    int KnotFrequency = 10;
    int numberOfSegments = int((times[times.size()-1]-times[0])* KnotFrequency  * 1e-9);
    time_t buffer = 3/10 * 1e9;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size()-1] + buffer;
    //bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        //splineR, min_time, max_time, times, Rdata, numberOfSegments);
    //bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        //splineT, min_time, max_time, times, Tdata, numberOfSegments);
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR, min_time, max_time, times, Rdata, numberOfSegments,0.1,bsplines::FittingBackend::DENSE);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT, min_time, max_time, times, Tdata, numberOfSegments,0.1,bsplines::FittingBackend::DENSE);
    //calculate accleration and Angular Velocity
    std::vector<Eigen::Vector3d> accs;
    std::vector<Eigen::Vector3d> gyros;
    for(int i = 0; i < times.size(); i++){
        time_t time = times[i];
        auto evaluatorR = splineR.template getEvaluatorAt<2>(time);
        auto evaluatorT = splineT.template getEvaluatorAt<2>(time);
        TestSpline::point_t a_w = evaluatorT.evalD(2);
        a_w[2] -= 9.80;
        TestSpline::point_t w = evaluatorR.evalAngularVelocityLocal();
        accs.emplace_back(a_w);
        gyros.emplace_back(w);
    }

    //Save the result
    std::ofstream out;
    std::string pathfile = "IMU_Acc_Gyro.txt";
    out.open(pathfile, std::ios::out);
    if(!out){
        std::cout<<"file open error!"<<std::endl;
    }
    std::cout<<"Saving results ... "<<std::endl;
    out<< std::fixed;
    out << "#" << "timestamp(ns)"<<" "<<"ax"<<" "<<"ay"<<" "<<"az"<<" "<<"wx"<<" "<<"wy"<<" "<<"wz"<<std::endl;
    for(int i = 0; i < times.size(); i++){
        out << times[i] <<" "<< accs[i][0] << " " << accs[i][1] << " " << accs[i][2] << " ";
        out << gyros[i][0] << " " <<gyros[i][1] << " " << gyros[i][2] << std::endl;
    }
    out.close();
}

TEST(SplineTest,OutDensePoses){
    //read timestamps, R,T,bg,ba from pos_log.txt; read imu_data from imu.txt
    typedef bsplines::EuclideanBSpline<4,3,bsplines::NsecTimePolicy>::TYPE
            TestSpline;
    typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
    TestSpline splineT;
    TestSplineSO3 splineR;
    std::vector<spline_time_t> times;
    std::vector<spline_time_t> keytimes;
    std::vector<spline_time_t> imu_t;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>> Rdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>> Tdata;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>> keyRdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>> keyTdata;
    std::vector<std::shared_ptr<Eigen::Vector3d>> acc_bias;
    std::vector<std::shared_ptr<Eigen::Vector3d>> gyro_bias;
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
        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        Eigen::Vector3d jump;
        std::shared_ptr<Eigen::Vector3d> gyro_bia(new Eigen::Vector3d());
        std::shared_ptr<Eigen::Vector3d> acc_bia(new Eigen::Vector3d());
        double tempt;
        ss >> tempt >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        ss >> jump[0] >> jump[1] >> jump[2] >> (*gyro_bia)[0] >> (*gyro_bia)[1] >> (*gyro_bia)[2] >> (*acc_bia)[0] >> (*acc_bia)[1] >> (*acc_bia)[2];
        spline_time_t t = tempt * 1e9;
        times.emplace_back(t);
        Rdata.emplace_back(tempR);
        Tdata.emplace_back(tempT);
        acc_bias.emplace_back(acc_bia);
        gyro_bias.emplace_back(gyro_bia);
    }
    infile.close();
    std::ifstream inkey(key_pose_path);
    if(!inkey){
        std::cout<<"There is not a key pose file!"<<std::endl;
    }
    std::string keyline;
    while(std::getline(inkey,keyline)){
        std::stringstream ss(keyline);
        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        double tempt;
        ss >> tempt >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        spline_time_t t = tempt * 1e9;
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
        std::shared_ptr<Eigen::Vector3d> gyro_data(new Eigen::Vector3d());
        std::shared_ptr<Eigen::Vector3d> acc_data(new Eigen::Vector3d());
        double tempt;
        ss >> tempt >> (*gyro_data)[0] >> (*gyro_data)[1] >> (*gyro_data)[2] >> (*acc_data)[0] >> (*acc_data)[1] >> (*acc_data)[2];
        spline_time_t t = tempt * 1e9;
        imu_t.emplace_back(t);
        acc_datas.emplace_back(acc_data);
        gyro_datas.emplace_back(gyro_data);
    }
    int cur = 0;
    for(int i = 0; i < keytimes.size(); i++){
        while(times[cur] < keytimes[i])cur++;
        Rdata[cur] = keyRdata[i];
        Tdata[cur] = keyTdata[i];
    }
    //initialize 50hz uniform bsplines R,T using pos_log data
    int frequency = 50;
    time_t buffer = 3 * 1e9 / frequency;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size()-1] + buffer;
    int numOfSegments = long(times[times.size()-1] - times[0]) * frequency * 1e-9;
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
        splineR, min_time, max_time, times, Rdata, numOfSegments);
    bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
        splineT, min_time, max_time, times, Tdata, numOfSegments);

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
    //optimize accelfactor, Gyrofactor
    std::vector<std::shared_ptr<Eigen::Vector3d>> accbiasArray;
    std::vector<std::shared_ptr<Eigen::Vector3d>> gyrobiasArray;
    // Add imu random walk noise parameters
    std::default_random_engine generator;
    std::normal_distribution<double> standard_gauss(0, 1);
    int current_pose = 0;
    Eigen::Vector3d lastbias = (*acc_bias[current_pose]);
    for (size_t i = 0; i < acc_datas.size(); i++) {
      spline_time_t measurementTime = imu_t[i];
      if (measurementTime < times[0] || measurementTime > times[times.size()-1]) {
        continue;
      }
      std::shared_ptr<Eigen::Vector3d> accbias(new Eigen::Vector3d());
      if (measurementTime >  times[current_pose] && measurementTime < times[current_pose + 1]){
          double noise = standard_gauss(generator);
          double sigma_ba = 0.1;
          double delta_t = (imu_t[i] - imu_t[i-1])*1e-9;
          (*accbias)[0] = lastbias[0] + sigma_ba * sqrt(delta_t) * noise;
          (*accbias)[1] = lastbias[1] + sigma_ba * sqrt(delta_t) * noise;
          (*accbias)[2] = lastbias[2] + sigma_ba * sqrt(delta_t) * noise;
          lastbias = (*accbias);
      }
      else if(current_pose < acc_bias.size() - 1){
          current_pose++;
          (*accbias)[0] = (*acc_bias[current_pose])[0];
          (*accbias)[1] = (*acc_bias[current_pose])[1];
          (*accbias)[2] = (*acc_bias[current_pose])[2];
          lastbias = (*acc_bias[current_pose]);
      }
      else{
          (*accbias)[0] = 0;
          (*accbias)[1] = 0;
          (*accbias)[2] = 0;
      }
      accbiasArray.emplace_back(accbias);
      std::shared_ptr<Eigen::Vector3d> ma(new Eigen::Vector3d());
      (*ma)[0] = (*acc_datas[i])[0];
      (*ma)[1] = (*acc_datas[i])[1];
      (*ma)[2] = (*acc_datas[i])[2];

      std::pair<AccelT *, std::vector<double *>> res =
          addAccelMeasurement(problem, splineR, splineT, measurementTime, *accbias, *ma);
    }
    current_pose = 0;
    lastbias = (*gyro_bias[current_pose]);
    for (size_t i = 0; i < gyro_datas.size(); i++) {
      spline_time_t measurementTime = imu_t[i];
      if (measurementTime < times[0] || measurementTime > times[times.size()-1]) {
        continue;
      }
      std::shared_ptr<Eigen::Vector3d> gyrobias(new Eigen::Vector3d());
      if (measurementTime >  times[current_pose] && measurementTime < times[current_pose + 1]){
          double noise = standard_gauss(generator);
          double sigma_bg = 0.03;
          double delta_t = (imu_t[i] - imu_t[i-1])*1e-9;
          (*gyrobias)[0] = lastbias[0] + sigma_bg * sqrt(delta_t) * noise;
          (*gyrobias)[1] = lastbias[1] + sigma_bg * sqrt(delta_t) * noise;
          (*gyrobias)[2] = lastbias[2] + sigma_bg * sqrt(delta_t) * noise;
          lastbias = (*gyrobias);
      }
      else if(current_pose < gyro_bias.size() - 1){
          current_pose++;
          (*gyrobias)[0] = (*gyro_bias[current_pose])[0];
          (*gyrobias)[1] = (*gyro_bias[current_pose])[1];
          (*gyrobias)[2] = (*gyro_bias[current_pose])[2];
          lastbias = (*gyro_bias[current_pose]);
      }
      else{
          (*gyrobias)[0] = 0;
          (*gyrobias)[1] = 0;
          (*gyrobias)[2] = 0;
      }
      gyrobiasArray.emplace_back(gyrobias);
      std::shared_ptr<Eigen::Vector3d> mw(new Eigen::Vector3d());
      (*mw)[0] = (*gyro_datas[i])[0];
      (*mw)[1] = (*gyro_datas[i])[1];
      (*mw)[2] = (*gyro_datas[i])[2];
      std::pair<GyroT *, std::vector<double *>> res_gyro =
          addGyroMeasurement(problem,splineR,measurementTime,*gyrobias, *mw);
    }
    optimize(problem);
    //saving the results

    std::ofstream out;

    std::string pathfile = "dense_poses_400hz.txt";
    out.open(pathfile, std::ios::out);
    if (!out) {
      std::cout << "文件打开失败！" << std::endl;
    }
    out << std::fixed;
    time_t start = times[0];
    time_t end = times[times.size()-1];
    time_t current = start;
    while(current <= end){
        auto evaluatorR = splineR.template getEvaluatorAt<2>(current);
        auto evaluatorT = splineT.template getEvaluatorAt<2>(current);
        TestSplineSO3::point_t R = evaluatorR.eval();
        TestSpline::point_t t = evaluatorT.eval();
        out << current <<" ";
        out << t[0] << " " << t[1] << " " << t[2] << " " << R[0] << " " << R[1] << " " << R[2] << " "
                       << R[2] << " " << R[3];
        out << std::endl;
        current += 1e9/400;
    }
    out.close();
}

