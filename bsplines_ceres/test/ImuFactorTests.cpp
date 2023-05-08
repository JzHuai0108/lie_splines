#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <gtest/gtest.h>
#include <sm/eigen/NumericalDiff.hpp>
#include <sm/eigen/gtest.hpp>

/*TEST(ImuFactorTestSuite, AccelFactorEvaluate) {
  // create an random Euclidean B spline, search for "getEvaluatorAt)" and refer
  // to the implementation.
  constexpr int N = 4;
  constexpr int DIM = 3;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
  using AccelFactor =
      bsplines::Accelfactor<TestSplineSO3::SplineOrder,
                            TestSplineSO3::TimePolicy, TestSplineSO3::scalar_t>;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy> splineT;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> splineR;
  bsplines::EuclideanBSpline<N, DIM*2, bsplines::NsecTimePolicy> splineB;
  splineT.initRandomSpline(minTime, maxTime, validSegments, false, false);
  splineR.initRandomSpline(minTime, maxTime, validSegments, false, false);

  // choose some control points e.g., from index 8 to 12
  // copy out these control points as parameters
  double **parameters = new double *[2 * N + 1];
  for (int i = 0; i < N; i++) {
    parameters[i] = new double[N]();
  }
  for (int i = N; i < 2 * N; i++) {
    parameters[i] = new double[DIM]();
  }
  parameters[2*N] = new double[DIM]();
  //parameters[2*N + 1] = new double[1]();
  int64_t measurement_time = minTime + 8 * interval;
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy>::SegmentIterator
      tiT = splineT.getSegmentIterator(measurement_time);
  bsplines::EuclideanBSpline<N, DIM, bsplines::NsecTimePolicy>::SegmentIterator
      firstRelevantControlVertexItT(splineT.getFirstRelevantSegmentByLast(tiT));
  tiT = splineT.getSegmentIterator(measurement_time);
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::SegmentIterator tiR =
      splineR.getSegmentIterator(measurement_time);
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::SegmentIterator
      firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurement_time);
  auto end = tiR;
  end++;
  int index = 0;
  std::vector<Eigen::Quaterniond, Eigen::aligned_allocator<Eigen::Quaterniond>> q_W;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> t_W;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    parameters[index][0] = it->getControlVertex()[0];
    parameters[index][1] = it->getControlVertex()[1];
    parameters[index][2] = it->getControlVertex()[2];
    parameters[index][3] = it->getControlVertex()[3];
    q_W.push_back(Eigen::Quaterniond(
        it->getControlVertex()[3], it->getControlVertex()[0],
        it->getControlVertex()[1], it->getControlVertex()[2]));
    index++;
  }
  auto endT = tiT;
  endT++;
  for (auto it = firstRelevantControlVertexItT; it != endT; ++it) {
    parameters[index][0] = it->getControlVertex()[0];
    parameters[index][1] = it->getControlVertex()[1];
    parameters[index][2] = it->getControlVertex()[2];
    t_W.push_back(Eigen::Vector3d(it->getControlVertex()[0],
                                  it->getControlVertex()[1],
                                  it->getControlVertex()[2]));
    index++;
  }

  // create an accelFactor
  auto evaluatorR = splineR.template getEvaluatorAt<2>(
      measurement_time, parameters, firstRelevantControlVertexItR, 4);
  auto evaluatorT = splineT.template getEvaluatorAt<2>(
      measurement_time, parameters + 4, firstRelevantControlVertexItT, 4);
  typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::TYPE::point_t R =
      evaluatorR.eval();
  typename bsplines::EuclideanBSpline<
      N, DIM, bsplines::NsecTimePolicy>::TYPE::point_t a = evaluatorT.evalD(2);
  Eigen::Matrix<double, 3, 1> a_wb(a[0], a[1], a[2]);
  Eigen::Map<Eigen::Quaternion<double>> q(R.data());
  Eigen::Matrix3d R_WB = q.toRotationMatrix();
  constexpr double G_constant = 9.80665;
  Eigen::Matrix<double, 3, 1> g(0, 0, -G_constant);

  std::default_random_engine generator;
  std::normal_distribution<double> distribution(0, 0.003);
  double noise = distribution(generator);
  Eigen::Matrix<double, 3, 1> ma = R_WB.transpose() * (a_wb + g);
  ma[0] += noise;
  ma[1] += noise;
  ma[2] += noise;
  // Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb + g);
  // Eigen::Vector3d ma = Eigen::Vector3d::Random();
  AccelFactor *AF(new AccelFactor(measurement_time, ma, splineR, splineT,splineB));
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR1;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR2;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR3;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR4;

  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JT1;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JT2;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JT3;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JT4;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JB;
  //Eigen::Matrix<double, 3, 1> JTi;
  double *jacobians[] = {JR1.data(), JR2.data(), JR3.data(), JR4.data(),
                         JT1.data(), JT2.data(), JT3.data(), JT4.data(),JB.data()};
  Eigen::Vector3d residuals;
  std::vector<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>, Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>> estJR(4);
  std::vector<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>, Eigen::aligned_allocator<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>> estJT(4);
  // evaluate value and analytic Jacobian using these parameters
  AF->setControlVertexRange(firstRelevantControlVertexItR,
                            firstRelevantControlVertexItT);
  AF->Evaluate(parameters, residuals.data(), jacobians);
  // compute numerical Jacobian with evaluate(), refer to
  // "TEST(RelMotionTestSuite, SO3Evaluate)"
  for (int i = 0; i < 4; i++) {
    for (int c = 0; c < 3; ++c) {
      double h = 1e-6;
      Eigen::Vector3d d = Eigen::Vector3d::Zero();
      d[c] = h;
      Eigen::Quaterniond original = q_W[i];
      q_W[i] = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) *
                                  q_W[i]);
      parameters[i][0] = q_W[i].x();
      parameters[i][1] = q_W[i].y();
      parameters[i][2] = q_W[i].z();
      parameters[i][3] = q_W[i].w();

      Eigen::Vector3d residualsplus;
      AF->Evaluate(parameters, residualsplus.data(), nullptr);
      q_W[i] = original;
      parameters[i][0] = q_W[i].x();
      parameters[i][1] = q_W[i].y();
      parameters[i][2] = q_W[i].z();
      parameters[i][3] = q_W[i].w();
      estJR[i].col(c) = (residualsplus - residuals) / h;
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int c = 0; c < 3; ++c) {
      double h = 1e-6;
      Eigen::Vector3d d = Eigen::Vector3d::Zero();
      d[c] = h;
      Eigen::Vector3d original = t_W[i];
      t_W[i] += d;
      parameters[i + 4][0] = t_W[i][0];
      parameters[i + 4][1] = t_W[i][1];
      parameters[i + 4][2] = t_W[i][2];
      Eigen::Vector3d residualsplus;
      AF->Evaluate(parameters, residualsplus.data(), nullptr);
      t_W[i] = original;
      parameters[i + 4][0] = t_W[i][0];
      parameters[i + 4][1] = t_W[i][1];
      parameters[i + 4][2] = t_W[i][2];
      estJT[i].col(c) = (residualsplus - residuals) / h;
    }
  }

  // check that the analytic Jacobian is the same as numerical Jacobian.
  sm::eigen::assertNear(JR1, estJR[0], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 1's first argument disagree.");
  sm::eigen::assertNear(JR2, estJR[1], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 2's first argument disagree.");
  sm::eigen::assertNear(JR3, estJR[2], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 3's first argument disagree.");
  sm::eigen::assertNear(JR4, estJR[3], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 4's first argument disagree.");
  sm::eigen::assertNear(JT1, estJT[0], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor T node 0's first argument disagree.");
  sm::eigen::assertNear(JT2, estJT[1], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor T node 1's first argument disagree.");
  sm::eigen::assertNear(JT3, estJT[2], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor T node 2's first argument disagree.");
  sm::eigen::assertNear(JT4, estJT[3], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor T node 3's first argument disagree.");
  for (int i = 0; i < 2 * N + 1; i++) {
    delete[] parameters[i];
  }
  delete[] parameters;
  delete AF;
}
TEST(ImuFactorTestSuite, GyroFactorEvaluate) {
  // create an random Euclidean B spline, search for "getEvaluatorAt)" and refer
  // to the implementation.
  constexpr int N = 4;
  constexpr int DIM = 3;
  int64_t interval(2e9);
  int64_t minTime = 100 * 1e9;
  int validSegments = 3 * N - N + 1;
  int64_t maxTime = minTime + validSegments * interval;
  typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
  using GyroFactor =
      bsplines::Gyrofactor<TestSplineSO3::SplineOrder,
                            TestSplineSO3::TimePolicy, TestSplineSO3::scalar_t>;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> splineR;
  splineR.initRandomSpline(minTime, maxTime, validSegments, false, false);

  // choose some control points e.g., from index 8 to 12
  // copy out these control points as parameters
  double **parameters = new double *[N + 1];
  for (int i = 0; i < N; i++) {
    parameters[i] = new double[N]();
  }
  parameters[N] = new double[N]();
  //parameters[N + 1] = new double[1]();
  int64_t measurement_time = minTime + 8 * interval;
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::SegmentIterator tiR =
      splineR.getSegmentIterator(measurement_time);
  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::SegmentIterator
      firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
  tiR = splineR.getSegmentIterator(measurement_time);
  auto end = tiR;
  end++;
  int index = 0;
  std::vector<Eigen::Quaterniond, Eigen::aligned_allocator<Eigen::Quaterniond>> q_W;
  for (auto it = firstRelevantControlVertexItR; it != end; ++it) {
    parameters[index][0] = it->getControlVertex()[0];
    parameters[index][1] = it->getControlVertex()[1];
    parameters[index][2] = it->getControlVertex()[2];
    parameters[index][3] = it->getControlVertex()[3];
    q_W.push_back(Eigen::Quaterniond(
        it->getControlVertex()[3], it->getControlVertex()[0],
        it->getControlVertex()[1], it->getControlVertex()[2]));
    index++;
  }

  // create an GyroFactor
  auto evaluatorR = splineR.template getEvaluatorAt<2>(
      measurement_time, parameters, firstRelevantControlVertexItR, 4);
  typename bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>::TYPE::point_t R =
      evaluatorR.eval();
  Eigen::Matrix<double,3,1> w_world = evaluatorR.evalAngularVelocityLocal();

  std::default_random_engine generator;
  std::normal_distribution<double> distribution(0, 0.003);
  double noise = distribution(generator);
  Eigen::Map<Eigen::Quaternion<double>> q(R.data());
  Eigen::Matrix3d R_WB = q.toRotationMatrix();
  Eigen::Matrix<double, 3, 1> mw = R_WB.transpose() * w_world;
  mw[0] += noise;
  mw[1] += noise;
  mw[2] += noise;
  // Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb + g);
  // Eigen::Vector3d ma = Eigen::Vector3d::Random();
  GyroFactor *GF(new GyroFactor(measurement_time, mw, splineR,splineB));
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR1;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR2;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR3;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JR4;
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> JB;
  //Eigen::Matrix<double, 3, 1> JTi;


  double *jacobians[] = {JR1.data(), JR2.data(), JR3.data(), JR4.data(),JB.data()};
  Eigen::Vector3d residuals;
  std::vector<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>, Eigen::aligned_allocator<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>> estJR(4);
  Eigen::Matrix<double,3,4,Eigen::RowMajor> estJB;
  // evaluate value and analytic Jacobian using these parameters
  GF->setControlVertexRange(firstRelevantControlVertexItR);
  GF->Evaluate(parameters, residuals.data(), jacobians);
  // compute numerical Jacobian with evaluate(), refer to
  // "TEST(RelMotionTestSuite, SO3Evaluate)"
  for (int i = 0; i < 4; i++) {
    for (int c = 0; c < 3; ++c) {
      double h = 1e-6;
      Eigen::Vector3d d = Eigen::Vector3d::Zero();
      d[c] = h;
      Eigen::Quaterniond original = q_W[i];
      q_W[i] = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) *
                                  q_W[i]);
      parameters[i][0] = q_W[i].x();
      parameters[i][1] = q_W[i].y();
      parameters[i][2] = q_W[i].z();
      parameters[i][3] = q_W[i].w();

      Eigen::Vector3d residualsplus;
      GF->Evaluate(parameters, residualsplus.data(), nullptr);
      q_W[i] = original;
      parameters[i][0] = q_W[i].x();
      parameters[i][1] = q_W[i].y();
      parameters[i][2] = q_W[i].z();
      parameters[i][3] = q_W[i].w();
      estJR[i].col(c) = (residualsplus - residuals) / h;
    }
  }


  // check that the analytic Jacobian is the same as numerical Jacobian.
  sm::eigen::assertNear(JR1, estJR[0], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 1's first argument disagree.");
  sm::eigen::assertNear(JR2, estJR[1], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 2's first argument disagree.");
  sm::eigen::assertNear(JR3, estJR[2], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 3's first argument disagree.");
  sm::eigen::assertNear(JR4, estJR[3], 1e-5, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 Accel "
                        "factor R node 4's first argument disagree.");

  for (int i = 0; i < N + 1; i++) {
    delete[] parameters[i];
  }
  delete[] parameters;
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
}*/
