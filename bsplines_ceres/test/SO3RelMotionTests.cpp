
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines/BSplineFitter.hpp>
#include <sm/eigen/NumericalDiff.hpp>
#include <sm/eigen/gtest.hpp>
#include <vio/VimapContainer.h>
#include <gtest/gtest.h>
#include <bsplines_ceres/SO3RelMotion.hpp>
#include <cstdlib>
#include <fstream>


double uniform_rand(double lowerBndr, double upperBndr)
{
  return lowerBndr + ((double) std::rand() / (RAND_MAX + 1.0)) * (upperBndr - lowerBndr);
}
double gauss_rand(double mean, double sigma)
{
  double x, y, r2;
  do {
    x = -1.0 + 2.0 * uniform_rand(0.0, 1.0);
    y = -1.0 + 2.0 * uniform_rand(0.0, 1.0);
    r2 = x * x + y * y;
  } while (r2 > 1.0 || r2 == 0.0);
  return mean + sigma * y * std::sqrt(-2.0 * log(r2) / r2);
}


TEST(RelMotionTestSuite, SO3Evaluate) {
  Eigen::Quaterniond q_WA = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_WB = Eigen::Quaterniond::UnitRandom();
  Eigen::Quaterniond q_AB_meas = Eigen::Quaterniond::UnitRandom();
  bsplines::SO3RelMotion relMotion(q_AB_meas);

  double const *const parameters[] = {q_WA.coeffs().data(), q_WB.coeffs().data()};
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> JA, JB;
  double *jacobians[] = {JA.data(), JB.data()};
  Eigen::Vector3d residuals;
  relMotion.Evaluate(parameters, residuals.data(), jacobians);

  Eigen::Matrix<double, 3, 4> estJA;
  estJA.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WA;
    q_WA = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WA);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WA = original;
    estJA.col(c) = (residualsplus - residuals) / h;
  }

  Eigen::Matrix<double, 3, 4> estJB;
  estJB.col(3).setZero(); 
  for (int c = 0; c < 3; ++c) {
    double h = 1e-6;
    Eigen::Vector3d d = Eigen::Vector3d::Zero();
    d[c] = h;
    Eigen::Quaterniond original = q_WB;
    q_WB = Eigen::Quaterniond(Eigen::AngleAxisd(d.norm(), d.normalized()) * q_WB);
    Eigen::Vector3d residualsplus;
    relMotion.Evaluate(parameters, residualsplus.data(), nullptr);
    q_WB = original;
    estJB.col(c) = (residualsplus - residuals) / h;
  }

  sm::eigen::assertNear(JA, estJA, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's first argument disagree.");
  sm::eigen::assertNear(JB, estJB, 1e-6, SM_SOURCE_FILE_POS,
                        "numeric Jacobian and analytic Jacobian for SO3 rel motion's second argument disagree.");
}

namespace {
typedef bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE TestSpline;
typedef bsplines::SO3BSpline<4,bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;
typedef TestSpline::TimePolicy::duration_t spline_duration_t;
using PositionPriorT = bsplines::PositionPrior<TestSpline::SplineOrder, TestSpline::TimePolicy, TestSpline::scalar_t>;
using ReprojectionT = bsplines::Reprojectionfactor<TestSplineSO3::SplineOrder,TestSplineSO3::TimePolicy,TestSplineSO3::scalar_t>;
using AccelT = bsplines::Accelfactor<TestSplineSO3::SplineOrder,TestSplineSO3::TimePolicy,TestSplineSO3::scalar_t>;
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
std::pair<ReprojectionT *,std::vector<double *>> addPositionMeasurementSO3(ceres::Problem &problem,TestSplineSO3 &splineR,
                                                                           TestSpline &splineT,
                                                                           double &sensorDelay,
                                                                           Eigen::Vector3d &vectorX,
                                                                           Eigen::Matrix<double,8,1> distortion,
                                                                           Eigen::Matrix<double,3,3> RBC,
                                                                           Eigen::Matrix<double,3,1> TBC,
                                                                          spline_time_t measurementTime, const Eigen::Vector2d &mz){
    ReprojectionT *RT(new ReprojectionT(measurementTime,mz,distortion,RBC,TBC,splineR,splineT));
    //find the necessary vertices
    //spline_duration_t buffer(0);
    //spline_duration_t delay(sensorDelay);
    //spline_time_t beginTimeR = splineR.clampTime(measurementTime + delay - buffer);
    //spline_time_t endTimeR = splineR.clampTime(measurementTime + delay + buffer);
    //spline_time_t beginTimeT = splineR.clampTime(measurementTime + delay - buffer);
    //spline_time_t endTimeT = splineR.clampTime(measurementTime + delay + buffer);

    //auto evaluatorR = splineR.template getEvaluatorAt<5>(measurementTime);
    //auto evaluatorT = splineT.template getEvaluatorAt<4>(measurementTime);
    TestSplineSO3::SegmentIterator tiR=splineR.getSegmentIterator(measurementTime);
    TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
    tiR=splineR.getSegmentIterator(measurementTime);
    TestSpline::SegmentIterator tiT=splineT.getSegmentIterator(measurementTime);
    TestSpline::SegmentIterator firstRelevantControlVertexItT(splineT.getFirstRelevantSegmentByLast(tiT));
    tiT=splineT.getSegmentIterator(measurementTime);
    //spline2条，一条表示R，一条表示T。
    RT->setControlVertexRange(firstRelevantControlVertexItR,firstRelevantControlVertexItT);

    std::vector<double*> vec;
    //首先处理RSpline
    auto end = tiR;
    ++end;
    int addedBlockR = 0;
    int totalvertices=0;
    for (auto it = firstRelevantControlVertexItR; it != end;  ++it) {
        //疑问：这里的data是转换成了旋转角的形式吗？因为原本的vertex也就是point_t是3*3的旋转矩阵。我怀疑是转换成了四元数的格式。
      vec.emplace_back(it->getControlVertex().data());
      RT->AddParameterBlock(4);
      ++addedBlockR;
      totalvertices++;
    }
    if (addedBlockR != 4) {
        std::cout << "unequal order blocks R!\n";
    }
    //然后处理Tspline
    auto endT = tiT;
    endT++;
    int addedBlockT = 0;
    for(auto it=firstRelevantControlVertexItT; it !=endT; ++it){
        vec.emplace_back(it->getControlVertex().data());
        RT->AddParameterBlock(3);
        addedBlockT++;
        totalvertices++;
    }
    if(addedBlockT != 4)std::cout<<"unequal order blocks T!"<<std::endl;
    vec.emplace_back(&sensorDelay);
    RT->AddParameterBlock(1);
    //然后插入X
    /*double* temp=new double[3];
    temp[0]=vectorX[0];
    temp[1]=vectorX[1];
    temp[2]=vectorX[2];*/
    std::cout<<"vectorX:"<<vectorX[0]<<" "<<vectorX[1]<<" "<<vectorX[2]<<std::endl;
    vec.emplace_back(vectorX.data());
    RT->AddParameterBlock(3);

    RT->SetNumResiduals(2);
    //RT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);

    problem.AddResidualBlock(RT, NULL,/*RT->cauchyLossFunctionPtr_ ? RT->cauchyLossFunctionPtr_ : NULL,*/ vec);
    problem.SetParameterBlockConstant(&sensorDelay);
    problem.SetParameterBlockConstant(vectorX.data());

    {
      Eigen::VectorXd residual;
      Eigen::VectorXd residualNumeric;
      residual.setZero(2);
      residualNumeric.setZero(2);

      std::vector<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
                  Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>> jacsR(4);
      std::vector<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
                  Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>> jacsT(4);
      double **jacPointers = new double*[totalvertices];
      for (int i = 0; i < 4; ++i) {
        jacPointers[i] = jacsR[i].data();
      }
      for (int i = 4; i < 8; ++i) {
        jacPointers[i] = jacsT[i-4].data();
      }
      std::vector<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>,
                  Eigen::aligned_allocator<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>> jacsNumericR(4);
      std::vector<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>,
                  Eigen::aligned_allocator<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>> jacsNumericT(4);
      double **jacPointersNumeric = new double*[totalvertices];
      for (int i = 0; i < 4; ++i){
          jacPointersNumeric[i] = jacsNumericR[i].data();
      }
      for (int i = 4; i < 8; ++i){
          jacPointersNumeric[i] = jacsNumericT[i-4].data();
      }

      RT->Evaluate(&vec[0], residual.data(), jacPointers);
      RT->EvaluateNumericJacobian(&vec[0], residualNumeric.data() , jacPointersNumeric);

      for(int i = 0; i < 4 ; i++){
          //std::cout<<"jacobians[i]:   "<<std::endl;
          std::cout<<"jacobians"<<i<<":"<<std::endl;
          for(size_t j=0; j < 4 ; j++){
              std::cout<<jacPointers[i][j]<<"  ";
          }
          std::cout<<std::endl;
          for(size_t j=4; j < 8; j++){
              std::cout<<jacPointers[i][j]<<"  ";
          }
          std::cout<<std::endl;
          std::cout<<"jacobiansNumeric"<<i<<":"<<std::endl;
          for(size_t j=0; j < 4 ; j++){
              std::cout<<jacPointersNumeric[i][j]<<"  ";
          }
          std::cout<<std::endl;
          for(size_t j=4; j < 8 ; j++){
              std::cout<<jacPointersNumeric[i][j]<<"  ";
          }
          std::cout<<std::endl;
      }
      for(int i = 4; i < 8 ; i++){
          //std::cout<<"jacobians[i]:   "<<std::endl;
          std::cout<<"jacobians"<<i<<":"<<std::endl;
          for(size_t j=0; j < 3 ; j++){
              std::cout<<jacPointers[i][j]<<"  ";
          }
          std::cout<<std::endl;
          for(size_t j=3; j < 6; j++){
              std::cout<<jacPointers[i][j]<<"  ";
          }
          std::cout<<std::endl;
          std::cout<<"jacobiansNumeric"<<i<<":"<<std::endl;
          for(size_t j=0; j < 3 ; j++){
              std::cout<<jacPointersNumeric[i][j]<<"  ";
          }
          std::cout<<std::endl;
          for(size_t j=3; j < 6 ; j++){
              std::cout<<jacPointersNumeric[i][j]<<"  ";
          }
          std::cout<<std::endl;
      }

      delete []jacPointers;
      delete []jacPointersNumeric;
    }


    return std::make_pair(RT, vec);
}
std::pair<PositionPriorT *, std::vector<double *>> addPositionMeasurement(ceres::Problem &problem, TestSpline &spline, double &sensorDelay,
                            spline_time_t measurementTime, const Eigen::Vector3d &pW) {
  PositionPriorT *pp(new PositionPriorT(measurementTime, pW, spline));
  // find the necessary vertices
  spline_duration_t buffer(0.5e9);
  spline_duration_t delay(sensorDelay);
  spline_time_t beginTime = spline.clampTime(measurementTime + delay - buffer);
  spline_time_t endTime = spline.clampTime(measurementTime + delay + buffer);

  TestSpline::SegmentIterator ti = spline.getSegmentIterator(beginTime);
  TestSpline::SegmentIterator firstRelevantControlVertexIt(spline.getFirstRelevantSegmentByLast(ti));
  ti = spline.getSegmentIterator(endTime);
  pp->setControlVertexRange(firstRelevantControlVertexIt, ti);

  std::vector<double*> vec;
  auto end = ti;
  ++end;
  int totalVertices = 0;
  for (auto it = firstRelevantControlVertexIt; it != end;  ++it, ++totalVertices) {
    vec.emplace_back(it->getControlVertex().data());
    pp->AddParameterBlock(3);
  }
  vec.emplace_back(&sensorDelay);
  pp->AddParameterBlock(1);
  pp->SetNumResiduals(3);

  problem.AddResidualBlock(pp, NULL, vec);

  //initial residual需要计算吗？？ 可以省略吧。。
  {
    Eigen::VectorXd residual;
    residual.setZero(3);

    //Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>
    std::vector<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>,
                Eigen::aligned_allocator<Eigen::Matrix<double,3,3,Eigen::RowMajor>>> jacs(totalVertices + 1);
    double **jacPointers = new double*[totalVertices + 1];
    for (int i = 0; i < totalVertices + 1; ++i) {
      jacPointers[i] = jacs[i].data();
    }
    pp->Evaluate(&vec[0], residual.data(), jacPointers);
//    std::cout << "initial residual " << residual.transpose() << std::endl;

    delete []jacPointers;
  }
  return std::make_pair(pp, vec);
}
std::pair<AccelT*, std::vector<double*>> addAccelMeasurement(ceres::Problem &problem, TestSplineSO3 &splineR,
                                                             TestSpline &splineT,
                                                             spline_time_t measurementTime, const Eigen::Vector3d &ma){
    AccelT * AT(new AccelT(measurementTime,ma,splineR,splineT));
    TestSplineSO3::SegmentIterator tiR = splineR.getSegmentIterator(measurementTime);
    TestSplineSO3::SegmentIterator firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
    tiR = splineR.getSegmentIterator(measurementTime);
    TestSpline::SegmentIterator tiT = splineT.getSegmentIterator(measurementTime);
    TestSpline::SegmentIterator firstRelevantControlVertexItT(splineT.getFirstRelevantSegmentByLast(tiT));
    tiT = splineT.getSegmentIterator(measurementTime);

    AT->setControlVertexRange(firstRelevantControlVertexItR,firstRelevantControlVertexItT);
    std::vector<double*> vec;
    auto end = tiR;
    ++end;
    int addedBlockR = 0;
    int totalvertices = 0;
    for(auto it = firstRelevantControlVertexItR;it!=end; ++it){
        vec.emplace_back(it->getControlVertex().data());
        AT->AddParameterBlock(4);
        ++addedBlockR;
        totalvertices++;
    }
    if(addedBlockR != 4){
        std::cout << "unequalt order blocks R" << std::endl;
    }

    auto endT = tiT;
    endT++;
    int addedBlockT = 0;
    for(auto it = firstRelevantControlVertexItT; it != endT; ++it){
        vec.emplace_back(it->getControlVertex().data());
        AT->AddParameterBlock(3);
        addedBlockT++;
        totalvertices++;
    }
    AT->SetNumResiduals(3);
    AT->cauchyLossFunctionPtr_ = new ::ceres::CauchyLoss(1);
    problem.AddResidualBlock(AT,AT->cauchyLossFunctionPtr_ ? AT->cauchyLossFunctionPtr_ : NULL,vec);

    return std::make_pair(AT,vec);
}

} // embedded namespace

TEST(EuclideanBSplineCeresTestSuite, OneSegment) {
  TestSpline rbspline;
  std::vector<spline_time_t> timesV;
  std::vector<typename TestSpline::point_t,
              Eigen::aligned_allocator<typename TestSpline::point_t>>
      interpolationPointsV;
  const auto &manifold = rbspline.getManifold();
  auto p = manifold.getIdentity();
  int numberOfInterpolationPoints = 2;
  int numberOfSegments = 1;
  double lambda = 0.1;
  const spline_time_t minTime = 0, duration = TestSpline::TimePolicy::getOne(),
               maxTime = minTime + duration;
  timesV.push_back(minTime);
  timesV.push_back(maxTime);
  for (int i = 0; i < numberOfInterpolationPoints; i++) {
    p = manifold.exp(p, 0.0 * TestSpline::tangent_vector_t::Random(
                                   (int)manifold.getDimension()));
    interpolationPointsV.push_back(p);
  }

  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      rbspline, timesV, interpolationPointsV, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);
  rbspline.print();

  ceres::Problem problem;
  int count = 0;
  for (auto iter = rbspline.getAbsoluteBegin(); iter != rbspline.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3 /*localParameterization*/);
  }

  ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  //parameters不是已经得到了吗？这里为什么还需要再写一个函数addPositionMeasurement来得到parameters呢？？？
  //这个函数的作用到底是什么呢？addparameterblock的作用是什么？？

  double sensorDelay = spline_duration_t(0.2e9);
  problem.AddParameterBlock(&sensorDelay, 1);
  Eigen::Vector3d pW(1.0, 1.0, 1.0);
  std::vector<PositionPriorT*> positionMeasurements;
  std::vector<std::vector<double*>> parameters;
  //这个numObservations 应该是关键帧的数量吧
  int numObservations = 1;
  for (int i = 0; i < numObservations; ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
    std::pair<PositionPriorT *, std::vector<double *>> res = addPositionMeasurement(problem, rbspline, sensorDelay,
                           minTime - sensorDelay + 0.5 * duration + i * 100, pW);
    positionMeasurements.push_back(res.first);
    parameters.emplace_back(res.second);
  }

  optimize(problem);
//  rbspline.print();
  //为什么optimize之后还需要再evaluate呢？？
  for (int i = 0; i < numObservations; ++i) {
    Eigen::Vector3d residual;
    positionMeasurements[i]->Evaluate(&parameters[i][0], residual.data(), NULL);
    EXPECT_LT(residual.lpNorm<Eigen::Infinity>(), 1e-4);
  }
  for(int i=0; i< numObservations; i++){
      for(int j=0;j<parameters[i].size();j++){
          std::cout<<parameters[i][j]<<" ";
      }
      std::cout<<std::endl;
  }
}
TEST(ReprojectionErrorTestSuite, OneSegment2) {
    std::string folder="/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH03";
    std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
    std::cout << "folder " << folder << std::endl;
    vmap->loadVimapFromFolder(folder);
    std::cout << "load done!" << std::endl;
}

TEST(ReprojectionErrorTestSuite, OneSegment) {
  TestSpline splineT;
  TestSplineSO3 splineR;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  double lambda=0.0;
  std::string folder="/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH03";
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;
//  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer(folder));
  //if(!vmap->createValidKeypoints())std::cout<<"create error!"<<std::endl;
  std::vector<time_t> t;
  for(size_t i=0;i<vmap->vertices().size();i++){
      t.push_back(vmap->vertices()[i].time_ns);
  }
  //int numberOfSegments=100;
  int numberOfSegments=10 * 132;
  std::vector<TestSplineSO3::point_t, Eigen::aligned_allocator<TestSplineSO3::point_t>> tempR;
  for(size_t i=0;i<vmap->vertices().size();i++){
      double noise = gauss_rand(0,0.017);
      //double noise = 0;
      Eigen::Matrix<double, 3, 1>  delta;
      TestSplineSO3::point_t r = vmap->vertices()[i].q_WS_.coeffs() ;
      delta[0] = noise;
      delta[1] = noise;
      delta[2] = noise;
      Eigen::Matrix<double, 4, 1> Rplus;
      Rplus =hamilton::qplus(hamilton::axisAngle2quat(delta) , r);

      tempR.emplace_back(Rplus);
  }

  std::vector<TestSpline::point_t, Eigen::aligned_allocator<TestSpline::point_t>> tempT;
  for(size_t i=0;i<vmap->vertices().size();i++){
      double noise = gauss_rand(0,0.02);
      //double noise = 0;
      TestSpline::point_t t = vmap->vertices()[i].p_WS_;
      t[0] += noise;
      t[1] += noise;
      t[2] += noise;
      tempT.emplace_back(t);
  }
  //如何把读进来的四元数转换为point_t??
  //problem: 如何得到times以及numofsegments还有temp呢？？
  time_t buffer=3 * 1 / 10 * 1e9;
  time_t min_time=t[0]-buffer;
  time_t max_time=t[t.size()-1]+buffer;

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, t, tempR, numberOfSegments, 0.01,
      bsplines::FittingBackend::DENSE);
  //splineR.print();
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorR.eval()<<std::endl;
    std::cout<<std::endl;
  }*/
    std::cout<<std::endl;
    std::cout<<std::endl;
    std::cout<<std::endl;
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, t, tempT, numberOfSegments, 0.01,
      bsplines::FittingBackend::DENSE);
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorT = splineT.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorT.eval()<<std::endl;
    std::cout<<std::endl;
  }*/

  ceres::Problem problem;
  int count = 0;
  bsplines::RotationLocalParamization* temp=new bsplines::RotationLocalParamization();
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4 , temp);
  }
  for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd(); iter++, count++) {
      //bsplines::RotationLocalParamization* temp=new bsplines::RotationLocalParamization();
    problem.AddParameterBlock(iter->getControlVertex().data(), 3 );
    //delete temp;
  }
  //ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelay = 0;
  //Eigen::Matrix<double,8,1> distortion(458.654,457.296,-0.28340811,0.07395907,0.00019359,1.76187114*1e-5,367.215,248.375);
  Eigen::Matrix<double,8,1> distortion;
  distortion << 458.654,457.296,0,0,0,0,367.215,248.375;
  Eigen::Matrix<double,4,4> TBC;
  TBC(0,0)= 0.0148655429818; TBC(0,1)= -0.999880929698;TBC(0,2)= 0.00414029679422; TBC(0,3)= -0.0216401454975 ;
  TBC(1,0)= 0.999557249008; TBC(1,1)= 0.0149672133247;TBC(1,2)= 0.025715529948; TBC(1,3)= -0.064676986768 ;
  TBC(2,0)= -0.0257744366974; TBC(2,1)= 0.00375618835797;TBC(2,2)= 0.999660727178; TBC(2,3)= 0.00981073058949 ;
  TBC(3,0)= 0.0; TBC(3,1)= 0.0;TBC(3,2)= 0.0; TBC(3,3)= 1.0 ;
  TBC=TBC.transpose().eval();
  //TBC.setIdentity();
  Eigen::Matrix<double,3,3> RBC=TBC.block(0,0,3,3);
  Eigen::Matrix<double,3,1> tBC=TBC.block(0,3,3,1);

  problem.AddParameterBlock(&sensorDelay, 1);
  std::vector<ReprojectionT*> positionMeasurements;
  std::vector<std::vector<double*>> parameters;
  //这个numObservations 应该是关键帧的数量吧
  //int numObservations = 1;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
      spline_time_t measurementTime=t[i];
      for(size_t j=0;j<vmap->validKeypoints()[i].corners.size();j++){
          Eigen::Vector2d mz=vmap->validKeypoints()[i].corners[j];
          double noise = gauss_rand(0,2);
          mz[0] += noise; mz[1] += noise;
          size_t Xid=vmap->validKeypoints()[i].corner_ids[j];
          //std::cout<<"Xid:"<<Xid<<std::endl;
          //std::cout<<"Vmap->landmarks.size():"<<vmap->landmarks().size()<<std::endl;
          std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
          for(size_t k=0; k<vmap->landmarks().size();k++){
              if(Xid==vmap->landmarks()[k].landmark_index){
                  (*VectorX)[0] = vmap->landmarks()[k].position[0];
                  (*VectorX)[1] = vmap->landmarks()[k].position[1];
                  (*VectorX)[2] = vmap->landmarks()[k].position[2];
                  //std::cout<<"VectorX:"<<VectorX<<std::endl;
                  VectorXArray.emplace_back(VectorX);
                  break;
              }
          }
          //Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);
          std::pair<ReprojectionT *, std::vector<double *>> res=addPositionMeasurementSO3(problem, splineR, splineT, sensorDelay,
                                                                *VectorX, distortion,RBC,tBC, measurementTime, mz);

          positionMeasurements.push_back(res.first);
          parameters.emplace_back(res.second);
      }
  }

  optimize(problem);
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimiztion.txt";
  outcsv1.open(pathfile,std::ios::out);
  if(!outcsv1){
      std::cout<<"文件打开失败！"<<std::endl;
  }
  outcsv1 << std::fixed;

  for(size_t i = 0; i<vmap->vertices().size(); ++i){
      outcsv1 << t[i] <<" ";

      auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
      auto evaluatorT = splineT.template getEvaluatorAt<5>(t[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1] << " " << R[2] << " " << R[3] ;
      outcsv1 << std::endl;
  }
  outcsv1.close();
}
TEST(StereoInertialTestSuite, OneSegment) {
  TestSpline splineT;
  TestSplineSO3 splineR;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  double lambda=0.0;
  std::string folder="/home/liu/catkin_ws/src/aslam_splines/bsplines_ceres/test/data/MH03";
  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer());
  std::cout << "folder " << folder << std::endl;
  vmap->loadVimapFromFolder(folder);
  std::cout << "load done!" << std::endl;
//  std::shared_ptr<vio::VimapContainer> vmap(new vio::VimapContainer(folder));
  //if(!vmap->createValidKeypoints())std::cout<<"create error!"<<std::endl;
  std::vector<spline_time_t> t;
  for(size_t i=0;i<vmap->vertices().size();i++){
      t.push_back(vmap->vertices()[i].time_ns);
  }
  //int numberOfSegments=100;
  int numberOfSegments=5 * 115;
  std::vector<TestSplineSO3::point_t, Eigen::aligned_allocator<TestSplineSO3::point_t>> tempR;
  for(size_t i=0;i<vmap->vertices().size();i++){
      double noise = gauss_rand(0,0.017);
      //double noise = 0;
      Eigen::Matrix<double, 3, 1>  delta;
      TestSplineSO3::point_t r = vmap->vertices()[i].q_WS_.coeffs() ;
      delta[0] = noise;
      delta[1] = noise;
      delta[2] = noise;
      Eigen::Matrix<double, 4, 1> Rplus;
      Rplus =hamilton::qplus(hamilton::axisAngle2quat(delta) , r);

      tempR.emplace_back(Rplus);
  }

  std::vector<TestSpline::point_t, Eigen::aligned_allocator<TestSpline::point_t>> tempT;
  for(size_t i=0;i<vmap->vertices().size();i++){
      double noise = gauss_rand(0,0.02);
      //double noise = 0;
      TestSpline::point_t t = vmap->vertices()[i].p_WS_;
      t[0] += noise;
      t[1] += noise;
      t[2] += noise;
      tempT.emplace_back(t);
  }
  //如何把读进来的四元数转换为point_t??
  //problem: 如何得到times以及numofsegments还有temp呢？？
  time_t buffer=3 * 1 / 5 * 1e9;
  time_t min_time=t[0]-buffer;
  time_t max_time=t[t.size()-1]+buffer;

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      splineR, min_time, max_time, t, tempR, numberOfSegments, 0.001,
      bsplines::FittingBackend::DENSE);
  //splineR.print();
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorR.eval()<<std::endl;
    std::cout<<std::endl;
  }*/
    std::cout<<std::endl;
    std::cout<<std::endl;
    std::cout<<std::endl;
  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      splineT, min_time, max_time, t, tempT, numberOfSegments, 0.001,
      bsplines::FittingBackend::DENSE);
  /*for(size_t i=0;i<t.size();i++){
    auto evaluatorT = splineT.template getEvaluatorAt<5>(t[i]);
    std::cout<<evaluatorT.eval()<<std::endl;
    std::cout<<std::endl;
  }*/

//  int64_t measurement_time = t[3];
//  bsplines::EuclideanBSpline<4,3, bsplines::NsecTimePolicy>::SegmentIterator tiT = splineT.getSegmentIterator(measurement_time);
//  bsplines::EuclideanBSpline<4,3, bsplines::NsecTimePolicy>::SegmentIterator firstRelevantControlVertexItT(splineT.getFirstRelevantSegmentByLast(tiT));
//  tiT=splineT.getSegmentIterator(measurement_time);
//  bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::SegmentIterator tiR = splineR.getSegmentIterator(measurement_time);
//  bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::SegmentIterator firstRelevantControlVertexItR(splineR.getFirstRelevantSegmentByLast(tiR));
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
//  auto evaluatorR = splineR.template getEvaluatorAt<2>(measurement_time/*,parameters,firstRelevantControlVertexItR,4*/);
//  auto evaluatorT = splineT.template getEvaluatorAt<2>(measurement_time/*,parameters+4,firstRelevantControlVertexItT,4*/);
//  typename bsplines::SO3BSpline<4,bsplines::NsecTimePolicy>::TYPE::point_t R = evaluatorR.eval();
//  typename bsplines::EuclideanBSpline<4,3, bsplines::NsecTimePolicy>::TYPE::point_t T = evaluatorT.evalD(0);
//  typename bsplines::EuclideanBSpline<4, 3, bsplines::NsecTimePolicy>::TYPE::point_t a = evaluatorT.evalD(2);
//  std::cout<<"T:"<<T<<std::endl;
//  std::cout<<"a:"<<a<<std::endl;


  ceres::Problem problem;
  int count = 0;
  bsplines::RotationLocalParamization* temp=new bsplines::RotationLocalParamization();
  for (auto iter = splineR.getAbsoluteBegin(); iter != splineR.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 4 , temp);
  }
  for (auto iter = splineT.getAbsoluteBegin(); iter != splineT.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3 );
  }
  //ASSERT_EQ(count, TestSpline::SplineOrder * 2);

  double sensorDelay = 0;
  Eigen::Matrix<double,8,1> distortion;
  distortion << 458.654,457.296,0,0,0,0,367.215,248.375;
  // camera extrinsics with repect to the body frame in MH03
  Eigen::Matrix<double,4,4> TBC;
  TBC(0,0)= 0.0148655429818; TBC(0,1)= -0.999880929698;TBC(0,2)= 0.00414029679422; TBC(0,3)= -0.0216401454975 ;
  TBC(1,0)= 0.999557249008; TBC(1,1)= 0.0149672133247;TBC(1,2)= 0.025715529948; TBC(1,3)= -0.064676986768 ;
  TBC(2,0)= -0.0257744366974; TBC(2,1)= 0.00375618835797;TBC(2,2)= 0.999660727178; TBC(2,3)= 0.00981073058949 ;
  TBC(3,0)= 0.0; TBC(3,1)= 0.0;TBC(3,2)= 0.0; TBC(3,3)= 1.0 ;
  TBC=TBC.inverse().eval();
  Eigen::Matrix<double,3,3> RBC=TBC.block(0,0,3,3);
  Eigen::Matrix<double,3,1> tBC=TBC.block(0,3,3,1);

  problem.AddParameterBlock(&sensorDelay, 1);
  std::vector<ReprojectionT*> positionMeasurements;
  //std::vector<std::vector<double*>> parameters;
  //这个numObservations 应该是关键帧的数量吧
  //int numObservations = 1;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < vmap->vertices().size(); ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
      spline_time_t measurementTime=t[i];
      for(size_t j=0;j<vmap->validKeypoints()[i].corners.size();j++){
          Eigen::Vector2d mz=vmap->validKeypoints()[i].corners[j];
          double noise = gauss_rand(0,2);
          mz[0] += noise; mz[1] += noise;
          size_t Xid=vmap->validKeypoints()[i].corner_ids[j];
          //std::cout<<"Xid:"<<Xid<<std::endl;
          //std::cout<<"Vmap->landmarks.size():"<<vmap->landmarks().size()<<std::endl;
          std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
          for(size_t k=0; k<vmap->landmarks().size();k++){
              if(Xid==vmap->landmarks()[k].landmark_index){
                  (*VectorX)[0] = vmap->landmarks()[k].position[0];
                  (*VectorX)[1] = vmap->landmarks()[k].position[1];
                  (*VectorX)[2] = vmap->landmarks()[k].position[2];
                  //std::cout<<"VectorX:"<<VectorX<<std::endl;
                  VectorXArray.emplace_back(VectorX);
                  break;
              }
          }
          //Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);
          std::pair<ReprojectionT *, std::vector<double *>> res=addPositionMeasurementSO3(problem, splineR, splineT, sensorDelay,
                                                                *VectorX, distortion,RBC,tBC, measurementTime, mz);

          positionMeasurements.push_back(res.first);
          //parameters.emplace_back(res.second);
      }
  }


  //优化 accelfactor
  std::vector<spline_time_t> imu_t;
  for(size_t i = 0; i < vmap->imuData().size();i++){
      //std::cout<<"imu_time:"<<vmap->imuData().size()<<std::endl;
      imu_t.push_back(vmap->imuData()[i].sec_*1e9 + vmap->imuData()[i].nsec_);
  }

  for(size_t i = 0; i < vmap->imuData().size();i++){
      spline_time_t measurementTime = imu_t[i];
      if(measurementTime < min_time || measurementTime > max_time){
          continue;
      }
      std::shared_ptr<Eigen::Vector3d> ma(new Eigen::Vector3d());
      (*ma)[0] = vmap->imuData()[i].a_[0];
      (*ma)[1] = vmap->imuData()[i].a_[1];
      (*ma)[2] = vmap->imuData()[i].a_[2];
      std::pair<AccelT*, std::vector<double*>> res = addAccelMeasurement(problem,splineR,splineT,measurementTime,*ma);
  }

  optimize(problem);
  std::ofstream outcsv1;

  std::string pathfile = "vertices_after_optimiztion_Stereo_Intertial.txt";
  outcsv1.open(pathfile,std::ios::out);
  if(!outcsv1){
      std::cout<<"文件打开失败！"<<std::endl;
  }
  outcsv1 << std::fixed;

  for(size_t i = 0; i<vmap->vertices().size(); ++i){
      outcsv1 << t[i] <<" ";

      auto evaluatorR = splineR.template getEvaluatorAt<5>(t[i]);
      auto evaluatorT = splineT.template getEvaluatorAt<5>(t[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSpline::point_t T = evaluatorT.eval();
      outcsv1 << T[0] << " " << T[1] << " " << T[2] << " " << R[0] << " " << R[1] << " " << R[2] << " " << R[3] ;
      outcsv1 << std::endl;
  }
  outcsv1.close();
}
TEST(ReprojectionErrorTestSuite, OneSegment3) {
  TestSplineSO3 RSpline;
  TestSpline rbspline;
  std::vector<spline_time_t> timesV;
  unsigned seed;
  seed = 47; // time(0);
  srand(seed);
  std::vector<typename TestSpline::point_t,
              Eigen::aligned_allocator<typename TestSpline::point_t>>
      interpolationPointsV;
  std::vector<time_t> tR;
  const auto &manifold = rbspline.getManifold();
  auto p = manifold.getIdentity();
  int numberOfInterpolationPoints = 50;
  int numberOfSegments = 30;
  double lambda = 0.1;
  for (int i = 0; i < numberOfInterpolationPoints; i++) {
    p = manifold.exp(p, 0.0 * TestSpline::tangent_vector_t::Random(
                                   (int)manifold.getDimension()));
    interpolationPointsV.push_back(p);
  }

  std::vector<typename TestSplineSO3::point_t,
              Eigen::aligned_allocator<typename TestSplineSO3::point_t>>
      interpolationPointsR;
  for (int i = 0; i < numberOfInterpolationPoints; i++) {
      auto temp = Eigen::Quaternion<double>::UnitRandom();
    //p = manifold.exp(p, 0.0 * TestSplineSO3::tangent_vector_t::Random(
                                   //(int)manifold.getDimension()));
    interpolationPointsR.push_back(temp.coeffs());
    tR.push_back(1e8*i+1e9);
}
  time_t buffer = 1.6e8 ;
  spline_time_t minTimeR = tR[0] - buffer ;
  spline_time_t maxTimeR = tR[tR.size()-1] + buffer;


  bsplines::BSplineFitter<TestSpline>::initUniformSpline(
      rbspline, minTimeR, maxTimeR, tR , interpolationPointsV, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);

  bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
      RSpline, minTimeR , maxTimeR, tR , interpolationPointsR, numberOfSegments, lambda,
      bsplines::FittingBackend::DENSE);

  ceres::Problem problem;
  int count = 0;
    bsplines::RotationLocalParamization* temp=new bsplines::RotationLocalParamization();
  for (auto iter = RSpline.getAbsoluteBegin(); iter != RSpline.getAbsoluteEnd(); iter++, count++) {
        problem.AddParameterBlock(iter->getControlVertex().data(), 4 ,  temp);
  }

  for (auto iter = rbspline.getAbsoluteBegin(); iter != rbspline.getAbsoluteEnd(); iter++, count++) {
    problem.AddParameterBlock(iter->getControlVertex().data(), 3 );
  }

  //ASSERT_EQ(count, TestSpline::SplineOrder * 2);


  //parameters不是已经得到了吗？这里为什么还需要再写一个函数addPositionMeasurement来得到parameters呢？？？
  //这个函数的作用到底是什么呢？addparameterblock的作用是什么？？

  double sensorDelay = 0;
  Eigen::Matrix<double,8,1> distortion;
  distortion << 458.654,457.296,0.0,0.0,0.0,0.0,367.215,248.375;
  Eigen::Matrix<double,4,4> TBC;
  TBC(0,0)= 0.0148655429818; TBC(0,1)= -0.999880929698;TBC(0,2)= 0.00414029679422; TBC(0,3)= -0.0216401454975 ;
  TBC(1,0)= 0.999557249008; TBC(1,1)= 0.0149672133247;TBC(1,2)= 0.025715529948; TBC(1,3)= -0.064676986768 ;
  TBC(2,0)= -0.0257744366974; TBC(2,1)= 0.00375618835797;TBC(2,2)= 0.999660727178; TBC(2,3)= 0.00981073058949 ;
  TBC(3,0)= 0.0; TBC(3,1)= 0.0;TBC(3,2)= 0.0; TBC(3,3)= 1.0 ;
  TBC=TBC.inverse().eval();
  Eigen::Matrix<double,3,3> RBC=TBC.block(0,0,3,3);
  Eigen::Matrix<double,3,1> tBC=TBC.block(0,3,3,1);
  //这个numObservations 应该是关键帧的数量吧
  //int numObservations = 1;

  std::vector<std::shared_ptr<Eigen::Vector3d>> VectorXArray;

  for (size_t i = 0; i < tR.size(); ++i) {
      //基本思路是根据当前的关键帧ID定位相应的MapPoint和Keypoint以及当前的时间
      spline_time_t measurementTime=tR[i];
      auto evaluatorT = rbspline.template getEvaluatorAt<5>(tR[i]);
      Eigen::Vector3d t = evaluatorT.eval();
      auto evaluatorR = RSpline.template getEvaluatorAt<5>(tR[i]);
      TestSplineSO3::point_t R = evaluatorR.eval();
      Eigen::Map<Eigen::Quaternion<double>> q(R.data());
      Eigen::Matrix3d R_bw = q.toRotationMatrix();
      Eigen::Matrix4d T ;
      T.block(0,0,3,3) = R_bw * RBC.transpose().eval();

      T.block(0,3,3,1) = R_bw * -RBC.transpose() * t + t;
      T(3,0)=0 ; T(3,1) = 0; T(3,2) = 0; T(3,3) = 1;

      for(size_t j = 0; j < 10; j++){
          Eigen::Vector2d tempMz;
          tempMz[0] = rand() % 750 + 1;
          tempMz[1] = rand() % 480 + 1;
          double tempDepth = rand() % 100 + 1;
          double cu = distortion[6]; double cv = distortion[7];
          double fx = distortion[0]; double fy = distortion[1];
          double x_dis = (tempMz[0] - cu) / fx ;
          double y_dis = (tempMz[1] - cv) / fy ;
          double Px = x_dis * tempDepth ;
          double Py = y_dis * tempDepth ;
          Eigen::Vector4d P ; P[0] = Px ; P[1] = Py; P[2] = tempDepth; P[3] = 1;
          Eigen::Vector4d X;
          X = T * P ;
          std::shared_ptr<Eigen::Vector3d> VectorX(new Eigen::Vector3d());
          double noise = gauss_rand(0,0.5);
          (*VectorX)[0] = X[0] + noise; (*VectorX)[1] = X[1] + noise; (*VectorX)[2] = X[2] + noise;
          VectorXArray.push_back(VectorX);
          //Eigen::Map<Eigen::Vector3d> VectorXMap(VectorX);
          std::pair<ReprojectionT *, std::vector<double *>> res = addPositionMeasurementSO3(problem, RSpline , rbspline, sensorDelay,
                                                                *VectorX, distortion,RBC,tBC, measurementTime, tempMz);
      }
    //positionMeasurements.push_back(res.first);
    //parameters.emplace_back(res.second);
  }

  optimize(problem);
}

TEST(EigenTestSuite, reinterpretCast) {
  constexpr int D = 20;
  Eigen::Matrix<double, D, 1> v;
  for (int i = 0; i < D; ++i) {
    v[i] = i + 1;
  }
  double *a = new double[D];
  for (int i = 0; i < D; ++i) {
    a[i] = D + i + 1;
  }

  double *p = v.data();
  Eigen::Matrix<double, D, 1> *vp1 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(p);
  Eigen::Matrix<double, D, 1> *vp2 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(a);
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
  delete[] a;
}
