/**
 * @file   SO3RelMotion.hpp
 * @author Jianzhu Huai
 * @date   Oct 26 2021
 *
 * @brief  The relative motion ceres solver error term based on SO3 b splines.
 *
 *
 */

#ifndef SO3_REL_MOTION_HPP
#define SO3_REL_MOTION_HPP

#include "bsplines/DiffManifoldBSpline.hpp"
#include "ceres/ceres.h"
#include "ceres/rotation.h"
#include "ceres/local_parameterization.h"
#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"
#include "bsplines/hamilton_quaternion.h"
#include <eigen3/Eigen/Geometry>
#include <cstdlib>

#define G_constant 9.80665
namespace bsplines {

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

//if the size of parameter blocks and the size of the residual vector is known at the compile time
class SO3RelMotion : public ::ceres::SizedCostFunction<3, 4, 4> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3RelMotion() {}

  SO3RelMotion();

  SO3RelMotion(const Eigen::Quaterniond &measured_q_AB);

  bool Evaluate(double const *const *parameters, double *residuals,
                double **jacobians) const final;

private:
  Eigen::Quaterniond measured_q_AB_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class PositionPrior : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  
  typedef ::ceres::CostFunction base_t;

  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar> spline_t;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~PositionPrior() {}

  PositionPrior(time_t measurementTime, const Eigen::Matrix<TScalar, 3, 1> &measured_pW, const spline_t &spline) :
    measurementTime_(measurementTime), measured_pW_(measured_pW), spline_(spline) {}

  void setControlVertexRange(
      typename spline_t::SegmentConstIterator firstVertexIter,
      typename spline_t::SegmentConstIterator lastVertexIter) {
    firstVertexIt_ = firstVertexIter;
    sensorParameterIndex_ = std::distance(firstVertexIter, lastVertexIter) + 1;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    typename TTimePolicy::duration_t timeDelay =
        parameters[sensorParameterIndex_][0];
    auto clampedTime = spline_.clampTime(measurementTime_ + timeDelay);
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluator = spline_.template getEvaluatorAt<1>(clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
    Eigen::Vector3d p = evaluator.eval();

    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = p - measured_pW_;

    if (jacobians) {
      int numControlVertices = sensorParameterIndex_;
      int firstRelevantIndex = std::distance(
          firstVertexIt_, evaluator.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndex; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
      //雅可比矩阵的大小问题？在这里为什么是3，3*splineOrder？
      //那么在reprojectionfactor中是什么呢？
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      evaluator.evalJacobian(0, jacs);
      Eigen::Matrix<TScalar, 3, 1> vel = evaluator.evalD(1);
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j = jacs.template block<3, 3>(0, 3 * k);
        }
      }
      for (; i < numControlVertices; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> j(jacobians[i]);
        j = vel;
      }
    }
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 3, 1> measured_pW_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator firstVertexIt_; // time of the first control vertex in the parameters passed to cost function
  size_t sensorParameterIndex_; // index of the first sensor parameter in the parameters passed to the cost function.
};

// TO DO shangjia: implement Reprojection factor, Accelerate factor, Gyro factor

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class Reprojectionfactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;

    typedef bsplines::SO3BSpline<4, TTimePolicy> spline_t; //stands for matrix R
    typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar> Euspline_t; //stands for matrix T
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Reprojectionfactor() {}

    //构造函数
    Reprojectionfactor(time_t measurementTime, const Eigen::Matrix<TScalar,2,1> &measured_z, Eigen::Matrix<double,8,1> &distortion,Eigen::Matrix<double,3,3> RBC,
                       Eigen::Matrix<double,3,1> TBC, const spline_t &spline, const
                       Euspline_t &euspline) :
        measurementTime_(measurementTime),measured_z_(measured_z),distortion(distortion),R_BC(RBC),T_BC(TBC),spline_(spline),euspline_(euspline){}

    void setControlVertexRange(
        typename spline_t::SegmentConstIterator firstVertexIter,
        /*typename spline_t::SegmentConstIterator lastVertexIter,*/
        typename Euspline_t::SegmentConstIterator firstVertexIterEu
        /*typename Euspline_t::SegmentConstIterator lastVertexIterEu*/) {
      firstVertexItSO3_ = firstVertexIter; firstVertexItEu_=firstVertexIterEu;
      sensorParameterIndexSO3_ = 4;
      sensorParameterIndexEu_=8;
      //这里需要说明的是对应的pararmeter block中参数的存储方式，先是对应B样条阶数的R矩阵,然后是对应B样条阶数的T，跟着sensordelay
      //是整个重投影误差问题的X
    }

    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final {
      typename TTimePolicy::duration_t timeDelay =
          parameters[sensorParameterIndexEu_][0];
      //auto clampedTime = spline_.clampTime(measurementTime_ + timeDelay);
      //problem1: 如何通过两个参数矩阵R、T来初始化evaluator呢？
      //auto evaluatorR = spline_template getEvalutorAt<3>(clampedTime,parameters,firstVertexItSO3_);
      auto evaluatorR = spline_.template getEvaluatorAt<5>(measurementTime_, parameters, firstVertexItSO3_, 4);
      auto evaluatorT = euspline_.template getEvaluatorAt<5>(measurementTime_, parameters + 4, firstVertexItEu_, 4);


      //Eigen::Map<const Eigen::Vector3d> vectorX(parameters[sensorParameterIndexEu_+1]);
      Eigen::Vector3d vectorX;
      vectorX[0] = parameters[sensorParameterIndexEu_+1][0];
      vectorX[1] = parameters[sensorParameterIndexEu_+1][1];
      vectorX[2] = parameters[sensorParameterIndexEu_+1][2];
      //std::cout<<"vectorX:"<<vectorX<<std::endl;

//R*x = q*x;
      typename spline_t::point_t R=evaluatorR.eval();
      typename Euspline_t::point_t T=evaluatorT.eval();

      //const TScalar* Rdata=R.data();
      //const TScalar* Tdata=T.data();
      //首先计算最小二乘重投影误差的residuals
      Eigen::Matrix<TScalar,3,1> t(T[0],T[1],T[2]);
      Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
      //std::cout<<"q.x"<<q.x()<<"q.y:"<<q.y()<<"q.z:"<<q.z()<<"q.w:"<<q.w()<<std::endl;

      Eigen::Matrix3d R_WB=q.toRotationMatrix();
      //std::cout<<"t:"<<t<<std::endl<<"R_WB " << R_WB << std::endl;
      R_WB=R_WB.transpose().eval();
      t = - R_WB * t;

      //Rdata[0],[1],[2] are the angle-axis rotation
      Eigen::Matrix<TScalar,3,1> p;
      //ceres::AngleAxisRotatePoint(Rdata,vectorX,p);
      //p=R_BC*R_WB*vectorX;
      p=R_BC*R_WB*vectorX;
      t = R_BC * t + T_BC;
      //std::cout<<"p"<<p<<std::endl<<std::endl;
      //Tdata[0],[1],[2] are the translation
      //t=R_BC*t+T_BC;
      //std::cout<<"t:"<<t<<std::endl<<std::endl;
      p[0]+=t[0];p[1]+=t[1];p[2]+=t[2];
      //std::cout<<"new p:"<<p<<std::endl<<std::endl;
      //Compute the center of distortion. The sign change comes from
      //the camera model that Noah Snavely's Bundler assumes, whereby
      //the camera coordinate system has a negative z axis.


      TScalar xp=p[0]/p[2];
      TScalar yp=p[1]/p[2];
      TScalar r2=xp*xp+yp*yp;
      //std::cout<<"xp,yp now:"<<xp<<" "<<yp<<std::endl;
      //distortion[0],[1]->fx,fy; distortion[2],[3]-> k1,k2; distortion[4],[5]->p1,p2 ; distortion[6],[7]-> cx,cy
      //Apply second and fourth order radial distortion.
      const TScalar &l1=distortion[2];//k1
      const TScalar &l2=distortion[3];//k2
      //Compute final projected point position
      const TScalar & focal_x = distortion[0];
      const TScalar & focal_y = distortion[1];
      //std::cout<<"xp:"<<xp<<" "<<"yp:"<<yp<<std::endl;
      TScalar x_dis=xp*(1.0+r2*(l1+l2*r2))+2*distortion[4]*xp*yp+distortion[5]*(r2+2*xp*xp);
      TScalar y_dis=yp*(1.0+r2*(l1+l2*r2))+2*distortion[5]*xp*yp+distortion[4]*(r2+2*yp*yp);
      //std::cout<< "x_dis:"<<x_dis<<"y_dis:"<<y_dis<<std::endl;
      x_dis = focal_x * x_dis+distortion[6];
      y_dis = focal_y * y_dis +distortion[7];
      //std::cout<<"x_dis:"<<x_dis<<" "<<"y_dis:"<<y_dis<<std::endl;
      Eigen::Matrix<TScalar,2,1> predicted_z;
      predicted_z[0]=x_dis;
      predicted_z[1]=y_dis;
      Eigen::Map<Eigen::Vector2d> res(residuals);
      res = predicted_z-measured_z_;

      Eigen::Matrix2d covariance ;
      covariance(0,0) = 4; covariance(0,1) = 0;
      covariance(1,0) = 0 ; covariance(1,1) = 4;
      Eigen::Matrix2d information;
      information = covariance.inverse().eval();
      Eigen::LLT<Eigen::Matrix2d> lltofinformation(information);
      Eigen::Matrix2d squareRootinformation;
      squareRootinformation = lltofinformation.matrixL().transpose();
      res = squareRootinformation * res ;

      /*double noise = gauss_rand(0,2);
      res[0] += noise;
      res[1] += noise;*/


       //std::cout<<"error occur after middle 1!"<<std::endl;


       //std::cout<<"res="<<res<<std::endl;
      //接下来计算R、T的雅可比矩阵
      if (jacobians) {
        //首先计算R的
        int i = 0;
        int numControlVerticesR = sensorParameterIndexSO3_;
        int firstRelevantIndexR = std::distance(
            firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
        for (; i < firstRelevantIndexR; ++i) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jR1(
                jacobians[i]);
            jR1.setZero();
          }
        }
        //雅可比矩阵的大小问题？在这里为什么是3，3*splineOrder？
        Eigen::Matrix<TScalar, 3, 3 * 4> jacs;

        //std::cout<<"error occur at 1234"<<std::endl;

        //typename So3Spline::angular_jacobian_t J_spline;
        evaluatorR.evalJacobian(jacs);

        //std::cout<<"error occur at 123!"<<std::endl;

        Eigen::Matrix<TScalar, 4, 1> vel = evaluatorR.evalD(1);
        int k = 0;
        for (; i < firstRelevantIndexR + 4; ++i, ++k) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR2(
                jacobians[i]);
            //在这里要计算链式求导的前半部分 公式是：r(p) * C(in)/R.z * (R)T * X的反对陈矩阵
            // 如何求一个向量的反对陈矩阵??
            TScalar rp=1+distortion[2]*r2+distortion[3]*r2*r2;
            Eigen::Matrix<TScalar,2,3> Cin;
            Cin(0,0)=1/p[2]; Cin(0,1)=0; Cin(0,2)=(-1)*p[0]/p[2]/p[2];
            Cin(1,0)=0; Cin(1,1)=1/p[2]; Cin(1,2)=(-1)*p[1]/p[2]/p[2];
            //std::cout<<"Cin:"<<Cin<<std::endl;
            Eigen::Matrix3d Xinv(3,3);
            Xinv(0,0)=0; Xinv(0,1)=(-1)*vectorX[2]; Xinv(0,2)=vectorX[1];
            Xinv(1,0)=vectorX[2]; Xinv(1,1)=0; Xinv(1,2)=(-1)*vectorX[0];
            Xinv(2,0)=(-1)*vectorX[1]; Xinv(2,1)=vectorX[0]; Xinv(2,2)=0;
            Eigen::Matrix<TScalar,2,2> r1;
            r1(0,0)=focal_x; r1(0,1)=0;
            r1(1,0)=0; r1(1,1)=focal_y;
            Eigen::Matrix<TScalar,2,2> r3;
            r3(0,0)=rp+2*distortion[4]*yp+4*distortion[5]*xp;
            r3(0,1)=2*distortion[4]*xp;
            r3(1,0)=2*distortion[5]*yp;
            r3(1,1)=rp+2*distortion[5]*xp+4*distortion[4]*yp;
            //std::cout<<"Xinv:"<<Xinv<<std::endl;
            //std::cout<<"r3: "<<r3<<std::endl<<std::endl;
            Eigen::Matrix<TScalar,2,3> j;
            //std::cout<<"jac:"<<jacs.template block<3,3>(0,3*k)<<std::endl;
            Eigen::Matrix<TScalar,2,3> testtemp;
            testtemp = r1 * r3 * Cin * R_WB * Xinv ;
            //std::cout<<"testtemp:"<<testtemp<<std::endl;
            j = squareRootinformation * r1 * r3 * Cin * R_BC * R_WB * Xinv * jacs.template block<3, 3>(0, 3 * k);
            //std::cout<<"j: "<<j<<std::endl<<std::endl;
            Eigen::Matrix<TScalar,3,4> I;
            I(0,0)=1; I(0,1)=0; I(0,2)=0; I(0,3)=0;
            I(1,0)=0; I(1,1)=1; I(1,2)=0; I(1,3)=0;
            I(2,0)=0; I(2,1)=0; I(2,2)=1; I(2,3)=0;
            jR2=j * I;
          }
        }
        for (; i < numControlVerticesR; ++i) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR3(
                jacobians[i]);
            jR3.setZero();
          }
        }
        //这是什么意思？？
        /*if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> j(jacobians[i]);
          j = vel;
        }*/

        //然后计算T的

        //std::cout<<"error occur after mid 12!"<<std::endl;

        int numControlVerticesT = sensorParameterIndexEu_;
        int firstRelevantIndexT = std::distance(
            firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());

        //std::cout << "firstrelevantIndexT:" << firstRelevantIndexT << std::endl;

        int current=i;
        for (i=current ; i < firstRelevantIndexT+4; ++i) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jT1(
                jacobians[i]);
            jT1.setZero();
          }
        }
        //雅可比矩阵的大小问题？在这里为什么是3，3*splineOrder？
        Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT;
        evaluatorT.evalJacobian(0,jacsT);
        Eigen::Matrix<TScalar, 3, 1> velT = evaluatorT.evalD(1);
        k = 0;
        for (; i < firstRelevantIndexT + current + 4; ++i, ++k) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT2(
                jacobians[i]);
            //在这里要计算链式求导的前半部分 公式是：r(p) * C(in)/P.z
            TScalar rp=1+distortion[2]*r2+distortion[3]*r2*r2;
            Eigen::Matrix<TScalar,2,3> Cin;
            Cin(0,0)=1/p[2]; Cin(0,1)=0; Cin(0,2)=(-1)*p[0]/p[2]/p[2];
            Cin(1,0)=0; Cin(1,1)=1/p[2]; Cin(1,2)=(-1)*p[1]/p[2]/p[2];
            Eigen::Matrix<TScalar,2,2> r1;
            r1(0,0)=focal_x; r1(0,1)=0;
            r1(1,0)=0; r1(1,1)=focal_y;
            Eigen::Matrix<TScalar,2,2> r3;
            r3(0,0)=rp+2*distortion[4]*yp+4*distortion[5]*xp;
            r3(0,1)=2*distortion[4]*xp;
            r3(1,0)=2*distortion[5]*yp;
            r3(1,1)=rp+2*distortion[5]*xp+4*distortion[4]*yp;
            Eigen::Matrix<TScalar,2,3> temp;
            //jT2 = r1 * r3 * Cin * jacsT.template block<3, 3>(0, 3 * k);
            temp = squareRootinformation * r1 * r3 * Cin * -R_WB * jacsT.template block<3, 3>(0, 3 * k);
            /*Eigen::Matrix<TScalar,3,4> I;
            I(0,0)=1; I(0,1)=0; I(0,2)=0; I(0,3)=0;
            I(1,0)=0; I(1,1)=1; I(1,2)=0; I(1,3)=0;
            I(2,0)=0; I(2,1)=0; I(2,2)=1; I(2,3)=0;*/
            jT2 = temp ;
          }
        }
        for (; i < numControlVerticesT; ++i) {
          if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT3(
                jacobians[i]);
            jT3.setZero();
          }
        }
        //这是什么意思？？
        /*if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> j(jacobians[i]);
          j = vel;
        }*/
      }
      return true;
    }

    void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                                 TScalar **jacobians) const {
        Evaluate(parameters, residuals,jacobians);
        const double initial_res_x = residuals[0];
        const double initial_res_y = residuals[1];
        const double eps = 1e-5;

        for (size_t i=0 ; i < 4 ; i++){
            //Eigen::Vector4d qblock (parameters[i]);
            for (int k = 0 ; k < 3 ; k++) {
                Eigen::Vector4d qblock (parameters[i]);
                Eigen::Matrix<TScalar, 2, 1> residualplus;
                Eigen::Vector4d oldvalue ;
                oldvalue(0) = parameters[i][0];
                oldvalue(1) = parameters[i][1];
                oldvalue(2) = parameters[i][2];
                oldvalue(3) = parameters[i][3];
                Eigen::Vector3d epsvec(0,0,0) ;
                epsvec(k) = eps;
                //std::cout<<"qblock before:"<<qblock<<std::endl;
                qblock = hamilton::qplus(hamilton::axisAngle2quat(epsvec), qblock);
                //std::cout<<"qblock now:"<<qblock<<std::endl;
                parameters[i][0] = qblock(0);
                parameters[i][1] = qblock(1);
                parameters[i][2] = qblock(2);
                parameters[i][3] = qblock(3);
                Evaluate(parameters,residualplus.data(),nullptr);
               Eigen::Map<Eigen::Matrix<TScalar, 2, 4 , Eigen::RowMajor>> jT(
                   jacobians[i]);
               Eigen::Matrix<TScalar,2,1> temp;
               //std::cout<<"residualplus:"<<residualplus[0]<<" "<<residualplus[1]<<std::endl;
               temp(0,0)=(residualplus[0]-initial_res_x)/eps;
               temp(1,0)=(residualplus[1]-initial_res_y)/eps;
               //std::cout<<"temp0:"<<temp(0,0)<<"temp1:"<<temp(1,0)<<std::endl;
               jT.col(k) = temp;
               parameters[i][0] = oldvalue(0);
               parameters[i][1] = oldvalue(1);
               parameters[i][2] = oldvalue(2);
               parameters[i][3] = oldvalue(3);

               //temp(0,0) = 0;
               //temp(1,0) = 0;
               //jT.col(4) = temp;
               std::cout<<jacobians[i][0]<<" "<<jacobians[i][1]<<" "<<jacobians[i][2]<<" "<<jacobians[i][3]<<std::endl;
               std::cout<<jacobians[i][4]<<" "<<jacobians[i][5]<<" "<<jacobians[i][6]<<" "<<jacobians[i][7]<<std::endl;
            }
        }
        for (size_t i = 4 ; i < 8 ; i++) {
            TScalar* block = parameters[i];
            for (size_t j=0 ; j < 3 ; j++) {
                block[j] += eps;
                Eigen::Matrix<TScalar, 2, 1> residualplus;

                Evaluate(parameters, residualplus.data(),nullptr);
                Eigen::Map<Eigen::Matrix<TScalar, 2, 3 , Eigen::RowMajor>> jT(
                    jacobians[i]);
                Eigen::Matrix<TScalar,2,1> temp;
                temp(0,0)=(residualplus[0]-initial_res_x)/eps;
                temp(1,0)=(residualplus[1]-initial_res_y)/eps;
                jT.col(j) = temp;
                block[j] -= eps;

            }
        }
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,2,1> measured_z_;
    const spline_t &spline_; //share ptr to the SO3 Bspline.
    const Euspline_t &euspline_;//share ptr to the Euclidean Bspline.

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex int he parameters passed to cost function
    size_t sensorParameterIndexSO3_; //index of the first sensor parameter in the parameters passed to the cost function.

    typename Euspline_t::SegmentConstIterator firstVertexItEu_; //time of the first EU control vertex parameters passed to cost function
    size_t sensorParameterIndexEu_; //index of the first sensor parameter in the parameters passed to the cost function.

    Eigen::Matrix<TScalar,8,1> distortion; //纠正相机畸变的内参 （fx,fy,k1,k2,p1,p2,cx,cy)我们用到的数据中是考虑了相机的径向和切向畸变的

    Eigen::Matrix<TScalar,3,3> R_BC; //body frame到相机坐标系的旋转矩阵
    Eigen::Matrix<TScalar,3,1> T_BC; //body frame到相机坐标系的平移矩阵

};

class RotationLocalParamization : public ceres::LocalParameterization{
public:
    ~RotationLocalParamization() {}
    bool Plus(const double* x, const double* delta,
                      double* x_plus_delta) const final {
       Eigen::Map<const Eigen::Matrix<double, 3, 1> > delta_(delta);
       Eigen::Vector4d R(x[0],x[1],x[2],x[3]);
       Eigen::Map<Eigen::Matrix<double, 4, 1> > Rplus(x_plus_delta);
       Rplus =hamilton::qplus(hamilton::axisAngle2quat(delta_) , R);

       return true;
    }
    bool ComputeJacobian(const double* /*x*/,
                                                    double* jacobian) const final {
       Eigen::Map<Eigen::Matrix<double, 4, 3, Eigen::RowMajor> > Jp(jacobian);
       Jp.setIdentity();
       return true;
    }
    int GlobalSize() const{
        return 4;
    }

    // Size of delta.
    int LocalSize() const {
        return 3;
    }

};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class Accelfactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t; //stands for matrix R
    typedef bsplines::EuclideanBSpline<ISplineOrder,3,TTimePolicy,TScalar> Euspline_t; //stands for matrix T
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Accelfactor(){}

    //构造函数
    Accelfactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a, const spline_t &spline, const Euspline_t &euspline):
        measurementTime_(measurementTime),measured_a(measured_a), spline_(spline),euspline_(euspline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename Euspline_t::SegmentConstIterator firstVertexIterEu){
        firstVertexItSO3_ = firstVertexIter; firstVertexItEu_ = firstVertexIterEu;
        sensorParameterIndexSO3_ = 4;
        sensorParameterIndexEu_ = 8;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout:
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto evaluatorR = spline_.template getEvaluatorAt<2>(measurementTime_,parameters,firstVertexItSO3_,4);
        auto evaluatorT = euspline_.template getEvaluatorAt<2>(measurementTime_,parameters+4,firstVertexItEu_,4);
        //accbias = parameters[xx];
        std::cout<<"enter evaluate!"<<std::endl;
        typename spline_t::point_t R = evaluatorR.eval();
        typename Euspline_t::point_t a = evaluatorT.evalD(2);

        Eigen::Matrix<TScalar,3,1> a_wb(a[0],a[1],a[2]);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        Eigen::Matrix<TScalar,3,1> g(0,0,-G_constant);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb + g); // huai: a_wb - g; where are biases?
        res = predicted_a - measured_a;

        //计算R、T的雅可比矩阵
        if(jacobians){
            int i = 0;
            int numControlVerticesR = sensorParameterIndexSO3_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*4> jacs;

            evaluatorR.evalJacobian(jacs);
            int k = 0;
            for(; i < firstRelevantIndexR + 4; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb + g;
                    Eigen::Matrix3d ainv(3,3);
                    ainv(0,0) = 0; ainv(0,1) = (-1) * acc_tmp[2]; ainv(0,2) = acc_tmp[1];
                    ainv(1,0) = acc_tmp[2]; ainv(1,1) = 0; ainv(1,2) = (-1) * acc_tmp[0];
                    ainv(2,0) = (-1) * acc_tmp[1]; ainv(2,1) = acc_tmp[0]; ainv(2,2) = 0;
                    Eigen::Matrix<TScalar,3,3> tmp = R_WB.transpose()*ainv;
                    Eigen::Matrix<TScalar,3,3> j;
                    j = tmp * jacs.template block<3,3>(0,3*k);
                    Eigen::Matrix<TScalar,3,4> I;
                    I(0,0) = 1; I(0,1) = 0; I(0,2) = 0; I(0,3) = 0;
                    I(1,0) = 0; I(1,1) = 1; I(1,2) = 0; I(1,3) = 0;
                    I(2,0) = 0; I(2,1) = 0; I(2,2) = 1; I(2,3) = 0;
                    jR2 = j * I;
                }
            }
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            //然后计算T的二阶时间导数也就是加速度a的雅可比矩阵
            int numControlVerticesT = sensorParameterIndexEu_;
            int firstRelevantIndexT = std::distance(
                        firstVertexItEu_,evaluatorT.getFirstRelevantSegmentIterator());
            int current = i;
            for(i = current; i < firstRelevantIndexT + 4; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT1(
                                jacobians[i]);
                    jT1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsT;
            evaluatorT.evalJacobian(2,jacsT);
            k = 0;
            for(; i < firstRelevantIndexT + current + 4; ++i,++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT2(
                                jacobians[i]);
                    jT2 = R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
                }
            }
            for(; i < numControlVerticesT; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT3(
                                jacobians[i]);
                    jT3.setZero();
                }
            }
            return true;
        }

    }
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,3,1> measured_a;
    const spline_t & spline_; //share ptr to the SO3 Bspline
    const Euspline_t & euspline_; //share ptr to the Euclidean Bspline

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function
    size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the parameters passed to the cost function

    typename Euspline_t::SegmentConstIterator firstVertexItEu_; //time of the first EU control vertex parameters passed to the function
    size_t sensorParameterIndexEu_; // index of the first sensor parameter in the parameters passed to the cost function
};

} // namespace bsplines

#endif /* SO3_REL_MOTION_HPP */
