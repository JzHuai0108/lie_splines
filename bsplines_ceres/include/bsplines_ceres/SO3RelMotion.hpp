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
#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"
#include "bsplines/hamilton_quaternion.h"
#include "ceres/ceres.h"
#include <Eigen/Geometry>
#include <cstdlib>

namespace bsplines {

// if the size of parameter blocks and the size of the residual vector is known
// at the compile time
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
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class PositionPrior : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;

  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      spline_t;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~PositionPrior() {}

  PositionPrior(time_t measurementTime,
                const Eigen::Matrix<TScalar, 3, 1> &measured_pW,
                const spline_t &spline)
      : measurementTime_(measurementTime), measured_pW_(measured_pW),
        spline_(spline) {}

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
    auto evaluator = spline_.template getEvaluatorAt<1>(
        clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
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

  typename spline_t::SegmentConstIterator
      firstVertexIt_; // time of the first control vertex in the parameters
                      // passed to cost function
  size_t sensorParameterIndex_; // index of the first sensor parameter in the
                                // parameters passed to the cost function.
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class Reprojectionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

  // TODO(jhuai): the spline order is assumed to be 4 by the Reprojectionfactor.
  typedef ::ceres::CostFunction base_t;

  typedef bsplines::SO3BSpline<4, TTimePolicy> spline_t; // stands for matrix R
  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      Euspline_t; // stands for matrix T
  typedef typename TTimePolicy::time_t time_t;

  virtual ~Reprojectionfactor() {}

  Reprojectionfactor(time_t measurementTime,
                     const Eigen::Matrix<TScalar, 2, 1> &measured_z,
                     Eigen::Matrix<double, 8, 1> &intrinsics,
                     Eigen::Matrix<double, 3, 3> _R_CB,
                     Eigen::Matrix<double, 3, 1> _p_CB, const spline_t &spline,
                     const Euspline_t &euspline)
      : spline_(spline), euspline_(euspline), measurementTime_(measurementTime), measured_z_(measured_z),
        intrinsics(intrinsics), R_CB(_R_CB), p_CB(_p_CB) {}

  void setControlVertexRange(
      typename spline_t::SegmentConstIterator firstVertexIter,
      /*typename spline_t::SegmentConstIterator lastVertexIter,*/
      typename Euspline_t::SegmentConstIterator firstVertexIterEu
      /*typename Euspline_t::SegmentConstIterator lastVertexIterEu*/) {
    firstVertexItSO3_ = firstVertexIter;
    firstVertexItEu_ = firstVertexIterEu;
    sensorParameterIndexSO3_ = 4;
    sensorParameterIndexEu_ = 8;
    //这里需要说明的是对应的pararmeter
    //block中参数的存储方式，先是对应B样条阶数的R矩阵,然后是对应B样条阶数的T，跟着sensordelay
    //是整个重投影误差问题的X
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    typename TTimePolicy::duration_t timeDelay =
        parameters[sensorParameterIndexEu_][0];
    auto clampedTime = spline_.clampTime(measurementTime_ + timeDelay);
    auto evaluatorR = spline_.template getEvaluatorAt<2>(
        clampedTime, parameters, firstVertexItSO3_, sensorParameterIndexSO3_);
    auto evaluatorT = euspline_.template getEvaluatorAt<2>(
        clampedTime, parameters + sensorParameterIndexSO3_, firstVertexItEu_, 4);

    Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
      vectorX(parameters[sensorParameterIndexEu_+1]);

    typename spline_t::point_t q_WB = evaluatorR.evalGeneric();
    typename Euspline_t::point_t p_WB = evaluatorT.eval();

    Eigen::Matrix<TScalar, 3, 3> R_WB = hamilton::quat2r(q_WB);
    Eigen::Matrix<TScalar, 3, 3> R_BW = R_WB.transpose();
    Eigen::Matrix<TScalar, 3, 1> p_BX_W = vectorX - p_WB;
    Eigen::Matrix<TScalar, 3, 1> p = R_CB * R_BW * p_BX_W + p_CB;

    TScalar invz = 1.0 / p[2];
    TScalar xp = p[0] * invz;
    TScalar yp = p[1] * invz;
    TScalar r2 = xp * xp + yp * yp;

    const TScalar &l1 = intrinsics[2]; // k1
    const TScalar &l2 = intrinsics[3]; // k2
    // Compute final projected point position
    const TScalar &focal_x = intrinsics[0];
    const TScalar &focal_y = intrinsics[1];
    // std::cout<<"xp:"<<xp<<" "<<"yp:"<<yp<<std::endl;
    TScalar x_dis = xp * (1.0 + r2 * (l1 + l2 * r2)) +
                    2 * intrinsics[4] * xp * yp +
                    intrinsics[5] * (r2 + 2 * xp * xp);
    TScalar y_dis = yp * (1.0 + r2 * (l1 + l2 * r2)) +
                    2 * intrinsics[5] * xp * yp +
                    intrinsics[4] * (r2 + 2 * yp * yp);
    x_dis = focal_x * x_dis + intrinsics[6];
    y_dis = focal_y * y_dis + intrinsics[7];
    Eigen::Matrix<TScalar, 2, 1> predicted_z;
    predicted_z[0] = x_dis;
    predicted_z[1] = y_dis;
    Eigen::Map<Eigen::Matrix<TScalar, 2, 1>> res(residuals);
    res = predicted_z - measured_z_;
    if(abs(res[0]) > 1000 || abs(res[1]) > 1000){
        std::cout<<"error here!"<<std::endl;
        std::cout<<"res:"<< res[0] << "," << res[1] << std::endl;
    }
    //std::cout << "res:" << res << std::endl;

    Eigen::Matrix<TScalar, 2, 2> covariance;
    covariance(0, 0) = 4;
    covariance(0, 1) = 0;
    covariance(1, 0) = 0;
    covariance(1, 1) = 4;
    Eigen::Matrix<TScalar, 2, 2> information;
    information = covariance.inverse().eval();
    Eigen::LLT<Eigen::Matrix<TScalar, 2, 2>> lltofinformation(information);
    Eigen::Matrix<TScalar, 2, 2> squareRootinformation;
    squareRootinformation = lltofinformation.matrixL().transpose();
    res = squareRootinformation * res;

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
      Eigen::Matrix<TScalar,3,1> w = evaluatorR.evalAngularVelocityLocal();
      Eigen::Matrix<TScalar,3,3> winv = hamilton::skew(w);
      //雅可比矩阵的大小问题？在这里为什么是3，3*splineOrder？
      Eigen::Matrix<TScalar, 3, 3 * 4> jacs;

      // typename So3Spline::angular_jacobian_t J_spline;
      evaluatorR.evalJacobian(jacs);

      //在这里要计算链式求导的前半部分 公式是：r(p) * C(in)/R.z * (R)T *
      TScalar rp = 1 + intrinsics[2] * r2 + intrinsics[3] * r2 * r2;
      Eigen::Matrix<TScalar, 2, 3> Cin;
      Cin(0, 0) = invz;
      Cin(0, 1) = 0;
      Cin(0, 2) = -p[0] * invz * invz;
      Cin(1, 0) = 0;
      Cin(1, 1) = invz;
      Cin(1, 2) = -p[1] * invz * invz;
      Eigen::Matrix<TScalar, 3, 3> Xinv = hamilton::skew(p_BX_W);

      Eigen::Matrix<TScalar, 2, 2> r1;
      r1(0, 0) = focal_x;
      r1(0, 1) = 0;
      r1(1, 0) = 0;
      r1(1, 1) = focal_y;

      Eigen::Matrix<TScalar, 2, 2> r3;
      // TODO(jhuai): shangjia, correct this.
      int is_corrected = 1;
      r3(0, 0) = rp + 2 * intrinsics[2] * xp * xp + 4 * intrinsics[3] * xp * xp * xp * xp + 4 * xp * xp * yp * yp * is_corrected +
              2 * intrinsics[4] * yp + 6 * intrinsics[5] * xp;
      r3(0, 1) = 2 * intrinsics[2] * yp + 4 * intrinsics[3] * yp * yp * yp + 4 * xp * xp * yp * is_corrected + 2 * intrinsics[4] * xp + 2 * intrinsics[5] * yp;
      r3(1, 0) = 2 * intrinsics[2] * xp + 4 * intrinsics[3] * xp * xp * xp + 4 * xp * yp * yp * is_corrected + 2 * intrinsics[4] * xp + 2 * intrinsics[5] * yp;
      r3(1, 1) = rp + 2 * intrinsics[2] * yp * yp + 4 * intrinsics[3] * yp * yp * yp * yp + 4 * xp * xp * yp * yp * is_corrected +
              2 * intrinsics[4] * xp + 6 * intrinsics[5] * yp;

      // std::cout<<"error occur at 123!"<<std::endl;
      int k = 0;
      for (; i < firstRelevantIndexR + 4; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR2(
              jacobians[i]);

          Eigen::Matrix<TScalar, 2, 3> j = squareRootinformation * r1 * r3 * Cin * R_CB * R_BW * Xinv *
              jacs.template block<3, 3>(0, 3 * k);
          jR2.template leftCols<3>() = j;
          jR2.template col(3).setZero();
        }
      }
      for (; i < numControlVerticesR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR3(
              jacobians[i]);
          jR3.setZero();
        }
      }

      //然后计算T的
      int numControlVerticesT = sensorParameterIndexEu_;
      int firstRelevantIndexT = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      int current = i;
      for (i = current; i < firstRelevantIndexT + (int)sensorParameterIndexSO3_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT1(
              jacobians[i]);
          jT1.setZero();
        }
      }
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT;
      evaluatorT.evalJacobian(0, jacsT);
      Eigen::Matrix<TScalar, 3, 1> vel = evaluatorT.evalD(1);
      k = 0;
      for (; i < firstRelevantIndexT + current + (int)sensorParameterIndexSO3_; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT2(
              jacobians[i]);
          jT2 = squareRootinformation * r1 * r3 * Cin * R_CB * -R_BW *
                 jacsT.template block<3, 3>(0, 3 * k);
        }
      }
      for (; i < numControlVerticesT; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT3(
              jacobians[i]);
          jT3.setZero();
        }
      }

      //jacs for the timeDelay
      /*if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,1>> jTi(jacobians[i]);
          jTi = squareRootinformation * r1 * r3 * Cin * (R_CB * (R_WB * winv).transpose() * p_BX_W - R_CB * R_BW * vel);
      }*/

    }
    return true;
  }

  void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                               TScalar **jacobians) const {
    Evaluate(parameters, residuals, nullptr);
    const double initial_res_x = residuals[0];
    const double initial_res_y = residuals[1];
    const double eps = 1e-5;

    for (size_t i = 0; i < 4; i++) {
      Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jT(
          jacobians[i]);
      for (int k = 0; k < 3; k++) {
        Eigen::Vector4d qblock(parameters[i][0], parameters[i][1],
                               parameters[i][2], parameters[i][3]);
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Eigen::Matrix<TScalar, 4, 1> oldvalue;
        oldvalue(0) = parameters[i][0];
        oldvalue(1) = parameters[i][1];
        oldvalue(2) = parameters[i][2];
        oldvalue(3) = parameters[i][3];
        Eigen::Matrix<TScalar, 3, 1> epsvec(0, 0, 0);
        epsvec(k) = eps;
        // std::cout<<"qblock before:"<<qblock<<std::endl;
        qblock = hamilton::qplus(hamilton::axisAngle2quat(epsvec), qblock);
        // std::cout<<"qblock now:"<<qblock<<std::endl;
        parameters[i][0] = qblock(0);
        parameters[i][1] = qblock(1);
        parameters[i][2] = qblock(2);
        parameters[i][3] = qblock(3);
        Evaluate(parameters, residualplus.data(), nullptr);

        Eigen::Matrix<TScalar, 2, 1> temp;
        // std::cout<<"residualplus:"<<residualplus[0]<<"
        // "<<residualplus[1]<<std::endl;
        temp(0, 0) = (residualplus[0] - initial_res_x) / eps;
        temp(1, 0) = (residualplus[1] - initial_res_y) / eps;
        // std::cout<<"temp0:"<<temp(0,0)<<"temp1:"<<temp(1,0)<<std::endl;
        jT.col(k) = temp;
        parameters[i][0] = oldvalue(0);
        parameters[i][1] = oldvalue(1);
        parameters[i][2] = oldvalue(2);
        parameters[i][3] = oldvalue(3);
      }
    }
    for (size_t i = 4; i < 8; i++) {
      TScalar *block = parameters[i];
      Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT(
          jacobians[i]);
      for (size_t j = 0; j < 3; j++) {
        block[j] += eps;
        Eigen::Matrix<TScalar, 2, 1> residualplus;

        Evaluate(parameters, residualplus.data(), nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp(0, 0) = (residualplus[0] - initial_res_x) / eps;
        temp(1, 0) = (residualplus[1] - initial_res_y) / eps;
        jT.col(j) = temp;
        block[j] -= eps;
      }
    }
  }
  ::ceres::LossFunction *cauchyLossFunctionPtr_;

private:
  const spline_t &spline_;     // share ptr to the SO3 Bspline.
  const Euspline_t &euspline_; // share ptr to the Euclidean Bspline.

  time_t measurementTime_; // time of measurement in sensor clock
  Eigen::Matrix<TScalar, 2, 1> measured_z_;

  typename spline_t::SegmentConstIterator
      firstVertexItSO3_; // time of the first control vertex int he parameters
                         // passed to cost function
  size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the
                                   // parameters passed to the cost function.

  typename Euspline_t::SegmentConstIterator
      firstVertexItEu_; // time of the first EU control vertex parameters passed
                        // to cost function
  size_t sensorParameterIndexEu_; // index of the first sensor parameter in the
                                  // parameters passed to the cost function.

  Eigen::Matrix<TScalar, 8, 1>
      intrinsics; //纠正相机畸变的内参
                  //（fx,fy,k1,k2,p1,p2,cx,cy)我们用到的数据中是考虑了相机的径向和切向畸变的

  Eigen::Matrix<TScalar, 3, 3> R_CB; // body frame到相机坐标系的旋转矩阵
  Eigen::Matrix<TScalar, 3, 1> p_CB; // body frame到相机坐标系的平移矩阵
};

class RotationLocalParamization : public ::ceres::Manifold {
public:
  ~RotationLocalParamization() {}
  bool Plus(const double *x, const double *delta,
            double *x_plus_delta) const final {
    Eigen::Map<const Eigen::Matrix<double, 3, 1>> delta_(delta);
    Eigen::Vector4d R(x[0], x[1], x[2], x[3]);
    Eigen::Map<Eigen::Matrix<double, 4, 1>> Rplus(x_plus_delta);
    Rplus = hamilton::qplus(hamilton::axisAngle2quat(delta_), R);

    return true;
  }
  bool PlusJacobian(const double * /*x*/, double *jacobian) const final {
    Eigen::Map<Eigen::Matrix<double, 4, 3, Eigen::RowMajor>> Jp(jacobian);
    Jp.setIdentity();
    return true;
  }

  bool RightMultiplyByPlusJacobian(const double * /*x*/, const int num_rows,
                                   const double *ambient_matrix,
                                   double *tangent_matrix) const final {
    Eigen::Map<const Eigen::Matrix<double, -1, 4, Eigen::RowMajor>> am(ambient_matrix, num_rows, 4);
    Eigen::Map<Eigen::Matrix<double, -1, 3, Eigen::RowMajor>> tm(tangent_matrix, num_rows, 3);
    tm = am.leftCols<3>();
    return true;
  }

  bool Minus(const double* y, const double* x, double* y_minus_x) const final {
    Eigen::Map<const Eigen::Matrix<double, 4, 1>> ym(y);
    Eigen::Map<const Eigen::Matrix<double, 4, 1>> xm(x);
    Eigen::Map<Eigen::Matrix<double, 3, 1>> delta(y_minus_x);
    delta = hamilton::quat2AxisAngle(hamilton::qplus(ym, hamilton::quatInv(xm)));
    return true;
  }

  bool MinusJacobian(const double* /*x*/, double* jacobian) const final {
    Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> Jp(jacobian);
    Jp.setIdentity();
    return true;
  }

  int AmbientSize() const { return 4; }

  int TangentSize() const { return 3; }
};

} // namespace bsplines

#endif /* SO3_REL_MOTION_HPP */
