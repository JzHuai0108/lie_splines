#ifndef DENSEPOSESFACTORS_H
#define DENSEPOSESFACTORS_H

//需要解决的问题是：输入经过优化的关键帧、以及Odometry输出的相邻帧观测、还有imu数据
//需要优化输入数据之间的依赖,包括PositionPriorFactor、RotationPriorFactor、RelativeMotionFactor、RelativePoseFactor、以及imu Factors等
//最终输出400HZ dense poses.

#include "bsplines/DiffManifoldBSpline.hpp"
#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"
#include "bsplines/hamilton_quaternion.h"
#include "ceres/ceres.h"
#include <Eigen/Geometry>
#include <cstdlib>

namespace bsplines{

//PositionPriorFactor 以关键帧的scan 的T作为观测，依赖tspline
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class PositionPriorfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;
  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      spline_t;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~PositionPriorfactor() {}

  PositionPriorfactor(time_t measurementTime,
                const Eigen::Matrix<TScalar, 3, 1> &measured_pW,
                const spline_t &splinet)
      : measurementTime_(measurementTime), measured_pW_(measured_pW),
        splinet_(splinet) {}

  void setControlVertexRange(
      typename spline_t::SegmentConstIterator firstVertexIterEu) {
      firstVertexItEu_ = firstVertexIterEu;
      sensorParameterIndexEu_ = 4;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluatorT = splinet_.template getEvaluatorAt<1>(
        measurementTime_, parameters,firstVertexItEu_,4);
    Eigen::Vector3d p = evaluatorT.eval();

    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = p - measured_pW_;

    if (jacobians) {
      int numControlVertices = sensorParameterIndexEu_;
      int firstRelevantIndex = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndex; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      evaluatorT.evalJacobian(0, jacs);
      Eigen::Matrix<TScalar, 3, 1> vel = evaluatorT.evalD(1);
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j = jacs.template block<3, 3>(0, 3 * k);
        }
      }
      for (; i < numControlVertices; ++i) {
        if (jacobians[i ]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
    }
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 3, 1> measured_pW_;
  const spline_t &splinet_; //share ptr to the Euclidean Bspline.

  typename spline_t::SegmentConstIterator
      firstVertexItEu_; // time of the first EU control vertex parameters passed
                        // to cost function
  size_t sensorParameterIndexEu_; // index of the first sensor parameter in the
                                  // parameters passed to the cost function.
};

//RotationPriorFactor 以关键帧的scan 的T作为观测，依赖tspline
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RotationPriorfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy>
      spline_r;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~RotationPriorfactor() {}

  RotationPriorfactor(time_t measurementTime,
                const Eigen::Quaternion<TScalar> &measured_qW,
                const spline_r &spliner)
      : measurementTime_(measurementTime), measured_qW_(measured_qW),
        spliner_(spliner) {}

  void setControlVertexRange(
      typename spline_r::SegmentConstIterator firstVertexIterSO3) {
      firstVertexItSO3_ = firstVertexIterSO3;
      sensorParameterIndexSO3_ = 4;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluatorR = spliner_.template getEvaluatorAt<1>(
        measurementTime_, parameters,firstVertexItSO3_,4);
    typename spline_r::point_t q = evaluatorR.evalGeneric();
    Eigen::Quaterniond qW(q);

    Eigen::AngleAxisd aa(qW.conjugate() * measured_qW_);

    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = aa.axis() * aa.angle();

    if (jacobians) {
      int numControlVertices = sensorParameterIndexSO3_;
      int firstRelevantIndex = std::distance(
          firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndex; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      evaluatorR.evalJacobian(jacs);
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
              jacobians[i]);
          Eigen::Matrix<TScalar,3,3> j;
          //LogDiffMat inverse of the left Jacobian of the Hamilton quaternion.
          //property 1. logDiffMat(vec) of Hamilton = logDiffMat(-vec) of JPL.
          //property 2. rightJacobianInvSO3(vec) = leftJacobianInvSO3(-vec).
          Eigen::Matrix<TScalar,3,1> vectemp = res;
          vectemp = -vectemp;
          Eigen::Matrix<TScalar,3,3> rightInvJ = hamilton::logDiffMat<TScalar>(vectemp);
          Eigen::Matrix<TScalar,3,3> R_measurement_inv = measured_qW_.conjugate().toRotationMatrix();
          j = -rightInvJ * R_measurement_inv * jacs.template block<3, 3>(0, 3 * k);
          jR.template leftCols<3>() = j;
          jR.template col(3).setZero();
        }
      }
      for (; i < numControlVertices; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
    }
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Quaternion<TScalar> measured_qW_;
  const spline_r &spliner_; //share ptr to the Euclidean Bspline.

  typename spline_r::SegmentConstIterator
      firstVertexItSO3_; // time of the first EU control vertex parameters passed
                        // to cost function
  size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the
                                  // parameters passed to the cost function.
};
//Relative Motion Factor 用于表达bias随时间的变化,用一个6维的bias spline表示accel bias, gyro bias
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativeMotionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;
  typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy, TScalar>
      spline_b;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~RelativeMotionfactor() {}

  RelativeMotionfactor(time_t measurementTimeCur,time_t measurementTimeNext,
                const Eigen::Matrix<TScalar, 6, 1> &measured_bias,
                const spline_b &splineb)
      : measurementTimeCur_(measurementTimeCur),measurementTimeNext_(measurementTimeNext),
        measured_bias_(measured_bias),
        splineb_(splineb) {}

  void setControlVertexRange(
      typename spline_b::SegmentConstIterator firstVertexIterCur,
      typename spline_b::SegmentConstIterator firstVertexIterNext,
      size_t sensorParameterIndex) {
      firstVertexItCur_ = firstVertexIterCur;
      firstVertexItNext_ = firstVertexIterNext;
      sensorParameterIndex_ = sensorParameterIndex;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluatorBCur = splineb_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters,firstVertexItCur_,ISplineOrder);
    auto evaluatorBNext = splineb_.template getEvaluatorAt<1>(
        measurementTimeNext_,parameters + sensorParameterIndex_, firstVertexItNext_, ISplineOrder);
    std::cout << "bias factor eval curr" << std::endl;
    std::cout << "meas time curr " << measurementTimeCur_ << " meas time next " << measurementTimeNext_
              << " sensor param index " << sensorParameterIndex_
              << " start " << splineb_.getMinTime() << " end " << splineb_.getMaxTime() << std::endl;
    std::cout << "range " << evaluatorBCur.getRange()->firstIndex()
              << " last " << evaluatorBCur.getRange()->lastIndex() << std::endl;
    Eigen::Matrix<TScalar,6,1> b_cur = evaluatorBCur.eval();
    std::cout << "bias factor eval next" << std::endl;
    Eigen::Matrix<TScalar,6,1> b_next = evaluatorBNext.eval();
    std::cout << "bias factor eval res" << std::endl;
    Eigen::Map<Eigen::Matrix<TScalar,6,1>> res(residuals);
    res = b_next - b_cur - measured_bias_;

    if (jacobians) {
      //首先计算 currenttime 的jac
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItCur_, evaluatorBCur.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndexCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 6, 6 * ISplineOrder> jacs;
      evaluatorBCur.evalJacobian(0, jacs);
      Eigen::Matrix<TScalar, 6, 1> vel = evaluatorBCur.evalD(1);
      int k = 0;
      for (; i < firstRelevantIndexCur + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 6, 6, Eigen::RowMajor>> j(
              jacobians[i]);
          j = -jacs.template block<6, 6>(0, 6 * k);
        }
      }
      for (; i < numControlVerticesCur; ++i) {
        if (jacobians[i ]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
      int currentEnd = i;

      // 然后计算nexttime 的 jac
      int numControlVerticesNext = ISplineOrder;
      int firstRelevantIndexNext = sensorParameterIndex_;
      i = firstRelevantIndexNext;
      k = 0;
      Eigen::Matrix<TScalar, 6, 6 * ISplineOrder> jacsNext;
      evaluatorBNext.evalJacobian(0, jacsNext);
      for (; i < currentEnd; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 6, 6, Eigen::RowMajor>> j(
              jacobians[i]);
          j += jacsNext.template block<6, 6>(0, 6 * k);
        }
      }
      for (; i < firstRelevantIndexNext + ISplineOrder; ++i, ++k){
         if (jacobians[i]) {
             Eigen::Map<Eigen::Matrix<TScalar, 6, 6, Eigen::RowMajor>> j_Next(
                                                jacobians[i]);
             j_Next = jacsNext.template block<6,6>(0, 6 * k);
         }
      }
    }
    return true;
  }

private:
  time_t measurementTimeCur_; // time of current measurement in sensor clock.
  time_t measurementTimeNext_; //time of next measurement relative to the current in sensor clock.
  Eigen::Matrix<TScalar, 6, 1> measured_bias_;
  const spline_b &splineb_; //share ptr to the Euclidean Bspline.

  typename spline_b::SegmentConstIterator
      firstVertexItCur_; // time of the first bias control vertex parameters passed
                        // to cost function at current time
  typename spline_b::SegmentConstIterator
      firstVertexItNext_; //time of the first bias control vertex parameters passed
                          // to cost function at next time relative to the current time
  size_t sensorParameterIndex_; // index of the first relavant control vertex index of the next time in the
                                  // parameters passed to the cost function.
};
// relativerotationfactor 用于描述scanposes之间的相对姿态变化
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativeRotationfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy>
      splineR;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~RelativeRotationfactor() {}

  RelativeRotationfactor(time_t measurementTimeCur,time_t measurementTimeNext,
                Eigen::Quaternion<TScalar> &measured_relrot,
                const splineR &spliner)
      : measurementTimeCur_(measurementTimeCur),measurementTimeNext_(measurementTimeNext),
        measured_relrot_(measured_relrot),
        spliner_(spliner) {}

  void setControlVertexRange(
      typename splineR::SegmentConstIterator firstVertexIterCur,
      typename splineR::SegmentConstIterator firstVertexIterNext,
      size_t sensorParameterIndex) {
      firstVertexItCur_ = firstVertexIterCur;
      firstVertexItNext_ = firstVertexIterNext;
      sensorParameterIndex_ = sensorParameterIndex;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluatorRCur = spliner_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters,firstVertexItCur_,ISplineOrder);
    auto evaluatorRNext = spliner_.template getEvaluatorAt<1>(
        measurementTimeNext_,parameters + sensorParameterIndex_, firstVertexItNext_, ISplineOrder);
    typename splineR::point_t qA = evaluatorRCur.evalGeneric();
    typename splineR::point_t qB = evaluatorRNext.evalGeneric();
    Eigen::Quaternion<TScalar> q_WA(qA);
    Eigen::Quaternion<TScalar> q_WB(qB);
    Eigen::AngleAxisd aa(q_WA.conjugate() * q_WB * measured_relrot_.conjugate());
    Eigen::Map<Eigen::Vector3d> res(residuals);
    res =aa.angle() * aa.axis();

    if (jacobians) {
      //首先计算 currenttime 的jac
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItCur_, evaluatorRCur.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndexCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      evaluatorRCur.evalJacobian(jacs);
      int k = 0;
      for (; i < firstRelevantIndexCur + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
                jacobians[i]);
            Eigen::Matrix<TScalar,3,3> j;
            //LogDiffMat inverse of the left Jacobian of the Hamilton quaternion.
            //property 1. logDiffMat(vec) of Hamilton = logDiffMat(-vec) of JPL.
            //property 2. rightJacobianInvSO3(vec) = leftJacobianInvSO3(-vec).
            Eigen::Matrix<TScalar,3,1> vectemp = res;
            vectemp = -vectemp;
            Eigen::Matrix<TScalar,3,3> rightInvJ = hamilton::logDiffMat<TScalar>(vectemp);
            Eigen::Matrix<TScalar,3,3> R_measurement = measured_relrot_.toRotationMatrix();
            Eigen::Matrix<TScalar,3,3> RB_inv = q_WB.conjugate().toRotationMatrix();
            j = -rightInvJ * R_measurement * RB_inv * jacs.template block<3, 3>(0, 3 * k);
            jR.template leftCols<3>() = j;
            jR.template col(3).setZero();
        }
      }
      for (; i < numControlVerticesCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
      int currentEnd = i;

      // 然后计算nexttime 的 jac
      int numControlVerticesNext = ISplineOrder;
      int firstRelevantIndexNext = sensorParameterIndex_;
      i = firstRelevantIndexNext;
      k = 0;
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsNext;
      evaluatorRNext.evalJacobian(jacsNext);
      for (; i < currentEnd; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          Eigen::Matrix<TScalar,3,3> j;
          //LogDiffMat inverse of the left Jacobian of the Hamilton quaternion.
          //property 1. logDiffMat(vec) of Hamilton = logDiffMat(-vec) of JPL.
          //property 2. rightJacobianInvSO3(vec) = leftJacobianInvSO3(-vec).
          Eigen::Matrix<TScalar,3,1> vectemp = res;
          vectemp = -vectemp;
          Eigen::Matrix<TScalar,3,3> rightInvJ = hamilton::logDiffMat<TScalar>(vectemp);
          Eigen::Matrix<TScalar,3,3> R_measurement = measured_relrot_.toRotationMatrix();
          Eigen::Matrix<TScalar,3,3> RB_inv = q_WB.conjugate().toRotationMatrix();
          j = rightInvJ * R_measurement * RB_inv * jacsNext.template block<3, 3>(0, 3 * k);
          jR1.template leftCols<3>() += j;
          jR1.template col(3).setZero();
        }
      }
      for (; i < firstRelevantIndexNext + ISplineOrder; ++i, ++k){
         if (jacobians[i]) {
             Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR2(
                                                jacobians[i]);
             Eigen::Matrix<TScalar,3,3> j;
             //LogDiffMat inverse of the left Jacobian of the Hamilton quaternion.
             //property 1. logDiffMat(vec) of Hamilton = logDiffMat(-vec) of JPL.
             //property 2. rightJacobianInvSO3(vec) = leftJacobianInvSO3(-vec).
             Eigen::Matrix<TScalar,3,1> vectemp = res;
             vectemp = -vectemp;
             Eigen::Matrix<TScalar,3,3> rightInvJ = hamilton::logDiffMat<TScalar>(vectemp);
             Eigen::Matrix<TScalar,3,3> R_measurement = measured_relrot_.toRotationMatrix();
             Eigen::Matrix<TScalar,3,3> RB_inv = q_WB.conjugate().toRotationMatrix();
             j = rightInvJ * R_measurement * RB_inv * jacsNext.template block<3, 3>(0, 3 * k);
             jR2.template leftCols<3>() = j;
             jR2.template col(3).setZero();
         }
      }
    }
    return true;
  }

private:
  time_t measurementTimeCur_; // time of current measurement in sensor clock.
  time_t measurementTimeNext_; //time of next measurement relative to the current in sensor clock.
  Eigen::Quaternion<TScalar> measured_relrot_;
  const splineR &spliner_; //share ptr to the Euclidean Bspline.

  typename splineR::SegmentConstIterator
      firstVertexItCur_; // time of the first bias control vertex parameters passed
                        // to cost function at current time
  typename splineR::SegmentConstIterator
      firstVertexItNext_; //time of the first bias control vertex parameters passed
                          // to cost function at next time relative to the current time
  size_t sensorParameterIndex_; // index of the first relavant control vertex index of the next time in the
                                  // parameters passed to the cost function.
};

// relativepositionfactor 用于描述scanposes之间的相对位置变化
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativePositionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy>
      splineR;
  typedef bsplines::EuclideanBSpline<ISplineOrder,3,TTimePolicy,TScalar>
      splineT;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~RelativePositionfactor() {}

  RelativePositionfactor(time_t measurementTimeCur,time_t measurementTimeNext,
                const Eigen::Matrix<TScalar,3,1> &measured_relpos,
                const splineR &spliner, const splineT &splinet)
      : measurementTimeCur_(measurementTimeCur),measurementTimeNext_(measurementTimeNext),
        measured_relpos_(measured_relpos),
        spliner_(spliner),splinet_(splinet) {}

  void setControlVertexRange(
      typename splineR::SegmentConstIterator firstVertexIterR,
      typename splineT::SegmentConstIterator firstVertexIterTCur,
      typename splineT::SegmentConstIterator firstVertexIterTNext,
      size_t sensorParameterIndex) {
      firstVertexItR_ = firstVertexIterR;
      firstVertexItTCur_ = firstVertexIterTCur;
      firstVertexItTNext_ = firstVertexIterTNext;
      sensorParameterIndex_ = sensorParameterIndex;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //这里得到evaluator的函数中参数parameters是如何其作用的呢？？？
    auto evaluatorR = spliner_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters,firstVertexItR_,ISplineOrder);
    auto evaluatorTCur = splinet_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters + ISplineOrder,firstVertexItTCur_,ISplineOrder);
    auto evaluatorTNext = splinet_.template getEvaluatorAt<1>(
        measurementTimeNext_,parameters + ISplineOrder + sensorParameterIndex_, firstVertexItTNext_, ISplineOrder);
    typename splineR::point_t qt = evaluatorR.evalGeneric();
    Eigen::Matrix<TScalar,3,3> Rt = hamilton::quat2r(qt);
    typename splineT::point_t pA = evaluatorTCur.eval();
    typename splineT::point_t pB = evaluatorTNext.eval();
    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = pB - pA - Rt * measured_relpos_;

    if (jacobians) {
      //首先计算 splineR的 jac
      int numControlVerticesR = ISplineOrder;
      int firstRelevantIndexR = std::distance(
          firstVertexItR_,evaluatorR.getFirstRelevantSegmentIterator());
      int i = 0;
      for(; i < firstRelevantIndexR; ++i){
          if(jacobians[i]){
              Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
                          jacobians[i]);
              j.setZero();
          }
      }
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsR;
      evaluatorR.evalJacobian(jacsR);
      int k = 0;
      for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
          if(jacobians[i]){
              Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
                          jacobians[i]);
              Eigen::Matrix<TScalar,3,3> j;
              Eigen::Matrix<TScalar,3,1> temp = Rt * measured_relpos_;
              Eigen::Matrix<TScalar, 3, 3> temp_inv = hamilton::skew(temp);
              j = temp_inv * jacsR.template block<3,3> (0, 3 * k);
              jR.template leftCols<3>() = j;
              jR.template col(3).setZero();
          }
      }
      for (; i < numControlVerticesR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          jR1.setZero();
        }
      }

      //然后计算 splineT 的 currenttime 的jac
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItTCur_, evaluatorTCur.getFirstRelevantSegmentIterator());
      int current = i;
      for (; i < current + firstRelevantIndexCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT1;
      evaluatorTCur.evalJacobian(0,jacsT1);
      k = 0;
      for (; i < current + firstRelevantIndexCur + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
            Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jT1(
                jacobians[i]);
            jT1 = -jacsT1.template block<3,3> (0, 3 * k);
        }
      }
      for (; i < current + firstRelevantIndexCur + numControlVerticesCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
      int currentEnd = i;

      // 然后计算nexttime 的 jac
      int numControlVerticesNext = ISplineOrder;
      int firstRelevantIndexNext = sensorParameterIndex_;
      i = firstRelevantIndexNext + current;
      k = 0;
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT2;
      evaluatorTNext.evalJacobian(0,jacsT2);
      for (; i < currentEnd; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jT2(
              jacobians[i]);
          jT2 += jacsT2.template block<3,3> (0, 3 * k);
        }
      }
      for (; i < firstRelevantIndexNext + current + ISplineOrder; ++i, ++k){
         if (jacobians[i]) {
             Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jT3(
                                                jacobians[i]);
             jT3 = jacsT2.template block<3,3> (0, 3 * k);
         }
      }
    }
    return true;
  }

private:
  time_t measurementTimeCur_; // time of current measurement in sensor clock.
  time_t measurementTimeNext_; //time of next measurement relative to the current in sensor clock.
  Eigen::Matrix<TScalar,3,1> measured_relpos_;
  const splineR &spliner_; //share ptr to the SO3 Bspline.
  const splineT &splinet_; //share ptr to the Euclidean BSpline.

  typename splineR::SegmentConstIterator
      firstVertexItR_;
  typename splineT::SegmentConstIterator
      firstVertexItTCur_; // time of the first bias control vertex parameters passed
                        // to cost function at current time
  typename splineT::SegmentConstIterator
      firstVertexItTNext_; //time of the first bias control vertex parameters passed
                          // to cost function at next time relative to the current time
  size_t sensorParameterIndex_; // index of the first relavant control vertex index of the next time in the
                                  // parameters passed to the cost function.
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class AccelFactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t; //stands for matrix R
    typedef bsplines::EuclideanBSpline<ISplineOrder,3,TTimePolicy,TScalar> Euspline_t; //stands for matrix T
    typedef bsplines::EuclideanBSpline<ISplineOrder,6,TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~AccelFactor(){}

    //构造函数
    AccelFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a, const spline_t &spline, const Euspline_t &euspline,
                const biaspline &bspline):
        measurementTime_(measurementTime),measured_a(measured_a), spline_(spline),euspline_(euspline),biaspline_(bspline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename Euspline_t::SegmentConstIterator firstVertexIterEu,
            typename biaspline::SegmentConstIterator firstVertexIterBias){
        firstVertexItSO3_ = firstVertexIter; firstVertexItEu_ = firstVertexIterEu;
        firstVertexItBias_ = firstVertexIterBias;
        sensorParameterIndexSO3_ = ISplineOrder;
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
        auto evaluatorR = spline_.template getEvaluatorAt<2>(measurementTime_,parameters,firstVertexItSO3_,ISplineOrder);
        auto evaluatorT = euspline_.template getEvaluatorAt<2>(measurementTime_,parameters+ISplineOrder,firstVertexItEu_,ISplineOrder);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(measurementTime_,parameters+2*ISplineOrder,firstVertexItBias_,ISplineOrder);
        //accbias = parameters[xx];
        //std::cout<<"enter evaluate!"<<std::endl;
        typename biaspline::point_t bias = evaluatorB.eval();
//        Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
//          accbias(parameters[sensorParameterIndexEu_]);
        Eigen::Matrix<TScalar,3,1> accbias;
        accbias[0] = bias[0]; accbias[1] = bias[1]; accbias[2] = bias[2];
        typename spline_t::point_t R = evaluatorR.eval();
        typename Euspline_t::point_t a = evaluatorT.evalD(2);
        //std::cout<<"a:"<<a<<std::endl;

        Eigen::Matrix<TScalar,3,1> a_wb(a[0],a[1],a[2]);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        constexpr double G_constant = 9.80665;
        Eigen::Matrix<TScalar,3,1> g(0,0,-G_constant);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - g) + accbias; // huai: a_wb - g; where are biases?
        //std::cout<<"R_WB.transpose():"<<R_WB.transpose()<<std::endl;
        //std::cout<<"predicted_a:"<<predicted_a<<std::endl;
        res = predicted_a - measured_a;
        //std::cout<<"measuer_a"<<measured_a<<std::endl;
        //std::cout<<"res="<<res<<std::endl;

        //计算R、T、bias的雅可比矩阵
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
                    Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - g;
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
            int numControlVerticesT = 2 * ISplineOrder;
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

            //然后计算bias spline的雅可比矩阵
            int currentb = i;
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            k = 0;
            for(; i < current + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(0,6*k);
                }
            }
            if (i!= 12) {
                std::cerr << "wrong i " << i << std::endl;
            }
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,3,1> measured_a;
    const spline_t & spline_; //share ptr to the SO3 Bspline
    const Euspline_t & euspline_; //share ptr to the Euclidean Bspline
    const biaspline & biaspline_; //share ptr to the bias spline

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function
    size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the parameters passed to the cost function

    typename Euspline_t::SegmentConstIterator firstVertexItEu_; //time of the first EU control vertex parameters passed to the function

    typename biaspline::SegmentConstIterator firstVertexItBias_; //time of the first bias control vertex parameters passed to the function
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class GyroFactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t; //stands for matrix R
    typedef bsplines::EuclideanBSpline<ISplineOrder,6,TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~GyroFactor(){}

    //构造函数
    GyroFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w, const spline_t &spline,
               const biaspline &splineb):
        measurementTime_(measurementTime),measured_w(measured_w), spline_(spline),biaspline_(splineb){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename biaspline::SegmentConstIterator firstVertexIterB){
        firstVertexItSO3_ = firstVertexIter;
        firstVertexItBias_ = firstVertexIterB;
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
        auto evaluatorR = spline_.template getEvaluatorAt<2>(measurementTime_,parameters,firstVertexItSO3_,ISplineOrder);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(measurementTime_,parameters+ISplineOrder,firstVertexItBias_,ISplineOrder);
        typename biaspline::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> gyro_bias;
        gyro_bias[0] = bias[3]; gyro_bias[1] = bias[4]; gyro_bias[2] = bias[5];
        Eigen::Matrix<TScalar,3,1> w_world= evaluatorR.evalAngularVelocityLocal();
        typename spline_t::point_t R = evaluatorR.eval();
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();
        Eigen::Matrix<TScalar,3,1> w_body = R_WB.transpose()*w_world;

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + gyro_bias;
        //std::cout<<"predicted_w:"<<predicted_w<<std::endl;
        //std::cout<<"measured_w:"<<measured_w<<std::endl;
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w;
        //std::cout<<"gyro_res:"<<res<<std::endl;
        if(jacobians){
            int i = 0;
            int numControlVerticesR = ISplineOrder;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*4> jacsOmega;
            Eigen::Matrix<TScalar,3,3*4> jacs;
            evaluatorR.evalJacobian(jacs);
            evaluatorR.evalAngularVelocityLocalJacobian(jacsOmega);
            int k = 0;
            for(; i < firstRelevantIndexR + 4; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    Eigen::Matrix<TScalar,3,1> gyro_tmp = w_world;
                    Eigen::Matrix3d ginv(3,3);
                    ginv(0,0) = 0; ginv(0,1) = (-1) * gyro_tmp[2]; ginv(0,2) = gyro_tmp[1];
                    ginv(1,0) = gyro_tmp[2]; ginv(1,1) = 0; ginv(1,2) = (-1) * gyro_tmp[0];
                    ginv(2,0) = (-1) * gyro_tmp[1]; ginv(2,1) = gyro_tmp[0]; ginv(2,2) = 0;
                    Eigen::Matrix<TScalar,3,3> tmp = R_WB.transpose()*ginv;
                    Eigen::Matrix<TScalar,3,3> j1;
                    j1 = tmp * jacs.template block<3,3>(0,3*k);
                    Eigen::Matrix<TScalar,3,3> j2;
                    j2 = R_WB.transpose() * jacsOmega.template block<3,3>(0,3*k);
                    Eigen::Matrix<TScalar,3,4> I;
                    I(0,0) = 1; I(0,1) = 0; I(0,2) = 0; I(0,3) = 0;
                    I(1,0) = 0; I(1,1) = 1; I(1,2) = 0; I(1,3) = 0;
                    I(2,0) = 0; I(2,1) = 0; I(2,2) = 1; I(2,3) = 0;
                    jR2 = (j1+j2) * I;
                }
            }
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            // then calculate the biasplien Jac
            int current = i;
            k = 0;
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            for(; i < current + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(3,6*k);
                }
            }
            if (i!= 8) {
                std::cerr << "wrong i in gyrofactor " << i << std::endl;
            }
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,3,1> measured_w;
    const spline_t & spline_; //share ptr to the SO3 Bspline
    const biaspline & biaspline_; //share ptr to the biaspline

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function
    typename biaspline::SegmentConstIterator firstVertexItBias_; //time of the first control vertex in the paramters passed to the cost function

};

} // namespace bsplines
#endif // DENSEPOSESFACTORS_H
