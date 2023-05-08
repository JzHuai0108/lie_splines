/**
 * @file   DensePosesFactors.hpp
 * @author ShangJia Liu
 * @date   April 3 2023
 *
 * @brief  The DensePose factors ceres solver error term based on SO3 b splines.
 *
 *
 */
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

template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class PositionPriorfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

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
      numPositionControlVertices_ = splinet_.getSplineOrder();
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto evaluatorT = splinet_.template getEvaluatorAt<1>(
        measurementTime_, parameters,firstVertexItEu_, numPositionControlVertices_);
    Eigen::Vector3d p = evaluatorT.eval();

    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = p - measured_pW_;

    if (jacobians) {
      int numControlVertices = numPositionControlVertices_;
      int firstRelevantIndex = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndex, 0, "First parameter should be used when time offset is not considered!");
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
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j = jacs.template block<3, 3>(0, 3 * k);
        }
      }
      SM_ASSERT_EQ(std::runtime_error, i, numControlVertices, "Last parameter should also be used when time offset is not considered!");
      for (; i < numControlVertices; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
    }
    return true;
  }

private:
  time_t measurementTime_;
  Eigen::Matrix<TScalar, 3, 1> measured_pW_;
  const spline_t &splinet_;

  typename spline_t::SegmentConstIterator
      firstVertexItEu_; // the first relevant control point corresponding to the the first parameter block passed
                        // to cost function
  size_t numPositionControlVertices_;
};

template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RotationPriorfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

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
      numRotationControlPoints_ = ISplineOrder;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto evaluatorR = spliner_.template getEvaluatorAt<1>(
        measurementTime_, parameters,firstVertexItSO3_, numRotationControlPoints_);
    typename spline_r::point_t q = evaluatorR.evalGeneric();
    Eigen::Quaterniond qW(q);

    Eigen::AngleAxisd aa(qW.conjugate() * measured_qW_);

    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = aa.axis() * aa.angle();

    if (jacobians) {
      int numControlVertices = numRotationControlPoints_;
      int firstRelevantIndex = std::distance(
          firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndex, 0, "First parameter should be used when time offset is not considered!");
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
      Eigen::Matrix<TScalar,3,1> vectemp = res;
      vectemp = -vectemp;
      Eigen::Matrix<TScalar,3,3> rightInvJ = hamilton::logDiffMat<TScalar>(vectemp);
      Eigen::Matrix<TScalar,3,3> R_measurement_inv = measured_qW_.conjugate().toRotationMatrix();
      Eigen::Matrix<TScalar, 3, 3> preMatrix = -rightInvJ * R_measurement_inv;
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
              jacobians[i]);
          Eigen::Matrix<TScalar,3,3> j = preMatrix * jacs.template block<3, 3>(0, 3 * k);
          jR.template leftCols<3>() = j;
          jR.template col(3).setZero();
        }
      }
      SM_ASSERT_EQ(std::runtime_error, i, numControlVertices, "Last parameter should also be used when time offset is not considered!");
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
  time_t measurementTime_;
  Eigen::Quaternion<TScalar> measured_qW_;
  const spline_r &spliner_;

  typename spline_r::SegmentConstIterator
      firstVertexItSO3_;
  size_t numRotationControlPoints_;
};

//Relative Motion Factor 用于表达bias随时间的变化,用一个6维的bias spline表示accel bias, gyro bias
template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativeMotionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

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
      size_t paramIndexNext, size_t id, size_t totalBlocks) {
      firstVertexItCur_ = firstVertexIterCur;
      firstVertexItNext_ = firstVertexIterNext;
      paramIndexNext_ = paramIndexNext;
      id_ = id;
      totalParamBlocks_ = totalBlocks;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto evaluatorBCur = splineb_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters, firstVertexItCur_, ISplineOrder);
    auto evaluatorBNext = splineb_.template getEvaluatorAt<1>(
        measurementTimeNext_, parameters + paramIndexNext_, firstVertexItNext_, ISplineOrder);

    Eigen::Matrix<TScalar,6,1> b_cur = evaluatorBCur.eval();
    Eigen::Matrix<TScalar,6,1> b_next = evaluatorBNext.eval();

    Eigen::Map<Eigen::Matrix<TScalar,6,1>> res(residuals);
    res = b_next - b_cur - measured_bias_;

    if (jacobians) {
      // currenttime jacs
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItCur_, evaluatorBCur.getFirstRelevantSegmentIterator());
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexCur, 0, "First parameter should be used when time offset is not considered!");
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
      int k = 0;
      for (; i < firstRelevantIndexCur + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 6, 6, Eigen::RowMajor>> j(
              jacobians[i]);
          j = -jacs.template block<6, 6>(0, 6 * k);
        }
      }
      SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesCur,
                   "Last parameter should also be used when time offset is not considered!");
      for (; i < numControlVerticesCur; ++i) {
        if (jacobians[i ]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      // nexttime jacs
      int currentEnd = i;
      int firstRelevantIndexNext = paramIndexNext_;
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
      SM_ASSERT_EQ(std::runtime_error, i, (int)totalParamBlocks_, "Inconsistent number of blocks!");
    }
    return true;
  }

private:
  time_t measurementTimeCur_;
  time_t measurementTimeNext_;
  Eigen::Matrix<TScalar, 6, 1> measured_bias_;
  const spline_b &splineb_;
  typename spline_b::SegmentConstIterator
      firstVertexItCur_;
  typename spline_b::SegmentConstIterator
      firstVertexItNext_;
  size_t paramIndexNext_;
  size_t id_;
  size_t totalParamBlocks_;
};

template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativeRotationfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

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
      size_t sensorParameterIndex, size_t id, size_t totalBlocks) {
      firstVertexItCur_ = firstVertexIterCur;
      firstVertexItNext_ = firstVertexIterNext;
      paramIndexNext_ = sensorParameterIndex;
      id_ = id;
      totalParamBlocks_ = totalBlocks;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto evaluatorRCur = spliner_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters,firstVertexItCur_,ISplineOrder);
    auto evaluatorRNext = spliner_.template getEvaluatorAt<1>(
        measurementTimeNext_,parameters + paramIndexNext_, firstVertexItNext_, ISplineOrder);
    typename splineR::point_t qA = evaluatorRCur.evalGeneric();
    typename splineR::point_t qB = evaluatorRNext.evalGeneric();
    Eigen::Quaternion<TScalar> q_WA(qA);
    Eigen::Quaternion<TScalar> q_WB(qB);
    Eigen::AngleAxisd aa(q_WA.conjugate() * q_WB * measured_relrot_.conjugate());
    Eigen::Map<Eigen::Vector3d> res(residuals);
    res =aa.angle() * aa.axis();

    if (jacobians) {
      // currenttime jac
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItCur_, evaluatorRCur.getFirstRelevantSegmentIterator());
      int i = 0;
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexCur, 0, "First parameter should be used when time offset is not considered!");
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
      SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesCur,
                   "Last parameter should also be used when time offset is not considered!");
      for (; i < numControlVerticesCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      // nexttime jacs
      int currentEnd = i;
      int firstRelevantIndexNext = paramIndexNext_;
      i = firstRelevantIndexNext;
      k = 0;
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsNext;
      evaluatorRNext.evalJacobian(jacsNext);
      for (; i < currentEnd; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          Eigen::Matrix<TScalar,3,3> j;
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
      SM_ASSERT_EQ(std::runtime_error, i, (int)totalParamBlocks_, "Inconsistent number parameter blocks!");
    }
    return true;
  }

private:
  time_t measurementTimeCur_;
  time_t measurementTimeNext_;
  Eigen::Quaternion<TScalar> measured_relrot_;
  const splineR &spliner_;

  typename splineR::SegmentConstIterator
      firstVertexItCur_;
  typename splineR::SegmentConstIterator
      firstVertexItNext_;
  size_t paramIndexNext_;
  size_t id_;
  size_t totalParamBlocks_;
};

template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RelativePositionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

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
      size_t nextTranslationParamIndex, size_t id, size_t totalBlocks) {
      firstVertexItR_ = firstVertexIterR;
      firstVertexItTCur_ = firstVertexIterTCur;
      firstVertexItTNext_ = firstVertexIterTNext;
      paramIndexNext_ = nextTranslationParamIndex;
      id_ = id;
      totalParamBlocks_ = totalBlocks;
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto evaluatorR = spliner_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters,firstVertexItR_,ISplineOrder);
    auto evaluatorTCur = splinet_.template getEvaluatorAt<1>(
        measurementTimeCur_, parameters + ISplineOrder,firstVertexItTCur_,ISplineOrder);
    auto evaluatorTNext = splinet_.template getEvaluatorAt<1>(
        measurementTimeNext_,parameters + ISplineOrder + paramIndexNext_, firstVertexItTNext_, ISplineOrder);
    typename splineR::point_t q = evaluatorR.evalGeneric();
    Eigen::Matrix<TScalar,3,3> R_WB = hamilton::quat2r(q);
    typename splineT::point_t pA = evaluatorTCur.eval();
    typename splineT::point_t pB = evaluatorTNext.eval();
    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = pB - pA - R_WB.transpose() * measured_relpos_;
    if (jacobians) {
      // splineR jacs
      int numControlVerticesR = ISplineOrder;
      int firstRelevantIndexR = std::distance(
          firstVertexItR_,evaluatorR.getFirstRelevantSegmentIterator());
      int i = 0;
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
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
              Eigen::Matrix<TScalar,3,1> temp = R_WB.transpose() * measured_relpos_;
              Eigen::Matrix<TScalar, 3, 3> temp_inv = hamilton::skew(temp);
              j = temp_inv * jacsR.template block<3,3> (0, 3 * k);
              jR.template leftCols<3>() = j;
              jR.template col(3).setZero();
          }
      }
      SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesR,
                   "Last parameter should also be used when time offset is not considered!");
      for (; i < numControlVerticesR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          jR1.setZero();
        }
      }

      // splineT currenttime jacs
      int numControlVerticesCur = ISplineOrder;
      int firstRelevantIndexCur = std::distance(
          firstVertexItTCur_, evaluatorTCur.getFirstRelevantSegmentIterator());
      int current = i;
      SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexCur, 0, "First parameter should be used when time offset is not considered!");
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
      SM_ASSERT_EQ(std::runtime_error, i, current + firstRelevantIndexCur + numControlVerticesCur,
                   "Last parameter should also be used when time offset is not considered!");
      for (; i < current + firstRelevantIndexCur + numControlVerticesCur; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      // splineT nexttime jacs
      int currentEnd = i;
      int firstRelevantIndexNext = paramIndexNext_;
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
      SM_ASSERT_EQ(std::runtime_error, i, (int)totalParamBlocks_, "Inconsistent number parameter blocks!");
    }
    return true;
  }

private:
  time_t measurementTimeCur_;
  time_t measurementTimeNext_;
  Eigen::Matrix<TScalar,3,1> measured_relpos_;
  const splineR &spliner_;
  const splineT &splinet_;

  typename splineR::SegmentConstIterator
      firstVertexItR_;
  typename splineT::SegmentConstIterator
      firstVertexItTCur_;
  typename splineT::SegmentConstIterator
      firstVertexItTNext_;
  size_t paramIndexNext_;
  size_t id_;
  size_t totalParamBlocks_;
};

template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class AccelFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy,TScalar> Euspline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~AccelFactor(){}

    AccelFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a, const spline_t &spline, const Euspline_t &euspline,
                const biaspline &bspline):
        measurementTime_(measurementTime),measured_a(measured_a), spline_(spline),euspline_(euspline),biaspline_(bspline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename Euspline_t::SegmentConstIterator firstVertexIterEu,
            typename biaspline::SegmentConstIterator firstVertexIterBias,
        size_t id, size_t totalBlocks){
        firstVertexItSO3_ = firstVertexIter; firstVertexItEu_ = firstVertexIterEu;
        firstVertexItBias_ = firstVertexIterBias;
        numRotationControlPoints_ = ISplineOrder;
        numTranslationControlPoints_ = ISplineOrder;
        id_ = id;
        totalParamBlocks_ = totalBlocks;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout:
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final {
        auto evaluatorR = spline_.template getEvaluatorAt<2>(measurementTime_,parameters,firstVertexItSO3_,ISplineOrder);
        auto evaluatorT = euspline_.template getEvaluatorAt<2>(measurementTime_,parameters+ISplineOrder,firstVertexItEu_,ISplineOrder);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(measurementTime_,parameters+2*ISplineOrder,firstVertexItBias_,ISplineOrder);
        typename biaspline::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> accbias = bias.template head<3>();
        typename spline_t::point_t R = evaluatorR.eval();
        typename Euspline_t::point_t a_wb = evaluatorT.evalD(2);

        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        Eigen::Matrix<TScalar,3,1> gw(-0.200441, -0.043733, 9.806854);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - gw) + accbias;
        res = predicted_a - measured_a;
//        std::cout<<"predicted_a:"<<predicted_a.transpose() << " measured_a:"<<measured_a.transpose() <<std::endl;
        if(jacobians){
            // rotation
            int i = 0;
            int numControlVerticesR = numRotationControlPoints_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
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
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - gw;
                    Eigen::Matrix3d ainv = sm::kinematics::crossMx(acc_tmp);
                    Eigen::Matrix<TScalar,3,3> tmp = R_WB.transpose()*ainv;
                    Eigen::Matrix<TScalar,3,3> j = tmp * jacs.template block<3,3>(0,3*k);
                    jR2.template leftCols<3>() = j;
                    jR2.template rightCols<1>().setZero();
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesR, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            // translation
            int firstRelevantIndexT = std::distance(
                        firstVertexItEu_,evaluatorT.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexT, 0, "First parameter should be used when time offset is not considered!");

            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT1(
                                jacobians[i]);
                    jT1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsT;
            evaluatorT.evalJacobian(2, jacsT);
            k = 0;
            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_ + ISplineOrder; ++i,++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT2(
                                jacobians[i]);
                    jT2 = R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, (int)(numRotationControlPoints_ + numTranslationControlPoints_),
                         "Last parameter should also be used when time offset is not considered!");
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_); ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT3(
                                jacobians[i]);
                    jT3.setZero();
                }
            }

            // bias
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            k = 0;
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_ + ISplineOrder); ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(0,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 3, "Inconsistent number of parameters!");
        }
        return true;
    }

private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_a;
    const spline_t & spline_;
    const Euspline_t & euspline_;
    const biaspline & biaspline_;

    typename spline_t::SegmentConstIterator firstVertexItSO3_;
    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;

    typename Euspline_t::SegmentConstIterator firstVertexItEu_;
    typename biaspline::SegmentConstIterator firstVertexItBias_;
    size_t id_;
    size_t totalParamBlocks_;
};


template <int ISplineOrder,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class GyroFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder,6,TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~GyroFactor(){}

    GyroFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w, const spline_t &spline,
               const biaspline &splineb):
        measurementTime_(measurementTime),measured_w(measured_w), spline_(spline),biaspline_(splineb){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename biaspline::SegmentConstIterator firstVertexIterB,
        size_t id, size_t totalBlocks){
        firstVertexItSO3_ = firstVertexIter;
        firstVertexItBias_ = firstVertexIterB;
        numRotationControlPoints_ = ISplineOrder;
        id_ = id;
        totalParamBlocks_ = totalBlocks;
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
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(measurementTime_,parameters+numRotationControlPoints_,firstVertexItBias_,ISplineOrder);
        typename biaspline::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + bias.template tail<3>();
//        std::cout<<"predicted_w:"<<predicted_w.transpose() << " measured_w:"<<measured_w.transpose() <<std::endl;
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w;
        if(jacobians){
            int i = 0;
            int numControlVerticesR = ISplineOrder;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsOmega;
            evaluatorR.evalAngularVelocityLocalJacobian(jacsOmega);
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    jR2.template leftCols<3>() = jacsOmega.template block<3,3>(0,3*k);
                    jR2.template rightCols<1>().setZero();
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }
            // calculate the biasplien Jac
            int current = i;
            k = 0;
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            for(; i < current + ISplineOrder; ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(3,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 2, "wrong i in gyrofactor ");
        }
        return true;
    }

private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_w;
    const spline_t & spline_;
    const biaspline & biaspline_;

    size_t numRotationControlPoints_;
    typename spline_t::SegmentConstIterator firstVertexItSO3_;
    typename biaspline::SegmentConstIterator firstVertexItBias_;
    size_t id_;
    size_t totalParamBlocks_;
};

} // namespace bsplines
#endif // DENSEPOSESFACTORS_H
