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

// class for calculation of the kannala_brandt_camera4 distortion model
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

} // namespace bsplines

#endif /* SO3_REL_MOTION_HPP */
