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
  typedef typename TTimePolicy::duration_t duration_t;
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
    TScalar stime = parameters[sensorParameterIndex_][0];
    auto clampedTime = spline_.clampTime(measurementTime_ + TTimePolicy::getOne() * stime);
    auto evaluator = spline_.template getEvaluatorAt<2>(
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

  template <class JScalar>
  bool operator()(JScalar const* const* parameters, JScalar *residuals) const {
    // In order to use jet-based autodiff from ceres solver, we have to make the time offset type a template parameter.
    // As a result, we have to make the time operations, indexing all templated based on this template parameter.
    // We have to convert the original time format e.g., NSecs to JScalar, for evaluation.
    // Since EvaluatorJet is metadata and the raw data is already in JScalar, there is no need to cast the control point data in the spline.
    JScalar stime = parameters[sensorParameterIndex_][0];
    // clampTime has to be templated in time type.
    // JScalar clampedTime = spline_.template clampTime<JScalar>(JScalar(measurementTime_) + JScalar(TTimePolicy::getOne()) * stime);

    // First implement a small version of the EvaluatorJet class to accomplish preliminary functions of the Evaluator
    // to test the feasibility of this approach.
    // auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 2>(
    //     clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
    // Eigen::Matrix<JScalar, 3, 1> p = evaluator.eval();
    Eigen::Matrix<JScalar, 3, 1> p = Eigen::Matrix<JScalar, 3, 1>::Zero();
    Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
    res = p - measured_pW_.template cast<JScalar>();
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
