#ifndef BSPLINES_CERES_ROTATED_VEC3_PRIOR_H_
#define BSPLINES_CERES_ROTATED_VEC3_PRIOR_H_

#include <bsplines/SO3BSpline.hpp>
#include <ceres/dynamic_cost_function.h>

namespace bsplines {
namespace ceres {
/**
 * @brief a measurement on a rotated angular velocity, with time delay.
 */
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy>
class RotatedVec3Prior : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef double TScalar;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy, TScalar>
      spline_t;
  typedef ::ceres::CostFunction base_t;

  virtual ~RotatedVec3Prior() {}

  RotatedVec3Prior(time_t measurementTime,
                const Eigen::Matrix<double, 3, 1> &meas,
                const spline_t &spline)
      : measurementTime_(measurementTime), meas_(meas),
        spline_(spline) {}

  void setControlVertexRange(
      typename spline_t::SegmentConstIterator firstVertexIter,
      typename spline_t::SegmentConstIterator lastVertexIter) {
    firstVertexIt_ = firstVertexIter;
    sensorParameterIndex_ = std::distance(firstVertexIter, lastVertexIter) + 1;
  }

  bool Evaluate(double const *const *parameters, double *residuals,
                double **jacobians) const final {
    Eigen::Map<const Eigen::Quaterniond> q_AB(parameters[sensorParameterIndex_]);
    TScalar stime = parameters[sensorParameterIndex_ + 1][0];
    auto result = spline_.clampTime(measurementTime_ + TTimePolicy::getOne() * stime);
    auto clampedTime = result.first;
    bool validTime = result.second;
    auto evaluator = spline_.template getEvaluatorAt<2>(
        clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
    Eigen::Vector3d omegaB = evaluator.evalAngularVelocityLocal();
    Eigen::Map<Eigen::Vector3d> res(residuals);
    res = q_AB * omegaB - meas_;

    if (jacobians) {
      int numControlVertices = sensorParameterIndex_;
      int firstRelevantIndex = std::distance(
          firstVertexIt_, evaluator.getFirstRelevantSegmentIterator());
      int i = 0;
      for (; i < firstRelevantIndex; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      evaluator.evalAngularVelocityLocalJacobian(jacs);
      Eigen::Matrix<TScalar, 3, 3> R_AB = q_AB.toRotationMatrix(); 
      Eigen::Matrix<TScalar, 3, 1> angularAccel = evaluator.evalAngularAccelerationLocal();
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.topLeftCorner<3, 3>() = R_AB * jacs.template block<3, 3>(0, 3 * k);
          j.col(3).setZero();
        }
      }
      for (; i < numControlVertices; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> j(jacobians[i]);
        j.topLeftCorner<3, 3>() = hamilton::skew(R_AB * (-omegaB));
        j.col(3).setZero();
      }
      ++i;
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> j(jacobians[i]);
        if (validTime)
          j = R_AB * angularAccel;
        else
          j.setZero();
      }
    }
    return true;
  }

  template <typename JScalar>
  bool operator() (JScalar const *const *parameters, JScalar *residuals) const {
    Eigen::Map<const Eigen::Quaternion<JScalar>> q_AB(
        parameters[sensorParameterIndex_]);
    JScalar stime(parameters[sensorParameterIndex_ + 1][0]);
    JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
    auto result = spline_.template clampTimeJet(mtime + stime);
    JScalar clampedTime = result.first;
//    bool validTime = result.second;
    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 2>(
        clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
    Eigen::Matrix<JScalar, 3, 1> omegaB = evaluator.evalAngularVelocityLocal();
    Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
    res = q_AB * omegaB - meas_.template cast<JScalar>();
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 3, 1> meas_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator
      firstVertexIt_; // time of the first control vertex in the parameters
                      // passed to cost function
  size_t sensorParameterIndex_; // index of the first sensor parameter in the
                                // parameters passed to the cost function.
};

} // namespace ceres    
} // namespace bsplines

#endif
