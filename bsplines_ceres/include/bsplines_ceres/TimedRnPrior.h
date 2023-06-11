#ifndef BSPLINES_CERES_TIMED_RN_PRIOR_H_
#define BSPLINES_CERES_TIMED_RN_PRIOR_H_

#include <bsplines/DiffManifoldBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <ceres/dynamic_cost_function.h>

namespace ceres {
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class TimedRnPrior : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;

  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      spline_t;
  typedef typename TTimePolicy::time_t time_t;
  typedef typename TTimePolicy::duration_t duration_t;
  virtual ~TimedRnPrior() {}

  TimedRnPrior(time_t measurementTime,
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
    auto result = spline_.clampTime(measurementTime_ + TTimePolicy::getOne() * stime);
    auto clampedTime = result.first;
    bool validTime = result.second;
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
        if (validTime)
          j = vel;
        else
          j.setZero();
      }
    }
    return true;
  }

  template <class JScalar>
  bool operator()(JScalar const* const* parameters, JScalar *residuals) const {
    JScalar stime(parameters[sensorParameterIndex_][0]);
    JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
    auto result = spline_.template clampTimeJet(mtime + stime);
    JScalar clampedTime = result.first;

    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 2>(
        clampedTime, parameters, firstVertexIt_, sensorParameterIndex_);
    Eigen::Matrix<JScalar, 3, 1> p = evaluator.eval();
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
} // namespace ceres

#endif