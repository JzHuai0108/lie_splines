#ifndef BSPLINES_CERES_PRIOR_FACTORS_H_
#define BSPLINES_CERES_PRIOR_FACTORS_H_

#include <ceres/dynamic_cost_function.h>

#include <bsplines/SO3BSpline.hpp>
#include <bsplines/EuclideanBSpline.hpp>

namespace bsplines {
namespace ceres {

/**
 * @brief A measurement of the bspline at a time.
*/
template <int ISplineOrder = Eigen::Dynamic,
          int ISplineDim = 3,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class RnSplinePrior : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  typedef ::ceres::CostFunction base_t;

  typedef bsplines::EuclideanBSpline<ISplineOrder, ISplineDim, TTimePolicy, TScalar>
      spline_t;
  typedef typename TTimePolicy::time_t time_t;
  typedef typename TTimePolicy::duration_t duration_t;
  virtual ~RnSplinePrior() {}

  RnSplinePrior(time_t measurementTime,
                const Eigen::Matrix<TScalar, ISplineDim, 1> &measured_pW,
                const Eigen::Matrix<TScalar, ISplineDim, 1> &sigma,
                const spline_t &spline)
      : measurementTime_(measurementTime), measured_pW_(measured_pW), 
        inv_sigma_(sigma.cwiseInverse()),
        spline_(spline) {}

  void setControlVertexRange(const std::pair<typename spline_t::SegmentConstIterator, 
      typename spline_t::SegmentConstIterator> &rangeT) {
    firstVertexIt_ = rangeT.first;
    usedControlPoints_ = std::distance(rangeT.first, rangeT.second);
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    auto result = spline_.clampTime(measurementTime_);
    auto clampedTime = result.first;
    auto evaluator = spline_.template getEvaluatorAt<1>(
        clampedTime, parameters, firstVertexIt_, usedControlPoints_);
    Eigen::Matrix<TScalar, ISplineDim, 1> p = evaluator.eval();

    Eigen::Map<Eigen::Matrix<TScalar, ISplineDim, 1>> res(residuals);
    res = (p - measured_pW_).cwiseProduct(inv_sigma_);

    if (jacobians) {
      int numControlVertices = usedControlPoints_;
      int firstRelevantIndex = std::distance(
          firstVertexIt_, evaluator.getFirstRelevantSegmentIterator());
      int i = 0;
      Eigen::Matrix<TScalar, ISplineDim, ISplineDim> sqrtInfo = inv_sigma_.asDiagonal();
      for (; i < firstRelevantIndex; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, ISplineDim, ISplineDim, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }

      Eigen::Matrix<TScalar, ISplineDim, ISplineDim * ISplineOrder> jacs;
      evaluator.evalJacobian(0, jacs);
      int k = 0;
      for (; i < firstRelevantIndex + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, ISplineDim, ISplineDim, Eigen::RowMajor>> j(
              jacobians[i]);
          j = sqrtInfo * jacs.template block<ISplineDim, ISplineDim>(0, ISplineDim * k);
        }
      }
      for (; i < numControlVertices; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, ISplineDim, ISplineDim, Eigen::RowMajor>> j(
              jacobians[i]);
          j.setZero();
        }
      }
    }
    return true;
  }

  template <class JScalar>
  bool operator()(JScalar const* const* parameters, JScalar *residuals) const {
    JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
    auto result = spline_.template clampTimeJet(mtime);
    JScalar clampedTime = result.first;

    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 0>(
        clampedTime, parameters, firstVertexIt_, usedControlPoints_);
    Eigen::Matrix<JScalar, ISplineDim, 1> p = evaluator.eval();
    Eigen::Map<Eigen::Matrix<JScalar, ISplineDim, 1>> res(residuals);
    res = (p - measured_pW_.template cast<JScalar>())
              .cwiseProduct(inv_sigma_.template cast<JScalar>());
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, ISplineDim, 1> measured_pW_;
  Eigen::Matrix<TScalar, ISplineDim, 1> inv_sigma_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator
      firstVertexIt_; // time of the first control vertex in the parameters
                      // passed to cost function
  size_t usedControlPoints_; // index of the first sensor parameter in the
                                // parameters passed to the cost function.
};

/**
 * @brief a measurement of the SO3 spline at a time.
 */
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy>
class SO3SplinePrior {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef double TScalar;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy, TScalar>
      spline_t;
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3SplinePrior() {}

  SO3SplinePrior(time_t measurementTime,
                const Eigen::Matrix<double, 4, 1> &meas,
                const Eigen::Matrix<double, 3, 1> &sigma,
                const spline_t &spline)
      : measurementTime_(measurementTime), meas_(meas), inv_sigma_(sigma.cwiseInverse()),
        spline_(spline) {}

  void setControlVertexRange(const std::pair<typename spline_t::SegmentConstIterator,
      typename spline_t::SegmentConstIterator> &rangeSO3) {
    firstVertexIt_ = rangeSO3.first;
    usedControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
  }

  template <typename JScalar>
  bool operator() (JScalar const *const *parameters, JScalar *residuals) const {
    JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
    auto result = spline_.template clampTimeJet(mtime);
    JScalar clampedTime = result.first;
    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 0>(
        clampedTime, parameters, firstVertexIt_, usedControlPoints_);
    Eigen::Matrix<JScalar, 4, 1> q = evaluator.eval();
    Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
    Eigen::Map<const Eigen::Quaternion<JScalar>> eq(q.data());
    Eigen::Matrix<JScalar, 4, 1> mq = meas_.template cast<JScalar>();
    Eigen::Map<const Eigen::Quaternion<JScalar>> em(mq.data());
    Eigen::AngleAxis<JScalar> aa(em.inverse() * eq);
    res = aa.angle() * aa.axis().cwiseProduct(inv_sigma_.template cast<JScalar>());
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 4, 1> meas_;
  Eigen::Matrix<TScalar, 3, 1> inv_sigma_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator
      firstVertexIt_; // time of the first control vertex in the parameters
                      // passed to cost function
  size_t usedControlPoints_; // index of the first sensor parameter in the
                                // parameters passed to the cost function.
};

}  // namespace ceres
}  // namespace bsplines

#endif