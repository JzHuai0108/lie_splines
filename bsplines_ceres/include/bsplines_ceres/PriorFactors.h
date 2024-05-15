#ifndef BSPLINES_CERES_PRIOR_FACTORS_H_
#define BSPLINES_CERES_PRIOR_FACTORS_H_

#include <ceres/dynamic_cost_function.h>
#include <ceres/manifold.h>
#include <ceres/sized_cost_function.h>

#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SO3BSpline.hpp>

namespace bsplines {
namespace ceres {

/**
 * @brief A measurement of the R^n bspline at a time.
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

  // the first control vertex in the parameters passed to cost function
  typename spline_t::SegmentConstIterator firstVertexIt_;
  size_t usedControlPoints_;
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

  typename spline_t::SegmentConstIterator firstVertexIt_;
  size_t usedControlPoints_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy>
class SO3SplineLocalVelocityPrior {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef double TScalar;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy, TScalar>
      spline_t;
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3SplineLocalVelocityPrior() {}

  SO3SplineLocalVelocityPrior(time_t measurementTime,
                const Eigen::Matrix<double, 3, 1> &meas,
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
    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 1>(
        clampedTime, parameters, firstVertexIt_, usedControlPoints_);
    Eigen::Matrix<JScalar, 3, 1> omegaB = evaluator.evalAngularVelocityLocal();
    Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
    Eigen::Matrix<JScalar, 3, 1> meas = meas_.template cast<JScalar>();
    res = (omegaB - meas).cwiseProduct(inv_sigma_.template cast<JScalar>());
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 3, 1> meas_;
  Eigen::Matrix<TScalar, 3, 1> inv_sigma_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator firstVertexIt_;
  size_t usedControlPoints_;
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy>
class SO3SplineLocalAccelerationPrior {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef double TScalar;
  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy, TScalar>
      spline_t;
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3SplineLocalAccelerationPrior() {}

  SO3SplineLocalAccelerationPrior(time_t measurementTime,
                const Eigen::Matrix<double, 3, 1> &meas,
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
    auto evaluator = spline_.template getEvaluatorJetAt<JScalar, 2>(
        clampedTime, parameters, firstVertexIt_, usedControlPoints_);
    Eigen::Matrix<JScalar, 3, 1> domegaB = evaluator.evalAngularAccelerationLocal();
    Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
    Eigen::Matrix<JScalar, 3, 1> meas = meas_.template cast<JScalar>();
    res = (domegaB - meas).cwiseProduct(inv_sigma_.template cast<JScalar>());
    return true;
  }

private:
  time_t measurementTime_; // time of measurement in sensor clock.
  Eigen::Matrix<TScalar, 3, 1> meas_;
  Eigen::Matrix<TScalar, 3, 1> inv_sigma_;
  const spline_t &spline_; // shared ptr to the SO3 Bspline.

  typename spline_t::SegmentConstIterator firstVertexIt_;
  size_t usedControlPoints_;
};

/**
 * @brief A measurement of a rotation state variable.
 */
class SO3Prior : public ::ceres::SizedCostFunction<3, 4> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3Prior() {}

  SO3Prior(const Eigen::Quaterniond &meas,
           const Eigen::Matrix<double, 3, 1> &sigma, ::ceres::Manifold *rotationManifold)
      : meas_(meas), inv_sigma_(sigma.cwiseInverse()), rotation_manifold_(rotationManifold) {}

  virtual bool Evaluate(double const *const *parameters, double *residuals,
                        double **jacobians) const {    
    Eigen::Map<const Eigen::Quaternion<double>> eq(parameters[0]);
    Eigen::Map<const Eigen::Quaternion<double>> em(meas_.coeffs().data());
    Eigen::AngleAxis<double> aa(em.inverse() * eq);
    Eigen::Vector3d logdq = aa.angle() * aa.axis();
    Eigen::Map<Eigen::Matrix<double, 3, 1>> res(residuals);
    res = logdq.cwiseProduct(inv_sigma_);
    if (jacobians) {
      Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> j(jacobians[0]);
      // jac = J_r^{-1}(R_m^{-1} * R) * R^T * minusJac(R);
      Eigen::Matrix<double, 3, 3> invJr = hamilton::logDiffMat(-logdq);
      Eigen::Matrix<double, 3, 4, Eigen::RowMajor> minusJac;
      rotation_manifold_->MinusJacobian(parameters[0], minusJac.data());
      j = inv_sigma_.asDiagonal() * invJr * eq.toRotationMatrix().transpose() * minusJac;
    }
    return true;
  }

  void EvaluateNumeric(double *const *parameters, double *residuals,
                        double **jacobians) const {
    Eigen::Map<Eigen::Matrix<double, 3, 1>> res0(residuals);
    Evaluate(parameters, residuals, nullptr);
    Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> J(jacobians[0]);
    for (int j = 0; j < 4; ++j) {
      Eigen::Map<Eigen::Matrix<double, 4, 1>> q(parameters[0]);
      q[j] += 1e-6;
      Eigen::Vector3d res1;
      Evaluate(parameters, res1.data(), nullptr);
      J.col(j) = (res1 - res0) / 1e-6;
      q[j] -= 1e-6;
    }
  }

private:
  Eigen::Quaterniond meas_;
  Eigen::Matrix<double, 3, 1> inv_sigma_;
  ::ceres::Manifold *rotation_manifold_;
};

/**
 * @brief A measurement of a N-dim Euclidean state variable.
*/
template <int DIM, typename Scalar = double>
class EuclideanPrior : public ::ceres::SizedCostFunction<DIM, DIM> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  EuclideanPrior(const Eigen::Matrix<Scalar, DIM, 1> &measured,
                 const Eigen::Matrix<Scalar, DIM, 1> &sigma)
      : measured_(measured), inv_sigma_(sigma.cwiseInverse()) {}

  bool Evaluate(Scalar const *const *parameters, Scalar *residuals,
                Scalar **jacobians) const final {
    Eigen::Map<Eigen::Matrix<Scalar, DIM, 1>> res(residuals);
    Eigen::Map<const Eigen::Matrix<Scalar, DIM, 1>> p(parameters[0]);
    res = (p - measured_).cwiseProduct(inv_sigma_);
    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jp(jacobians[0]);
        Jp = inv_sigma_.asDiagonal();
      }
    }
    return true;
  }

  void EvaluateNumeric(Scalar *const *parameters, Scalar *residuals,
                       Scalar **jacobians) const {
    Eigen::Matrix<Scalar, DIM, 1> res0;
    Evaluate(parameters, res0.data(), nullptr);

    if (jacobians) {
      if (jacobians[0]) {
        Eigen::Map<Eigen::Matrix<Scalar, DIM, DIM>> Jp(jacobians[0]);
        for (int i = 0; i < DIM; i++) {
          Eigen::Matrix<Scalar, DIM, 1> delta = Eigen::Matrix<Scalar, DIM, 1>::Zero();
          delta(i) = 1e-6;
          Eigen::Map<Eigen::Matrix<Scalar, DIM, 1>> p(parameters[0]);
          Eigen::Matrix<Scalar, DIM, 1> p0 = p;
          p += delta;
          Eigen::Matrix<Scalar, DIM, 1> res1;
          Evaluate(parameters, res1.data(), nullptr);
          p = p0;
          Jp.col(i) = (res1 - res0) / 1e-6;
        }
      }
    }
  }

private:
  Eigen::Matrix<Scalar, DIM, 1> measured_;
  Eigen::Matrix<Scalar, DIM, 1> inv_sigma_;
};

}  // namespace ceres
}  // namespace bsplines

#endif
