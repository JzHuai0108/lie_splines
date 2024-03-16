/*
 * SO3BSpline.hpp
 *
 *  Created on: Oct 5, 2021
 *      Author: jhuai
 */

#ifndef SO3_BSPLINE_HPP_
#define SO3_BSPLINE_HPP_

#include "DiffManifoldBSpline.hpp"
#include "manifolds/SO3Manifold.hpp"
#include "port.h"

namespace bsplines {
template <typename TDiffManifoldConfiguration = manifolds::SO3ManifoldConf<>,
          int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = DefaultTimePolicy>
struct SO3BSplineConfiguration
    : public DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration,
                                              ISplineOrder, TTimePolicy> {
public:
  typedef DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration,
                                           ISplineOrder, TTimePolicy>
      ParentConf;
  typedef SO3BSplineConfiguration<TDiffManifoldConfiguration, ISplineOrder,
                                  TTimePolicy>
      Conf;
  typedef TDiffManifoldConfiguration ManifoldConf;
  typedef DiffManifoldBSpline<Conf> BSpline;

  SO3BSplineConfiguration(TDiffManifoldConfiguration manifoldConfiguration =
                              TDiffManifoldConfiguration(),
                          int splineOrder = ISplineOrder)
      : ParentConf(manifoldConfiguration, splineOrder) {}
  SO3BSplineConfiguration(int splineOrder)
      : ParentConf(TDiffManifoldConfiguration(), splineOrder) {}
};

namespace internal {
template <typename TDiffManifoldConfiguration, int ISplineOrder,
          typename TTimePolicy>
struct DiffManifoldBSplineTraits<SO3BSplineConfiguration<
    TDiffManifoldConfiguration, ISplineOrder, TTimePolicy>> {
  enum { NeedsCumulativeBasisMatrices = true };
};
} // namespace internal

/**
 * cumulative (nonuniform) B spline with SO3 elements representing
 * rotations from a local frame L to a global frame G, i.e., R(t) represent
 * R_GL, a point in G \f$ p_G = R_{GL} \cdot p_L \f$.
 * Each SO3 element is represented by a Hamilton quaternion which is described in
 * Sola Quaternion kinematics ...
 *
 * The derivatives are computed recursively largely following C. Sommer
 * Efficient derivative computation... The derivatives for a function of a Lie
 * group member \f$ X(t) \f$ is defined to be \f$ \frac{df(X(t)))}{dt} =
 * \frac{df(Exp(\delta) X(t))}{dt}\Bigg|_{\delta = 0} \f$ \f$ \frac{df(X(t)))}{d
 * X(t)} = \frac{df(Exp(\delta) X(t))}{d\delta}\Bigg|_{\delta = 0} \f$
 * 
 * The quaternion layout is [x, y, z, w] in Hamilton convention.
 * The error \f$ \epsilon \f$ of the rotation matrix \f$ R_{GL} \f$ is defined as \f$ R_{GL} = \delta \epsilon \hat{R}_{GL} \f$.
 * The same error convention is used in 
 * [Ceres::QuaternionManifold](https://ceres-solver.googlesource.com/ceres-solver/+/master/internal/ceres/manifold.cc#L31-L32)
 * 
 */
template <typename TDiffManifoldConfiguration, int ISplineOrder,
          typename TTimePolicy, typename TConfigurationDerived>
class DiffManifoldBSpline<SO3BSplineConfiguration<TDiffManifoldConfiguration,
                                                  ISplineOrder, TTimePolicy>,
                          TConfigurationDerived>
    : public DiffManifoldBSpline<typename SO3BSplineConfiguration<
                                     TDiffManifoldConfiguration, ISplineOrder,
                                     TTimePolicy>::ParentConf,
                                 TConfigurationDerived> {
  typedef DiffManifoldBSpline<
      typename SO3BSplineConfiguration<TDiffManifoldConfiguration, ISplineOrder,
                                       TTimePolicy>::ParentConf,
      TConfigurationDerived>
      parent_t;

public:
  typedef typename parent_t::configuration_t configuration_t;
  typedef typename parent_t::spline_t spline_t;
  typedef typename parent_t::manifold_t manifold_t;
  typedef typename parent_t::time_t time_t;
  typedef typename parent_t::point_t point_t;
  typedef typename parent_t::tangent_vector_t tangent_vector_t;
  typedef typename parent_t::dmatrix_t dmatrix_t;
  typedef typename parent_t::full_jacobian_t full_jacobian_t;
  typedef typename parent_t::SplineOrderVector SplineOrderVector;
  typedef typename parent_t::SegmentMapConstIterator SegmentMapConstIterator;
  typedef typename manifold_t::scalar_t scalar_t;
  typedef Eigen::Matrix<scalar_t, configuration_t::Dimension::VALUE,
                        multiplyEigenSize(configuration_t::Dimension::VALUE,
                                          ISplineOrder)>
      angular_jacobian_t;
  typedef Eigen::Matrix<scalar_t, configuration_t::Dimension::VALUE,
                        configuration_t::Dimension::VALUE>
      min_matrix_t;

  SM_DEFINE_EXCEPTION(Exception, std::runtime_error);

  enum {
    MaxSupportedDerivativeOrderEvaluation = 3,
    MaxSupportedDerivativeOrderJacobian = 2
  };

  DiffManifoldBSpline(int splineOrder = parent_t::SplineOrder)
      : parent_t(SO3BSplineConfiguration<TDiffManifoldConfiguration,
                                         ISplineOrder, TTimePolicy>(
            typename configuration_t::ManifoldConf(), splineOrder)) {}
  DiffManifoldBSpline(const configuration_t &conf) : parent_t(conf) {}

public:
  /**
   * IMaximalDerivativeOrder: maximum allowed order of derivatives
   */
  template <int IMaximalDerivativeOrder>
  class Evaluator
      : public parent_t::template Evaluator<IMaximalDerivativeOrder> {
    template <typename TSpline, int IDerivativeOrder>
    friend struct SplineEvalRiDTester;
    template <typename TSpline, int IDerivativeOrder>
    friend struct SplineEvalRiDJacobianTester;
    template <typename TSpline, int IDerivativeOrder>
    friend struct AngularDerivativeJacobianEvaluator;

  public:
    Evaluator(const spline_t &spline, const time_t &t,
              scalar_t const *const *parameters = NULL,
              typename parent_t::SegmentConstIterator firstUsedSegment =
                  typename parent_t::SegmentConstIterator(),
              int numVertices = 0);

    /**
     * \deprecated evalD for SO3BSpline is deprecated. Use eval/evalGeneric, evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal instead.
     * \brief compute time derivative for \f$q(t)\f$ which is expressed by
     * cumulative B-splines.
     */
    DEPRECATED_WITH_MSG(
      "evalD for SO3BSpline is deprecated. Use eval/evalGeneric, evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal "
      "instead.")
    point_t evalD(int derivativeOrder) const;

    /**
     * \deprecated evalD1Special for SO3BSpline is deprecated. Use evalAngularVelocityLocal instead.
     * \brief compute first order time derivative for \f$q(t)\f$.
     */
    DEPRECATED_WITH_MSG(
      "evalD1Special for SO3BSpline is deprecated. Use evalAngularVelocityLocal instead.")
    point_t evalD1Special() const;

    /**
     * \deprecated evalDRecursive for SO3BSpline is deprecated. Use evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal instead.
     * \brief compute time derivative for \f$q(t)\f$ in a naive recursive
     * manner.
     */
    DEPRECATED_WITH_MSG(
      "evalDRecursive for SO3BSpline is deprecated. Use evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal "
      "instead.")
    point_t evalDRecursive(int derivativeOrder) const;

    /**
     * @deprecated evalAngularVelocity for SO3BSpline is deprecated. Use evalAngularVelocityLocal instead.
     * @brief evaluate angular velocity in the local frame.
     * @return
     */
    DEPRECATED_WITH_MSG(
      "evalAngularVelocity for SO3BSpline is deprecated. Use evalAngularVelocityLocal instead.")
    tangent_vector_t evalAngularVelocity() const;

    /**
     * @deprecated evalAngularAcceleration for SO3BSpline is deprecated. Use evalAngularAccelerationLocal instead.
     * @brief evaluate angular acceleration in the local frame.
     * @return
     */
    DEPRECATED_WITH_MSG(
      "evalAngularAcceleration for SO3BSpline is deprecated. Use evalAngularAccelerationLocal instead.")
    tangent_vector_t evalAngularAcceleration() const;

    /**
     * @brief evaluate angular velocity in the local frame.
     * @return
     */
    tangent_vector_t evalAngularVelocityLocal() const;

    /**
     * @brief evaluate angular acceleration in the local frame.
     * @return angular acceleration in the local frame.
     */
    tangent_vector_t evalAngularAccelerationLocal() const;

    /**
     * @brief evaluate jerk, third time derivative of R(t), in the local frame.
     * @return
     */
    tangent_vector_t evalJerkLocal() const;

    /**
     * @deprecated evalJacobian with derivativeOrder for SO3BSpline is deprecated. Use evalJacobian(angular_jacobian_t) instead.
     * @brief evaluate Jacobian of \f$ R(t)\f$ relative to control vertices.
     * @param derivativeOrder
     * @param jacobian 4 X (3O) matrix for spline order O.
     */
    DEPRECATED_WITH_MSG(
      "evalJacobian with derivativeOrder for SO3BSpline is deprecated. Use evalJacobian(angular_jacobian_t) instead.")
    void evalJacobian(int derivativeOrder, full_jacobian_t &jacobian) const;

    /**
     * @deprecated evalJacobianDRecursive with derivativeOrder for SO3BSpline is deprecated. Use evalJacobian(angular_jacobian_t) instead.
     * @brief evaluate Jacobian of \f$ R(t) \f$ relative to control vertices in
     * a naive recursive manner.
     * @param derivativeOrder
     * @param jacobian
     */
    DEPRECATED_WITH_MSG(
      "evalJacobianDRecursive with derivativeOrder for SO3BSpline is deprecated. Use evalJacobian(angular_jacobian_t) instead.")
    void evalJacobianDRecursive(int derivativeOrder,
                                full_jacobian_t &jacobian) const;

    /**
     * @deprecated evalJacobian(full_jacobian_t) is deprecated. Use evalJacobian(angular_jacobian_t) instead.
     * @brief evaluate first order derivative of \f$ R(t)\f$ relative to control
     * vertices.
     * @param jacobian 4 X (3O) matrix for spline order O.
     */
    DEPRECATED_WITH_MSG("evalJacobian(full_jacobian_t) is deprecated. Use evalJacobian(angular_jacobian_t) instead.")
    void evalJacobian(full_jacobian_t &jacobian) const;

    /**
     * @brief evaluate first order derivative of \f$ R(t)\f$ relative to control
     * vertices, in terms of right invariant perturbation.
     * @param jacobian 3 X (3O) matrix for spline order O.
     */
    void evalJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @brief evaluate Jacobians of angular velocity in the local frame relative
     * to the control vertices.
     * @param[out] jacobian
     */
    void evalAngularVelocityLocalJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @brief evaluate Jacobians of angular acceleration in the local frame
     * relative to the control vertices.
     * @param[out] jacobian
     */
    void
    evalAngularAccelerationLocalJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @deprecated evalAngularVelocityJacobian is deprecated for inefficiency. Use evalAngularVelocityLocalJacobian instead.
     * @brief evaluate Jacobians of angular velocity in the global frame
     * relative to the control vertices.
     * @param[out] jacobian
     */
    DEPRECATED_WITH_MSG("evalAngularVelocityJacobian is deprecated for inefficiency. Use evalAngularVelocityLocalJacobian instead.")
    void evalAngularVelocityJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @deprecated evalAngularAccelerationJacobian is deprecated for inefficiency. Use evalAngularAccelerationLocalJacobian instead.
     * @brief evaluate Jacobians of angular acceleration in the global frame
     * relative to the control vertices.
     * @param[out] jacobian
     */
    DEPRECATED_WITH_MSG("evalAngularAccelerationJacobian is deprecated for inefficiency. Use evalAngularAccelerationLocalJacobian instead.")
    void evalAngularAccelerationJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @deprecated evalAngularDerivative is deprecated for inefficiency. Use evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal instead.
     * \brief evaluate angular derivative which is determined by
     * IDerivativeOrder. Angular velocity (IDerivativeOrder==1), angular
     * acceleration (IDerivativeOrder==2), angular jerk (IDerivativeOrder==3).
     */
    template <int IDerivativeOrder>
    DEPRECATED_WITH_MSG("evalAngularDerivative is deprecated for inefficiency. Use evalAngularVelocityLocal, evalAngularAccelerationLocal, evalJerkLocal instead.")
    tangent_vector_t evalAngularDerivative() const;

    /**
     * @deprecated evalAngularDerivativeJacobian is deprecated for inefficiency. Use evalAngularVelocityLocalJacobian, evalAngularAccelerationLocalJacobian instead.
     * \brief evaluate Jacobians of an angular derivative relative to the
     * control vertices. The angular derivative is determined by
     * IDerivativeOrder.
     * @param jacobian 3 X (3O) matrix for spline order O.
     */
    template <int IDerivativeOrder>
    DEPRECATED_WITH_MSG("evalAngularDerivativeJacobian is deprecated for inefficiency. Use evalAngularVelocityLocalJacobian, evalAngularAccelerationLocalJacobian instead.")
    void evalAngularDerivativeJacobian(angular_jacobian_t &jacobian) const;

  private:
    struct CalculationCache;
    inline int getNumVectors() const;

    /**
     * @brief compute time derivative of \f$\exp(\phi_j \lambda_j), j \in [0,
     * k-2] \f$
     * @param i \f$i \in [1, k-1]\f$
     */
    point_t evalRiD(const CalculationCache &cache, int derivativeOrder,
                    int i) const;

    /**
     * @deprecated since evalDRecursive is deprecated.
     * @brief the workhorse of evalDRecursive
     * @param cache
     * @param derivativeOrder
     * @param i
     * @param kombinatorialFactor
     * @return
     */
    point_t evalDRecursiveProductRest(const CalculationCache &cache,
                                      int derivativeOrder, int i,
                                      const int kombinatorialFactor) const;

    point_t getRiQuaternionProduct(const CalculationCache &cache, int from,
                                   int to) const;

    Eigen::Matrix<double, spline_t::Dimension, spline_t::Dimension>
    getPhiVectorJacobian(const CalculationCache &cache, int i) const;

    static bool isJacobianZero(int i, int j);

    static double getJacobianSignum(int i, int j);

    dmatrix_t getRiDJacobian(const CalculationCache &cache, int derivativeOrder,
                             int i, int j) const;

    dmatrix_t getRiDJacobian(const CalculationCache &cache, int derivativeOrder,
                             int i) const;

    /**
     * @deprecated since evalJacobianDRecursive is deprecated.
     * @brief the workhorse of evalJacobianDRecursive()
     * @param cache
     * @param derivativeOrder
     * @param i
     * @param kombinatorialFactor
     * @param j
     * @return
     */
    dmatrix_t evalJacobianDRecursiveProductRest(const CalculationCache &cache,
                                                int derivativeOrder, int i,
                                                const int kombinatorialFactor,
                                                int j) const;
  };

template <typename ScalarJet, int IMaximalDerivativeOrder>
  class EvaluatorJet
      : public parent_t::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder> {
  public:
    typedef typename Eigen::Matrix<ScalarJet, parent_t::PointSize, 1> PointJet;
    typedef typename Eigen::Matrix<ScalarJet, parent_t::Dimension, 1> TangentVectorJet;
    typedef Eigen::Matrix<ScalarJet, parent_t::SplineOrder, 1> SplineOrderVectorJet;
    typedef typename parent_t::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder> parent_evaluator_jet;

    EvaluatorJet(const spline_t &spline, const ScalarJet &t,
              ScalarJet const *const *parameters,
              typename parent_t::SegmentConstIterator firstUsedSegment =
                  typename parent_t::SegmentConstIterator(),
              int numVertices = 0);
    
    /**
     * eval() is implemented in parent::EvaluatorJet.
     */

    /**
     * @brief evaluate angular velocity in the local frame.
     * @return
     */
    TangentVectorJet evalAngularVelocityLocal() const;

    /**
     * @brief evaluate angular acceleration in the local frame.
     * @return angular acceleration in the local frame.
     */
    TangentVectorJet evalAngularAccelerationLocal() const;

    /**
     * @brief evaluate jerk, third time derivative of R(t), in the local frame.
     * @return
     */
    TangentVectorJet evalJerkLocal() const;
  };

  template <int IMaximalDerivativeOrder>
  inline Evaluator<IMaximalDerivativeOrder>
  getEvaluatorAt(const time_t &t, scalar_t const *const *parameters = NULL,
                 typename parent_t::SegmentConstIterator firstUsedSegment =
                     typename parent_t::SegmentConstIterator(),
                 int numVertices = 0) const {
    return parent_t::template getEvaluatorAt<IMaximalDerivativeOrder>(
        t, parameters, firstUsedSegment, numVertices);
  }

  template <typename ScalarJet, int IMaximalDerivativeOrder>
  inline EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>
  getEvaluatorJetAt(const ScalarJet &t, ScalarJet const *const *parameters,
                 typename parent_t::SegmentConstIterator firstUsedSegment =
                     typename parent_t::SegmentConstIterator(),
                 int numVertices = 0) const {
    return parent_t::template getEvaluatorJetAt<ScalarJet, IMaximalDerivativeOrder>(
        t, parameters, firstUsedSegment, numVertices);
  }
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = DefaultTimePolicy, typename TScalar = double>
#if __cplusplus >= 201103L
using SO3BSpline =
    typename SO3BSplineConfiguration<manifolds::SO3ManifoldConf<TScalar>,
                                     ISplineOrder, TTimePolicy>::BSpline;
#else
class SO3BSpline {
public:
  typedef SO3BSplineConfiguration<manifolds::SO3ManifoldConf<TScalar>,
                                  ISplineOrder, TTimePolicy>
      CONF;
  typedef typename CONF::BSpline TYPE;
};
#endif
} // namespace bsplines

#include "implementation/SO3BSplineImpl.hpp"
#endif /* SO3_BSPLINE_HPP_ */
