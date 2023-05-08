/*
 * UnitQuaternionBSpline.hpp
 *
 *  Created on: May 10, 2012
 *      Author: hannes
 */

#ifndef UNITQUATERNIONBSPLINE_HPP_
#define UNITQUATERNIONBSPLINE_HPP_

#include "DiffManifoldBSpline.hpp"
#include "manifolds/UnitQuaternionManifold.hpp"
#include "port.h"

namespace bsplines {
template <typename TDiffManifoldConfiguration =
              manifolds::UnitQuaternionManifoldConf<>,
          int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = DefaultTimePolicy>
struct UnitQuaternionBSplineConfiguration
    : public DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration,
                                              ISplineOrder, TTimePolicy> {
public:
  typedef DiffManifoldBSplineConfiguration<TDiffManifoldConfiguration,
                                           ISplineOrder, TTimePolicy>
      ParentConf;
  typedef UnitQuaternionBSplineConfiguration<TDiffManifoldConfiguration,
                                             ISplineOrder, TTimePolicy>
      Conf;
  typedef TDiffManifoldConfiguration ManifoldConf;
  typedef DiffManifoldBSpline<Conf> BSpline;

  UnitQuaternionBSplineConfiguration(
      TDiffManifoldConfiguration manifoldConfiguration =
          TDiffManifoldConfiguration(),
      int splineOrder = ISplineOrder)
      : ParentConf(manifoldConfiguration, splineOrder) {}
  UnitQuaternionBSplineConfiguration(int splineOrder)
      : ParentConf(TDiffManifoldConfiguration(), splineOrder) {}
};

namespace internal {
template <typename TDiffManifoldConfiguration, int ISplineOrder,
          typename TTimePolicy>
struct DiffManifoldBSplineTraits<UnitQuaternionBSplineConfiguration<
    TDiffManifoldConfiguration, ISplineOrder, TTimePolicy>> {
  enum { NeedsCumulativeBasisMatrices = true };
};
} // namespace internal

/**
 * cumulative B spline with underlying JPL unit quaternion represents rotations
 * from a local frame L to a global frame G, i.e., q(t) represent q_GL, a point
 * in G \f$ p_G = q_GL.rotate(p_L) \f$.
 * 
 * The quaternion layout is [x, y, z, w] in JPL convention.
 * The error \f$ \epsilon \f$ of the rotation matrix \f$ R_{GL} \f$ is defined as \f$ R_{GL} = \delta \epsilon \hat{R}_{GL} \f$.
 */
template <typename TDiffManifoldConfiguration, int ISplineOrder,
          typename TTimePolicy, typename TConfigurationDerived>
class DEPRECATED_WITH_MSG("Use SO3BSpline instead.") DiffManifoldBSpline<
    UnitQuaternionBSplineConfiguration<TDiffManifoldConfiguration, ISplineOrder,
                                       TTimePolicy>,
    TConfigurationDerived>
    : public DiffManifoldBSpline<typename UnitQuaternionBSplineConfiguration<
                                     TDiffManifoldConfiguration, ISplineOrder,
                                     TTimePolicy>::ParentConf,
                                 TConfigurationDerived> {
  typedef DiffManifoldBSpline<
      typename UnitQuaternionBSplineConfiguration<
          TDiffManifoldConfiguration, ISplineOrder, TTimePolicy>::ParentConf,
      TConfigurationDerived>
      parent_t;

public:
  typedef typename parent_t::configuration_t configuration_t;
  typedef typename parent_t::spline_t spline_t;
  typedef typename parent_t::manifold_t manifold_t;
  typedef typename parent_t::time_t time_t;
  typedef typename parent_t::point_t point_t;
  typedef typename parent_t::scalar_t scalar_t;
  typedef typename parent_t::tangent_vector_t tangent_vector_t;
  typedef typename parent_t::dmatrix_t dmatrix_t;
  typedef typename parent_t::full_jacobian_t full_jacobian_t;
  typedef typename parent_t::SplineOrderVector SplineOrderVector;
  typedef typename parent_t::SegmentMapConstIterator SegmentMapConstIterator;
  typedef Eigen::Matrix<double, configuration_t::Dimension::VALUE,
                        multiplyEigenSize(configuration_t::Dimension::VALUE,
                                          ISplineOrder)>
      angular_jacobian_t;

  SM_DEFINE_EXCEPTION(Exception, std::runtime_error);

  enum {
    MaxSupportedDerivativeOrderEvaluation = 3,
    MaxSupportedDerivativeOrderJacobian = 2
  };

  DiffManifoldBSpline(int splineOrder = parent_t::SplineOrder)
      : parent_t(UnitQuaternionBSplineConfiguration<TDiffManifoldConfiguration,
                                                    ISplineOrder, TTimePolicy>(
            typename configuration_t::ManifoldConf(), splineOrder)) {}
  DiffManifoldBSpline(const configuration_t &conf) : parent_t(conf) {}

public:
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
              typename manifold_t::scalar_t const *const *parameters = NULL,
              typename parent_t::SegmentConstIterator firstUsedSegment =
                  typename parent_t::SegmentConstIterator(),
              int numVertices = 0);

    /**
     * \brief compute time derivative for \f$q(t)\f$ which is expressed by
     * cumulative B-splines.
     */
    point_t evalD(int derivativeOrder) const;

    /**
     * \brief compute first order time derivative for \f$q(t)\f$.
     */
    point_t evalD1Special() const;

    /**
     * \brief compute time derivative for \f$q(t)\f$ in a naive recursive
     * manner.
     */
    point_t evalDRecursive(int derivativeOrder) const;

    /**
     * @brief evaluate angular velocity in the global frame.
     * According to Trawny Indirect Kalman filter...,
     * \f$ _{L}^{G}\dot{\textrm{q}} = \frac{1}{2}\begin{bmatrix}
     *    \omega^G \\ 0 \end{bmatrix}\otimes
     *    _{L}^{G}\textrm{q} \f$
     * @return angular velocity in the global frame.
     */
    tangent_vector_t evalAngularVelocity() const;

    /**
     * @brief evaluate angular acceleration in the global frame.
     * @return
     */
    tangent_vector_t evalAngularAcceleration() const;

    /**
     * @brief evaluate Jacobian of \f$q(t)\f$ relative to control vertices.
     * @param derivativeOrder
     * @param jacobian 4 X (3O) matrix for spline order O.
     */
    void evalJacobian(int derivativeOrder, full_jacobian_t &jacobian) const;

    /**
     * @brief evaluate Jacobian of \f$q(t)\f$ relative to control vertices in a
     * naive recursive manner.
     * @param derivativeOrder
     * @param jacobian
     */
    void evalJacobianDRecursive(int derivativeOrder,
                                full_jacobian_t &jacobian) const;

    /**
     * @brief evaluate first order derivative of \f$q(t)\f$ relative to control
     * vertices.
     * @param jacobian 4 X (3O) matrix for spline order O.
     */
    void evalJacobian(full_jacobian_t &jacobian) const;

    /**
     * @brief evaluate Jacobians of angular velocity relative to the control
     * vertices.
     * @param[out] jacobian
     */
    void evalAngularVelocityJacobian(angular_jacobian_t &jacobian) const;

    /**
     * @brief evaluate Jacobians of angular acceleration relative to the control
     * vertices.
     * @param[out] jacobian
     */
    void evalAngularAccelerationJacobian(angular_jacobian_t &jacobian) const;

    /**
     * \brief evaluate angular derivative which is determined by
     * IDerivativeOrder. Angular velocity (IDerivativeOrder==1), angular
     * acceleration (IDerivativeOrder==2), angular jerk (IDerivativeOrder==3).
     */
    template <int IDerivativeOrder>
    tangent_vector_t evalAngularDerivative() const;

    /**
     * \brief evaluate Jacobians of an angular derivative relative to the
     * control vertices. The angular derivative is determined by
     * IDerivativeOrder.
     * @param jacobian 3 X (3O) matrix for spline order O.
     */
    template <int IDerivativeOrder>
    void evalAngularDerivativeJacobian(angular_jacobian_t &jacobian) const;

  private:
    struct CalculationCache;
    inline int getNumVectors() const;

    /**
     * @brief compute time derivative of \f$\exp(\phi_j \lambda_j), j \in [0, k-2] \f$
     * @param i \f$i \in [1, k-1]\f$
     */
    point_t evalRiD(const CalculationCache &cache, int derivativeOrder,
                    int i) const;

    /**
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

    /**
     * @brief compute Jacobian of \f$\exp(\phi_j \lambda_j), j \in [0, k-2] \f$ relative to perturbation in a control point.
     * @param cache
     * @param derivativeOrder
     * @param i
     * @param j
     * @return
     */
    dmatrix_t getRiDJacobian(const CalculationCache &cache, int derivativeOrder,
                             int i, int j) const;

    dmatrix_t getRiDJacobian(const CalculationCache &cache, int derivativeOrder,
                             int i) const;

    /**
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

  template <int IMaximalDerivativeOrder>
  inline Evaluator<IMaximalDerivativeOrder>
  getEvaluatorAt(const time_t &t,
                 typename manifold_t::scalar_t const *const *parameters = NULL,
                 typename parent_t::SegmentConstIterator firstUsedSegment =
                     typename parent_t::SegmentConstIterator(),
                 int numVertices = 0) const {
    return parent_t::template getEvaluatorAt<IMaximalDerivativeOrder>(
        t, parameters, firstUsedSegment, numVertices);
  }
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = DefaultTimePolicy, typename TScalar = double>
#if __cplusplus >= 201103L
using UnitQuaternionBSpline = typename UnitQuaternionBSplineConfiguration<
    manifolds::UnitQuaternionManifoldConf<TScalar>, ISplineOrder,
    TTimePolicy>::BSpline;
#else
class UnitQuaternionBSpline {
public:
  typedef UnitQuaternionBSplineConfiguration<
      manifolds::UnitQuaternionManifoldConf<TScalar>, ISplineOrder, TTimePolicy>
      CONF;
  typedef typename CONF::BSpline TYPE;
};
#endif
} // namespace bsplines

#include "implementation/UnitQuaternionBSplineImpl.hpp"
#endif /* UNITQUATERNIONBSPLINE_HPP_ */
