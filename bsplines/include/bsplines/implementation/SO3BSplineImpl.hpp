/*
 * SO3BSplineImpl.hpp
 *
 *  Created on: Oct 5, 2021
 *      Author: jhuai
 */

#include "bsplines//DiffManifoldBSpline.hpp"
#include <bsplines/hamilton_quaternion.h>
#include <sm/kinematics/rotations.hpp>

namespace bsplines {

#define _TEMPLATE                                                              \
  template <typename TDiffManifoldConfiguration, int ISplineOrder,             \
            typename TTimePolicy, typename TConfigurationDerived>
#define _CLASS                                                                 \
  DiffManifoldBSpline<SO3BSplineConfiguration<TDiffManifoldConfiguration,      \
                                              ISplineOrder, TTimePolicy>,      \
                      TConfigurationDerived>

using namespace eigenTools;
using namespace manifolds;

_TEMPLATE
template <int IMaximalDerivativeOrder>
struct _CLASS::Evaluator<IMaximalDerivativeOrder>::CalculationCache {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  enum {
    NumVectors =
        ISplineOrder == Eigen::Dynamic ? Eigen::Dynamic : ISplineOrder - 1
  };

  // TODO optimize : store vectors in segment map
  int kPointSize;
  DynOrStaticSizedArray<tangent_vector_t, NumVectors> localPhiVectors;
  DynOrStaticSizedArray<point_t, NumVectors> localRiPoints;
  DynOrStaticSizedArray<const scalar_t *, ISplineOrder> localControlVertices;

  inline const tangent_vector_t getLocalPhiVector(int i) const {
    return localPhiVectors[i - 1];
  }
  inline const point_t getLocalRiPoint(int i) const {
    return localRiPoints[i - 1];
  }
  inline const point_t getLocalControlVertex(int i) const {
    return Eigen::Map<const point_t>(localControlVertices[i], kPointSize, 1);
  }
  inline const point_t getLocalStartPoint() const {
    return getLocalControlVertex(0);
  }

  /**
   * @brief CalculationCache
   * denote spline order by k, then
   * \f$ q = q_i \exp(\phi_0 \lambda_0) \exp(\phi_1 \lambda_1) \dots
   * \exp(\phi_{k-2} \lambda_{k-2}) \f$ \f$ \phi_j = \log(q_{i+j}^{-1}
   * q_{i+j+1}) \f$ \f$ \lambda_j = \widetilde{\mathbf{B}}_{i-k+2 +j}
   * \mathbf{u}\f$ \f$\exp(\phi_j \lambda_j), j \in [0, k-2] \f$ is an element
   * of localRiPoints. \f$\phi_j, j \in [0, k-2] \f$ is an element of
   * localPhiVectors.
   * @param eval
   */
  CalculationCache(const Evaluator *eval)
      : kPointSize(eval->_spline.getPointSize()),
        localPhiVectors(eval->getNumVectors()),
        localRiPoints(eval->getNumVectors()),
        localControlVertices(eval->_spline.getSplineOrder()) {
    const auto &geo = eval->_spline.getManifold();
    auto range = eval->getRange();
    const scalar_t *lastControlVertex = range->front();
    localControlVertices[0] = lastControlVertex;
    for (int k = 0, n = eval->getNumVectors(); k < n; k++) {
      const scalar_t *nextControlVertex = range->next();
      Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
      Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
      geo.logInto(lastCV, nextCV, localPhiVectors[k]);
      localControlVertices[k + 1] = nextControlVertex;
      localRiPoints[k] = eval->_spline.getManifold().expAtId(
          localPhiVectors[k] * eval->getLocalCumulativeBi(0)[k + 1]);
      lastControlVertex = nextControlVertex;
    }
  }
};

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline int _CLASS::Evaluator<IMaximalDerivativeOrder>::getNumVectors() const {
  return this->_spline.getSplineOrder() - 1;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t _CLASS::Evaluator<IMaximalDerivativeOrder>::evalRiD(
    const CalculationCache &cache, int derivativeOrder, int i) const {
  //				std::cout << "d = "<< derivativeOrder << " i =" << i
  //<< std::endl;
  switch (derivativeOrder) {
  case 0:
    return cache.getLocalRiPoint(i);
  case 1:
    return hamilton::qplus(
        (this->_spline.getManifold().V() *
         (cache.getLocalPhiVector(i) * this->getLocalCumulativeBi(1)[i])),
        cache.getLocalRiPoint(i));
  case 2: {
    point_t phiQuad =
        this->_spline.getManifold().V() * cache.getLocalPhiVector(i);
    point_t tmp = cache.getLocalRiPoint(i);

    double cumBiPrime = this->getLocalCumulativeBi(1)[i];
    point_t tmp2 = phiQuad * (cumBiPrime * cumBiPrime);
    tmp2[3] += this->getLocalCumulativeBi(2)[i];
    return hamilton::qplus(phiQuad, hamilton::qplus(tmp, tmp2));
  }
  case 3: {
    point_t phiQuad =
        this->_spline.getManifold().V() * cache.getLocalPhiVector(i);
    point_t tmp = cache.getLocalRiPoint(i);

    double cumBiPrime = this->getLocalCumulativeBi(1)[i],
           cummBiDoublePrime = this->getLocalCumulativeBi(2)[i];

    point_t tmp2 = phiQuad * (cumBiPrime * cumBiPrime);
    tmp2[3] += cummBiDoublePrime;

    point_t tmp3 = phiQuad * (2 * cumBiPrime * cummBiDoublePrime);
    tmp3[3] += this->getLocalCumulativeBi(3)[i];

    return hamilton::qplus(
        phiQuad, hamilton::qplus(
                     tmp, hamilton::qplus(cumBiPrime * phiQuad, tmp2) + tmp3));
  }
  default:
    throw Exception("only derivatives up to order 3 are supported yet");
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
_CLASS::Evaluator<IMaximalDerivativeOrder>::Evaluator(
    const spline_t &spline, const time_t &t, scalar_t const *const *parameters,
    typename parent_t::SegmentConstIterator firstUsedSegment, int numVertices)
    : parent_t::template Evaluator<IMaximalDerivativeOrder>(
          spline, t, parameters, firstUsedSegment, numVertices) {}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalD(int derivativeOrder) const {
  SM_ASSERT_GE_LT_DBG(Exception, derivativeOrder, 0, 4,
                      "only derivatives up to 3 are supported yet");
  if (IMaximalDerivativeOrder != Eigen::Dynamic) {
      SM_ASSERT_LT_DBG(Exception, derivativeOrder, IMaximalDerivativeOrder + 1,
                       "only derivatives up to the evaluator's template argument "
                       "IMaximalDerivativeOrder are allowed");
  }

  switch (derivativeOrder) {
  case 0:
    return this->evalGeneric();
  case 1:
    return this->evalD1Special();
  default:
    return this->evalDRecursive(derivativeOrder);
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalD1Special() const {
  /*
   * we have to calculate the product rule here :
   * the usual pattern of
   *   B_1 A_2 A_3 ..
   * + A_1 B_2 A_3 ..
   * + A_1 A_2 B_3 ..
   *
   * can be rewritten as ( with A = A_1 A_2 A_3 ... )
   *
   *   B_1 A_1^-1 A
   * + A_1 B_2 A_2^-1 A_1^-1 A
   * + A_1 A_2 B_3 A_3^-1 A_2^-1 A_1^-1 A
   * = ( B_1 A_1^-1
   *   + A_1 B_2 A_2^-1 A_1^-1
   *   + A_1 A_2 B_3 A_3^-1 A_2^-1 A_1^-1
   *   + ... ) A
   * the latter can save computational cost and be rather memory efficient at
   * the same time as long as ^-1 is cheap - as it is for unit quaternions!
   */

  CalculationCache cache(this);
  point_t A, sum, B;
  A = this->_spline.getManifold().getIdentity();
  sum.setZero();
  for (int i = 1, n = this->_spline.getSplineOrder(); i < n; i++) {
    B = hamilton::qplus(A, evalRiD(cache, 1, i));
    A = hamilton::qplus(A, evalRiD(cache, 0, i));
    sum += hamilton::qplus(B, hamilton::quatInv(A));
  }
  return hamilton::qplus(cache.getLocalStartPoint(), hamilton::qplus(sum, A));
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalDRecursiveProductRest(
    const CalculationCache &cache, int derivativeOrder, int i,
    const int kombinatorialFactor) const {
  if (i == getNumVectors()) {
    // std::cout << "r_"<< i << " = " <<
    // evalRiD(phi_vectors[vectorPos], 0, vectorPos + 1) << ", phi_"<< vectorPos
    // << " = " << phi_vectors[vectorPos] << std::endl;
    return evalRiD(cache, derivativeOrder, i) *
           (kombinatorialFactor / factorial(derivativeOrder));
  }
  // std::cout << "r_"<< i << " = " <<
  // evalRiD(phi_vectors[vectorPos], 0, vectorPos + 1) << ", phi_"<< vectorPos
  // << " = " << phi_vectors[vectorPos] << std::endl;
  point_t result =
      hamilton::qplus(evalRiD(cache, 0, i),
                      evalDRecursiveProductRest(cache, derivativeOrder, i + 1,
                                                kombinatorialFactor));
  for (int d = 1; d <= derivativeOrder; d++) {
    result += hamilton::qplus(
        evalRiD(cache, d, i),
        evalDRecursiveProductRest(cache, derivativeOrder - d, i + 1,
                                  kombinatorialFactor / factorial(d)));
  }
  return result;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::getRiQuaternionProduct(
    const CalculationCache &cache, int from, int to) const {
  point_t ret;
  if (from == to)
    ret = this->_spline.getManifold().getIdentity();
  else {
    ret = cache.getLocalRiPoint(from);
    for (int i = from + 1; i < to; i++) {
      ret = hamilton::qplus(ret, cache.getLocalRiPoint(i));
    }
  }
  return ret;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline Eigen::Matrix<double, _CLASS::spline_t::Dimension,
                     _CLASS::spline_t::Dimension>
_CLASS::Evaluator<IMaximalDerivativeOrder>::getPhiVectorJacobian(
    const CalculationCache &cache, int i) const {
  return this->_spline.getManifold().LByVec(cache.getLocalPhiVector(i)) *
         hamilton::quat2r(hamilton::quatInv(cache.getLocalControlVertex(i - 1)));
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline bool _CLASS::Evaluator<IMaximalDerivativeOrder>::isJacobianZero(int i,
                                                                       int j) {
  return i != j && j + 1 != i;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline double
_CLASS::Evaluator<IMaximalDerivativeOrder>::getJacobianSignum(int i, int j) {
  return i == j ? 1 : -1;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::dmatrix_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::getRiDJacobian(
    const CalculationCache &cache, int derivativeOrder, int i, int j) const {
  if (isJacobianZero(i, j))
    return dmatrix_t::Zero();
  return getJacobianSignum(i, j) * getRiDJacobian(cache, derivativeOrder, i);
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::dmatrix_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::getRiDJacobian(
    const CalculationCache &cache, int derivativeOrder, int i) const {
  if (derivativeOrder == 0) {
//    std::cout << "OPlus\n" << hamilton::quatOPlus(cache.getLocalRiPoint(i)).transpose()
//              << " V\n" << this->_spline.getManifold().V() << " S\n"
//              << this->_spline.getManifold().S(this->getLocalCumulativeBi(0)[i] *
//                                               cache.getLocalPhiVector(i))
//              << "\nBi(0)[i] " << this->getLocalCumulativeBi(0)[i] << " Phi(i) "
//              << cache.getLocalPhiVector(i).transpose() << " PhiJac\n"
//              << getPhiVectorJacobian(cache, i) << std::endl;

    return hamilton::quatOPlus(cache.getLocalRiPoint(i)) *
           this->_spline.getManifold().V() *
           (this->_spline.getManifold().S(this->getLocalCumulativeBi(0)[i] *
                                          cache.getLocalPhiVector(i)) *
            this->getLocalCumulativeBi(0)[i] * getPhiVectorJacobian(cache, i));
  }

  dmatrix_t VPhiJac =
      this->_spline.getManifold().V() * getPhiVectorJacobian(cache, i);
  point_t phiQuad =
      this->_spline.getManifold().V() * cache.getLocalPhiVector(i);
  dmatrix_t PhiRiJac = hamilton::quatOPlus(cache.getLocalRiPoint(i)) * VPhiJac +
                       hamilton::quatPlus(phiQuad) * getRiDJacobian(cache, 0, i);
  switch (derivativeOrder) {
  case 1:
    return this->getLocalCumulativeBi(derivativeOrder)[i] * PhiRiJac;
  case 2: {
    double cumBiPrime = this->getLocalCumulativeBi(1)[i];
    point_t tmp = phiQuad * (cumBiPrime * cumBiPrime);
    tmp[3] += this->getLocalCumulativeBi(2)[i];

    return hamilton::quatPlus(tmp) * PhiRiJac +
           hamilton::quatOPlus(hamilton::qplus(phiQuad, cache.getLocalRiPoint(i))) *
               (cumBiPrime * cumBiPrime) * VPhiJac;
  }
//  case 3: // TODO implement: Jacobian of third order
//    time derivative {
//      point_t phiQuad =
//          this->_spline.getManifold().V() * cache.getLocalPhiVector(i);
//      point_t tmp = cache.getLocalRiPoint(i);

//      double cummBiPrime = this->getLocalCumulativeBi(1)[i],
//             cummBiDoublePrime = this->getLocalCumulativeBi(2)[i];

//      point_t tmp2 = phiQuad * (cummBiPrime * cummBiPrime);
//      tmp2[3] += cummBiDoublePrime;

//      point_t tmp3 = phiQuad * (2 * cummBiPrime * cummBiDoublePrime);
//      tmp3[3] += this->getLocalCumulativeBi(3)[i];

//      return hamilton::qplus(
//          phiQuad,
//          hamilton::qplus(tmp,
//                          hamilton::qplus(cummBiPrime * phiQuad, tmp2) + tmp3));
//    }
  default:
    throw Exception("only derivatives up to order 2 are supported yet");
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::dmatrix_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalJacobianDRecursiveProductRest(
    const CalculationCache &cache, int derivativeOrder, int i,
    const int kombinatorialFactor, int j) const {
  if (i == getNumVectors()) {
    if (!isJacobianZero(i, j))
      return getRiDJacobian(cache, derivativeOrder, i, j) *
             (kombinatorialFactor / factorial(derivativeOrder));
    else
      return dmatrix_t::Zero();
  }
  dmatrix_t result = hamilton::quatPlus(evalRiD(cache, 0, i)) *
                     evalJacobianDRecursiveProductRest(
                         cache, derivativeOrder, i + 1, kombinatorialFactor, j);
  if (!isJacobianZero(i, j)) {
    result += hamilton::quatOPlus(evalDRecursiveProductRest(
                  cache, derivativeOrder, i + 1, kombinatorialFactor)) *
              getRiDJacobian(cache, 0, i, j);
  }
  for (int d = 1; d <= derivativeOrder; d++) {
    if (!isJacobianZero(i, j)) {
      result += hamilton::quatOPlus(evalDRecursiveProductRest(
                    cache, derivativeOrder - d, i + 1,
                    kombinatorialFactor / factorial(d))) *
                getRiDJacobian(cache, d, i, j);
    }
    result += hamilton::quatPlus(evalRiD(cache, d, i)) *
              evalJacobianDRecursiveProductRest(
                  cache, derivativeOrder - d, i + 1,
                  kombinatorialFactor / factorial(d), j);
  }
  return result;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
template <int IDerivativeOrder>
typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularDerivative() const {
  static_assert(IDerivativeOrder <= 3 && IDerivativeOrder >= 1,
                "Only angular derivatives of order 1, 2, 3 are supported.");

  point_t d = evalD(IDerivativeOrder);
  Eigen::Vector3d deps = hamilton::qeps(d);
  point_t v = this->eval();
  Eigen::Vector3d veps = hamilton::qeps(v);
  Eigen::Vector3d tmp = (hamilton::qeta(v) * deps - hamilton::qeta(d) * veps - veps.cross(deps));

  switch (IDerivativeOrder) {
  case 1:
  case 2:
    return 2 * tmp;
  case 3: {
    point_t d1 = evalD(1);
    point_t d2 = evalD(2);
    return 2 * (tmp + hamilton::qeta(d1) * hamilton::qeps(d2) - hamilton::qeta(d2) * hamilton::qeps(d1) -
                hamilton::qeps(d1).cross(hamilton::qeps(d2)));
  }
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
typename _CLASS::point_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalDRecursive(
    int derivativeOrder) const {
  //				std::cout << "p_0 = " << *pStart << std::endl;
  CalculationCache cache(this);
  point_t riProduct = evalDRecursiveProductRest(cache, derivativeOrder, 1,
                                                factorial(derivativeOrder));
  return hamilton::qplus(cache.getLocalStartPoint(), riProduct);
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularVelocity() const {
  return evalAngularDerivative<1>();
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularVelocityLocal() const {
  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  const int  splineOrder = this->_spline.getSplineOrder();

  const auto &geo = this->_spline.getManifold();
  auto range = this->getRange();
  const scalar_t *lastControlVertex = range->front();

  tangent_vector_t rot_vel;
  rot_vel.setZero();

  for (int i = 0; i < splineOrder - 1; i++) {
    const scalar_t *nextControlVertex = range->next();
    tangent_vector_t delta;
    Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
    geo.logInto(lastCV, nextCV, delta);
    rot_vel = hamilton::quatRotate(geo.expAtId(-delta * coeff[i + 1]), rot_vel);
    rot_vel += delta * dcoeff[i + 1];
    lastControlVertex = nextControlVertex;
  }
  return rot_vel;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularAcceleration() const {
  return evalAngularDerivative<2>();
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularAccelerationLocal()
    const {
  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  SplineOrderVector ddcoeff = this->getLocalCumulativeBi(2);
  const int splineOrder = this->_spline.getSplineOrder();

  const auto &geo = this->_spline.getManifold();
  auto range = this->getRange();
  const scalar_t *lastControlVertex = range->front();

  tangent_vector_t rot_vel;
  rot_vel.setZero();
  tangent_vector_t rot_accel;
  rot_accel.setZero();

  for (int i = 0; i < splineOrder - 1; i++) {
    const scalar_t *nextControlVertex = range->next();
    tangent_vector_t delta;
    Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
    geo.logInto(lastCV, nextCV, delta);
    point_t rot = geo.expAtId(-delta * coeff[i + 1]);
    rot_vel = hamilton::quatRotate(rot, rot_vel);
    tangent_vector_t vel_current = delta * dcoeff[i + 1];
    rot_vel += vel_current;

    rot_accel = hamilton::quatRotate(rot, rot_accel);
    rot_accel += delta * ddcoeff[i + 1] + rot_vel.cross(vel_current);
    lastControlVertex = nextControlVertex;
  }
  return rot_accel;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline typename _CLASS::tangent_vector_t
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalJerkLocal() const {
  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  SplineOrderVector ddcoeff = this->getLocalCumulativeBi(2);
  SplineOrderVector dddcoeff = this->getLocalCumulativeBi(3);
  const int splineOrder = this->_spline.getSplineOrder();

  const auto &geo = this->_spline.getManifold();
  auto range = this->getRange();
  const scalar_t *lastControlVertex = range->front();

  tangent_vector_t rot_vel;
  rot_vel.setZero();
  tangent_vector_t rot_accel;
  rot_accel.setZero();
  tangent_vector_t rot_jerk;
  rot_jerk.setZero();

  for (int i = 0; i < splineOrder - 1; i++) {
    const scalar_t *nextControlVertex = range->next();
    tangent_vector_t delta;
    Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
    geo.logInto(lastCV, nextCV, delta);

    point_t rot = geo.expAtId(-delta * coeff[i + 1]);
    rot_vel = hamilton::quatRotate(rot, rot_vel);
    tangent_vector_t vel_current = dcoeff[i + 1] * delta;
    rot_vel += vel_current;

    rot_accel = hamilton::quatRotate(rot, rot_accel);
    tangent_vector_t rot_vel_cross_vel_current = rot_vel.cross(vel_current);
    rot_accel += ddcoeff[i + 1] * delta + rot_vel_cross_vel_current;

    rot_jerk = hamilton::quatRotate(rot, rot_jerk);
    rot_jerk += dddcoeff[i + 1] * delta +
                (ddcoeff[i + 1] * rot_vel + 2 * dcoeff[i + 1] * rot_accel -
                 dcoeff[i + 1] * rot_vel_cross_vel_current)
                    .cross(delta);
    lastControlVertex = nextControlVertex;
  }
  return rot_jerk;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::evalJacobian(
    int derivativeOrder, full_jacobian_t &jacobian) const {
  SM_ASSERT_GE_DBG(Exception, derivativeOrder, 0,
                   "To integrate, use the integral function");
  SM_ASSERT_LT_DBG(Exception, derivativeOrder, IMaximalDerivativeOrder + 1,
                   "only derivatives up to the evaluator's template argument "
                   "IMaximalDerivativeOrder are allowed");

  switch (derivativeOrder) {
  case 0:
    evalJacobian(jacobian);
    break;
  default:
    evalJacobianDRecursive(derivativeOrder, jacobian);
    break;
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::evalJacobianDRecursive(
    int derivativeOrder, full_jacobian_t &jacobian) const {
  SM_ASSERT_GE(Exception, derivativeOrder, 0,
               "To integrate, use the integral function");
  const int D = this->_spline.getPointSize(),
            splineOrder = this->_spline.getSplineOrder(),
            dim = this->_spline.getManifold().getDimension();
  const int n = this->_spline.getSplineOrder();
  if (jacobian.rows() != D || jacobian.cols() != dim * splineOrder)
    jacobian.resize(D, dim * splineOrder);

  CalculationCache cache(this);
  const auto &geo = this->_spline.getManifold();
  dmatrix_t riQuaternionJacobian;
  Eigen::Matrix<double, spline_t::PointSize, spline_t::PointSize> riProduct;

  for (int j = 0; j < n; j++) {
    auto block = jacobian.block(0, j * dim, D, dim);
    if (j == 0)
      block = hamilton::quatOPlus(hamilton::qplus(
                  cache.getLocalStartPoint(),
                  evalDRecursiveProductRest(cache, derivativeOrder, 1,
                                            factorial(derivativeOrder)))) *
              geo.V();
    else
      block.setZero();

    block += hamilton::quatPlus(cache.getLocalStartPoint()) *
             evalJacobianDRecursiveProductRest(cache, derivativeOrder, 1,
                                               factorial(derivativeOrder), j);
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::evalJacobian(
    full_jacobian_t &jacobian) const {
  const int D = this->_spline.getPointSize(),
            splineOrder = this->_spline.getSplineOrder(),
            dim = this->_spline.getManifold().getDimension();
  const int n = this->_spline.getSplineOrder();
  if (jacobian.rows() != D || jacobian.cols() != dim * splineOrder)
    jacobian.resize(D, dim * splineOrder);

  CalculationCache cache(this);
  const auto &geo = this->_spline.getManifold();
  dmatrix_t riQuaternionJacobian;
  Eigen::Matrix<double, spline_t::PointSize, spline_t::PointSize> riProduct;

  for (int j = 0; j < n; j++) {
    auto block = jacobian.block(0, j * dim, D, dim);
    if (j == 0)
      block = hamilton::quatOPlus(hamilton::qplus(cache.getLocalStartPoint(),
                                        getRiQuaternionProduct(cache, 1, n))) *
              geo.V();
    else
      block.setZero();

    if (j != 0) {
      block += riProduct * riQuaternionJacobian;
    }

    if (j != n - 1) { // not the last j
      riQuaternionJacobian = getRiDJacobian(cache, 0, j + 1);
      if (j == 0) {
        riProduct = hamilton::quatPlus(cache.getLocalStartPoint());
      } else {
        riProduct =
            hamilton::quatPlus(hamilton::qplus(cache.getLocalStartPoint(),
                                     getRiQuaternionProduct(cache, 1, j + 1)));
      }
      if (j + 2 != n)
        riProduct *= hamilton::quatOPlus(getRiQuaternionProduct(cache, j + 2, n));
      block -= riProduct * riQuaternionJacobian;
    }
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::evalJacobian(
    angular_jacobian_t &jacobian) const {
  const int splineOrder = this->_spline.getSplineOrder(),
            dim = this->_spline.getManifold().getDimension();
  if (jacobian.rows() != dim || jacobian.cols() != dim * splineOrder)
    jacobian.resize(dim, dim * splineOrder);

  const auto &geo = this->_spline.getManifold();

  auto range = this->getRange();
  const scalar_t *lastControlVertex = range->front();
  point_t res = Eigen::Map<const point_t>(lastControlVertex, range->kPointSize, 1);

  min_matrix_t J_helper;
  J_helper.setIdentity();

  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  for (int i = 0; i < splineOrder - 1; i++) {
    auto block = jacobian.block(0, i * dim, dim, dim);
    point_t p0 = Eigen::Map<const point_t>(lastControlVertex, range->kPointSize, 1);

    const scalar_t *nextControlVertex = range->next();
    tangent_vector_t delta;
    Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
    geo.logInto(lastCV, nextCV, delta);

    tangent_vector_t kdelta = delta * coeff[i + 1];

    min_matrix_t Jl_inv_delta = hamilton::logDiffMat(delta);
    min_matrix_t Jl_k_delta = hamilton::expDiffMat(kdelta);
    block = J_helper;
    J_helper = coeff[i + 1] * hamilton::quat2r(res) * Jl_k_delta * Jl_inv_delta *
               hamilton::quat2r(geo.invert(p0));
    block -= J_helper;

    geo.expInto(res, kdelta, res);
    lastControlVertex = nextControlVertex;
  }
  jacobian.block(0, (splineOrder - 1) * dim, dim, dim) = J_helper;
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::
    evalAngularVelocityLocalJacobian(angular_jacobian_t &jacobian) const {
  const int splineOrder = this->_spline.getSplineOrder();
  constexpr int dim = 3;
  if (jacobian.rows() != dim || jacobian.cols() != dim * splineOrder)
    jacobian.resize(dim, dim * splineOrder);
  const int DEG = splineOrder - 1;
  const auto &geo = this->_spline.getManifold();

  auto range = this->getRange();
  const scalar_t *lastControlVertex = range->back();
  const scalar_t *currentControlVertex = lastControlVertex;
  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);

  tangent_vector_t delta_vec[splineOrder - 1];
  min_matrix_t R_tmp[splineOrder - 1];
  point_t accum = point_t::Zero();
  accum[3] = 1.0;
  point_t exp_k_delta[splineOrder - 1];

  min_matrix_t Jr_delta_inv[splineOrder - 1];
  min_matrix_t Jr_kdelta[splineOrder - 1];

  for (int i = DEG - 1; i >= 0; i--) {
    currentControlVertex = range->previous();

    Eigen::Map<const point_t> p0(currentControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> p1(lastControlVertex, range->kPointSize, 1);

    geo.logInto(p0, p1, delta_vec[i]);

    Jr_delta_inv[i] = hamilton::logDiffMat<scalar_t>(-delta_vec[i]);
    Jr_delta_inv[i] *= hamilton::quat2r(hamilton::quatInv(p1));

    tangent_vector_t k_delta = coeff[i + 1] * delta_vec[i];
    Jr_kdelta[i] = hamilton::expDiffMat(k_delta);

    R_tmp[i] = hamilton::quat2r(accum);
    exp_k_delta[i] = geo.expAtId(-k_delta);
    accum = hamilton::qplus(accum, exp_k_delta[i]);
    lastControlVertex = currentControlVertex;
  }

  min_matrix_t d_vel_d_delta[splineOrder - 1];

  d_vel_d_delta[0] = dcoeff[1] * R_tmp[0] * Jr_delta_inv[0];
  tangent_vector_t rot_vel = delta_vec[0] * dcoeff[1];
  for (int i = 1; i < DEG; i++) {
    d_vel_d_delta[i] = R_tmp[i - 1] * sm::kinematics::crossMx(rot_vel) *
                           Jr_kdelta[i] * coeff[i + 1] +
                       R_tmp[i] * dcoeff[i + 1];
    d_vel_d_delta[i] *= Jr_delta_inv[i];

    rot_vel = hamilton::quatRotate(exp_k_delta[i], rot_vel) +
              delta_vec[i] * dcoeff[i + 1];
  }

  jacobian.setZero();
  for (int i = 0; i < DEG; i++) {
    jacobian.template block<dim, dim>(0, i * dim) -= d_vel_d_delta[i];
    jacobian.template block<dim, dim>(0, (i + 1) * dim) += d_vel_d_delta[i];
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::
    evalAngularAccelerationLocalJacobian(angular_jacobian_t &jacobian) const {
  const int SplineOrder = this->_spline.getSplineOrder(),
            dim = this->_spline.getManifold().getDimension();
  if (jacobian.rows() != dim || jacobian.cols() != dim * SplineOrder)
    jacobian.resize(dim, dim * SplineOrder);

  const auto &geo = this->_spline.getManifold();

  std::shared_ptr<VertexRange<scalar_t>> range = this->getRange();
  const scalar_t *lastControlVertex = range->front();

  tangent_vector_t delta_vec[SplineOrder - 1];
  min_matrix_t exp_k_delta[SplineOrder - 1];
  min_matrix_t Jr_inv_delta[SplineOrder - 1];
  min_matrix_t Jr_k_delta[SplineOrder - 1];

  SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  SplineOrderVector ddcoeff = this->getLocalCumulativeBi(2);

  tangent_vector_t rot_vel;
  rot_vel.setZero();
  tangent_vector_t rot_acc;
  rot_acc.setZero();
  tangent_vector_t rot_vel_arr[SplineOrder - 1];
  tangent_vector_t rot_acc_arr[SplineOrder - 1];
  for (int i = 0; i < SplineOrder - 1; i++) {
    const scalar_t *nextControlVertex = range->next();
    Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
    Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
    geo.logInto(lastCV, nextCV, delta_vec[i]);

    Jr_inv_delta[i] = hamilton::logDiffMat<scalar_t>(-delta_vec[i]);
    Jr_inv_delta[i] *= hamilton::quat2r(hamilton::quatInv(nextCV));

    tangent_vector_t kdelta = coeff[i + 1] * delta_vec[i];
    Jr_k_delta[i] = hamilton::expDiffMat(kdelta);

    exp_k_delta[i] = hamilton::quat2r(geo.expAtId(-kdelta));

    rot_vel = exp_k_delta[i] * rot_vel;
    tangent_vector_t vel_current = dcoeff[i + 1] * delta_vec[i];
    rot_vel += vel_current;

    rot_acc = exp_k_delta[i] * rot_acc;
    rot_acc += ddcoeff[i + 1] * delta_vec[i] + rot_vel.cross(vel_current);

    rot_vel_arr[i] = rot_vel;
    rot_acc_arr[i] = rot_acc;

    lastControlVertex = nextControlVertex;
  }

  min_matrix_t d_vel_d_delta[SplineOrder - 1];
  min_matrix_t d_accel_d_delta[SplineOrder - 1];

  d_vel_d_delta[SplineOrder - 2] =
      coeff[SplineOrder - 1] * exp_k_delta[SplineOrder - 2] *
          sm::kinematics::crossMx(rot_vel_arr[SplineOrder - 3]) *
          Jr_k_delta[SplineOrder - 2] +
      min_matrix_t::Identity() * dcoeff[SplineOrder - 1];

  d_accel_d_delta[SplineOrder - 2] =
      coeff[SplineOrder - 1] * exp_k_delta[SplineOrder - 2] *
          sm::kinematics::crossMx(rot_acc_arr[SplineOrder - 3]) *
          Jr_k_delta[SplineOrder - 2] +
      min_matrix_t::Identity() * ddcoeff[SplineOrder - 1] +
      dcoeff[SplineOrder - 1] *
          (sm::kinematics::crossMx(rot_vel_arr[SplineOrder - 2]) -
           sm::kinematics::crossMx(delta_vec[SplineOrder - 2]) *
               d_vel_d_delta[SplineOrder - 2]);

  min_matrix_t pj;
  pj.setIdentity();
  tangent_vector_t sj;
  sj.setZero();

  for (int i = SplineOrder - 3; i >= 0; i--) {
    sj += dcoeff[i + 2] * pj * delta_vec[i + 1];
    pj *= exp_k_delta[i + 1];

    d_vel_d_delta[i] = min_matrix_t::Identity() * dcoeff[i + 1];
    if (i >= 1) {
      d_vel_d_delta[i] += coeff[i + 1] * exp_k_delta[i] *
                          sm::kinematics::crossMx(rot_vel_arr[i - 1]) *
                          Jr_k_delta[i];
    }

    d_accel_d_delta[i] =
        min_matrix_t::Identity() * ddcoeff[i + 1] +
        dcoeff[i + 1] *
            (sm::kinematics::crossMx(rot_vel_arr[i]) -
             sm::kinematics::crossMx(delta_vec[i]) * d_vel_d_delta[i]);
    if (i >= 1) {
      d_accel_d_delta[i] += coeff[i + 1] * exp_k_delta[i] *
                            sm::kinematics::crossMx(rot_acc_arr[i - 1]) *
                            Jr_k_delta[i];
    }

    d_vel_d_delta[i] = pj * d_vel_d_delta[i];
    d_accel_d_delta[i] = pj * d_accel_d_delta[i] -
                         sm::kinematics::crossMx(sj) * d_vel_d_delta[i];
  }
  jacobian.setZero();
  for (int i = 0; i < SplineOrder - 1; i++) {
    min_matrix_t val = d_accel_d_delta[i] * Jr_inv_delta[i];
    jacobian.block(0, i * dim, dim, dim) -= val;

    jacobian.block(0, (i + 1) * dim, dim, dim) += val;
  }
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
template <int IDerivativeOrder>
void _CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularDerivativeJacobian(
    angular_jacobian_t &jacobian) const {
    static_assert(
        IDerivativeOrder <= IMaximalDerivativeOrder,
        "You have to set the evaluator's IMaximalDerivativeOrder template "
        "argument to at least the requested angular derivative's order!");
    point_t d = evalD(IDerivativeOrder);
    Eigen::Vector3d deps = hamilton::qeps(d);
    point_t v = this->eval();
    Eigen::Vector3d veps = hamilton::qeps(v);

    int dim = this->_spline.getDimension(),
        splineOrder = this->_spline.getSplineOrder(),
        pointSize = this->_spline.getPointSize();
    full_jacobian_t qJac(pointSize, dim * splineOrder),
        dqJac(pointSize, dim * splineOrder);
    evalJacobian(IDerivativeOrder, dqJac);

    const auto depsJac = dqJac.block(0, 0, dim, splineOrder * dim);
    const auto etaDJac = dqJac.block(dim, 0, 1, splineOrder * dim);

    evalJacobian(0, qJac);
    const auto vepsJac = qJac.block(0, 0, dim, splineOrder * dim);
    const auto etaJac = qJac.block(dim, 0, 1, splineOrder * dim);

    // TODO optimize : move the factor 2 to the d and v terms to save a big matrix
    // scaling
    //				return 2 * (hamilton::qeta(v) * deps - hamilton::qeta(d) * veps -
    //            veps.cross(deps));
    jacobian = 2 * (deps * etaJac + hamilton::qeta(v) * depsJac - veps * etaDJac -
                    hamilton::qeta(d) * vepsJac - sm::kinematics::crossMx(veps) * depsJac +
                    sm::kinematics::crossMx(deps) * vepsJac);
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline void
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularVelocityJacobian(
    angular_jacobian_t &jacobian) const {
  evalAngularDerivativeJacobian<1>(jacobian);
}

_TEMPLATE
template <int IMaximalDerivativeOrder>
inline void
_CLASS::Evaluator<IMaximalDerivativeOrder>::evalAngularAccelerationJacobian(
    angular_jacobian_t &jacobian) const {
  evalAngularDerivativeJacobian<2>(jacobian);
}

_TEMPLATE
template <typename ScalarJet, int IMaximalDerivativeOrder>
_CLASS::EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::EvaluatorJet(
    const spline_t &spline, const ScalarJet &t, ScalarJet const *const *parameters,
    typename parent_t::SegmentConstIterator firstUsedSegment, int numVertices)
    : parent_t::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>(
          spline, t, parameters, firstUsedSegment, numVertices) {}

_TEMPLATE
template <typename ScalarJet, int IMaximalDerivativeOrder>
inline typename _CLASS::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::TangentVectorJet
_CLASS::EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::evalAngularVelocityLocal() const {
  TangentVectorJet rot_vel;
  // SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  // SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  // const int  splineOrder = this->_spline.getSplineOrder();

  // const auto &geo = this->_spline.getManifold();
  // auto range = this->getRange();
  // const scalar_t *lastControlVertex = range->front();

  // tangent_vector_t rot_vel;
  // rot_vel.setZero();

  // for (int i = 0; i < splineOrder - 1; i++) {
  //   const scalar_t *nextControlVertex = range->next();
  //   tangent_vector_t delta;
  //   Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
  //   Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
  //   geo.logInto(lastCV, nextCV, delta);
  //   rot_vel = hamilton::quatRotate(geo.expAtId(-delta * coeff[i + 1]), rot_vel);
  //   rot_vel += delta * dcoeff[i + 1];
  //   lastControlVertex = nextControlVertex;
  // }
  return rot_vel;
}


_TEMPLATE
template <typename ScalarJet, int IMaximalDerivativeOrder>
inline typename _CLASS::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::TangentVectorJet
_CLASS::EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::evalAngularAccelerationLocal()
    const {
  TangentVectorJet rot_accel;

  // SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  // SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  // SplineOrderVector ddcoeff = this->getLocalCumulativeBi(2);
  // const int splineOrder = this->_spline.getSplineOrder();

  // const auto &geo = this->_spline.getManifold();
  // auto range = this->getRange();
  // const scalar_t *lastControlVertex = range->front();

  // tangent_vector_t rot_vel;
  // rot_vel.setZero();
  // tangent_vector_t rot_accel;
  // rot_accel.setZero();

  // for (int i = 0; i < splineOrder - 1; i++) {
  //   const scalar_t *nextControlVertex = range->next();
  //   tangent_vector_t delta;
  //   Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
  //   Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
  //   geo.logInto(lastCV, nextCV, delta);
  //   point_t rot = geo.expAtId(-delta * coeff[i + 1]);
  //   rot_vel = hamilton::quatRotate(rot, rot_vel);
  //   tangent_vector_t vel_current = delta * dcoeff[i + 1];
  //   rot_vel += vel_current;

  //   rot_accel = hamilton::quatRotate(rot, rot_accel);
  //   rot_accel += delta * ddcoeff[i + 1] + rot_vel.cross(vel_current);
  //   lastControlVertex = nextControlVertex;
  // }
  return rot_accel;
}

_TEMPLATE
template <typename ScalarJet, int IMaximalDerivativeOrder>
inline typename _CLASS::template EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::TangentVectorJet
_CLASS::EvaluatorJet<ScalarJet, IMaximalDerivativeOrder>::evalJerkLocal() const {
  TangentVectorJet rot_jerk;

  // SplineOrderVector coeff = this->getLocalCumulativeBi(0);
  // SplineOrderVector dcoeff = this->getLocalCumulativeBi(1);
  // SplineOrderVector ddcoeff = this->getLocalCumulativeBi(2);
  // SplineOrderVector dddcoeff = this->getLocalCumulativeBi(3);
  // const int splineOrder = this->_spline.getSplineOrder();

  // const auto &geo = this->_spline.getManifold();
  // auto range = this->getRange();
  // const scalar_t *lastControlVertex = range->front();

  // tangent_vector_t rot_vel;
  // rot_vel.setZero();
  // tangent_vector_t rot_accel;
  // rot_accel.setZero();
  // tangent_vector_t rot_jerk;
  // rot_jerk.setZero();

  // for (int i = 0; i < splineOrder - 1; i++) {
  //   const scalar_t *nextControlVertex = range->next();
  //   tangent_vector_t delta;
  //   Eigen::Map<const point_t> lastCV(lastControlVertex, range->kPointSize, 1);
  //   Eigen::Map<const point_t> nextCV(nextControlVertex, range->kPointSize, 1);
  //   geo.logInto(lastCV, nextCV, delta);

  //   point_t rot = geo.expAtId(-delta * coeff[i + 1]);
  //   rot_vel = hamilton::quatRotate(rot, rot_vel);
  //   tangent_vector_t vel_current = dcoeff[i + 1] * delta;
  //   rot_vel += vel_current;

  //   rot_accel = hamilton::quatRotate(rot, rot_accel);
  //   tangent_vector_t rot_vel_cross_vel_current = rot_vel.cross(vel_current);
  //   rot_accel += ddcoeff[i + 1] * delta + rot_vel_cross_vel_current;

  //   rot_jerk = hamilton::quatRotate(rot, rot_jerk);
  //   rot_jerk += dddcoeff[i + 1] * delta +
  //               (ddcoeff[i + 1] * rot_vel + 2 * dcoeff[i + 1] * rot_accel -
  //                dcoeff[i + 1] * rot_vel_cross_vel_current)
  //                   .cross(delta);
  //   lastControlVertex = nextControlVertex;
  // }
  return rot_jerk;
}

#undef _CLASS
#undef _TEMPLATE
} // namespace bsplines
