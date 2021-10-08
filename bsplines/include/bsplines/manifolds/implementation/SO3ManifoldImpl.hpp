/*
 * SO3ManifoldImpl.hpp
 *
 *  Created on: Oct 5, 2021
 *      Author: jhuai
 */

#include <sophus/so3.hpp>
#include <bsplines/hamilton_quaternion.h>

namespace manifolds {

#define _TEMPLATE template <typename TScalar, typename TConfigurationDerived>
#define _CLASS DiffManifold<SO3ManifoldConf<TScalar>, TConfigurationDerived>

_TEMPLATE
inline void _CLASS::multInto(const point_t &a, const point_t &b,
                             point_t &result) {
  Eigen::Map<Eigen::Quaternion<TScalar>> r(result.data());
  Eigen::Map<const Eigen::Quaternion<TScalar>> sa(a.data());
  Eigen::Map<const Eigen::Quaternion<TScalar>> sb(b.data());
  r = sa * sb;
}

_TEMPLATE
inline typename _CLASS::dmatrix_point2point_t
_CLASS::dMultL(const point_t &mult, bool oppositeMult) const {
//  return !oppositeMult ? ::sm::kinematics::quatPlus(mult)
//                       : ::sm::kinematics::quatOPlus(mult);
  return !oppositeMult ? hamilton::quatPlus(mult)
                       : hamilton::quatOPlus(mult);
}

_TEMPLATE
inline void _CLASS::invertInto(const point_t &p, point_t &result) const {
  Eigen::Map<const Eigen::Quaternion<TScalar>> sp(p.data());
  Eigen::Map<Eigen::Quaternion<TScalar>> r(result.data());
  r = sp.inverse();
}

_TEMPLATE
inline void _CLASS::logAtIdInto(const point_t &to, tangent_vector_t &result) {
  result = logAtId(to);
}

_TEMPLATE
inline typename _CLASS::tangent_vector_t _CLASS::logAtId(const point_t &to) {
  return hamilton::quat2AxisAngle(to);
}

_TEMPLATE
inline typename _CLASS::point_t _CLASS::expAtId(const tangent_vector_t &vec) {
  return hamilton::axisAngle2quat(vec);
}

_TEMPLATE
inline void _CLASS::expAtIdInto(const tangent_vector_t &vec, point_t &result) {
  result = expAtId(vec);
}

_TEMPLATE
inline void _CLASS::getIdentityInto(point_t &result) {
  Eigen::Map<Eigen::Quaternion<TScalar>> r(result.data());
  r.setIdentity();
}

_TEMPLATE
inline const typename _CLASS::dmatrix_t &_CLASS::V() {
  static const Eigen::Matrix<TScalar, 4, 3> V = 0.5 * Eigen::Matrix<TScalar, 4, 3>::Identity();
  return V;
}

_TEMPLATE
inline Eigen::Matrix3d _CLASS::S(const tangent_vector_t &vec) {
  return hamilton::expDiffMat(vec);
}

_TEMPLATE
inline Eigen::Matrix3d _CLASS::LByVec(const tangent_vector_t &vec) {
  return hamilton::logDiffMat(vec);
}

_TEMPLATE
void _CLASS::dlogAtIdInto(const point_t &to,
                          dmatrix_transposed_t &result) const {
  SM_THROW(std::runtime_error, "Not Implemented");
//  result = ::sm::kinematics::quatLogJacobian2(to);
}

_TEMPLATE
inline void _CLASS::dexpAtIdInto(const tangent_vector_t &vec,
                                 dmatrix_t &result) const {
//  result = ::sm::kinematics::quatExpJacobian(vec);
  result = Sophus::SO3<TScalar>::Dx_exp_x(vec);
}

_TEMPLATE
bool _CLASS::isInManifold(const point_t &pt) {
  return fabs(pt.norm() - 1) < fabs(1E-9);
}

_TEMPLATE
void _CLASS::projectIntoManifold(point_t &pt) {
  SM_ASSERT_GT_DBG(
      std::runtime_error, pt.norm(), 1E-3,
      "This quaternion cannot be projected into the unit quaternions: " << pt);
  pt /= pt.norm();
}

_TEMPLATE
void _CLASS::randomizePoint(point_t &pt) {
  double norm;
  do { // TODO improve : realize uniform distribution on S3
    pt = 5 * (Eigen::Vector4d::Random() * 2 - Eigen::Vector4d::Ones());
  } while ((norm = pt.norm()) < 1e-10);
  pt /= norm;

  //  Alternative approach.
  //  pt = expAtId(Eigen::Matrix<TScalar, 3, 1>::Random() * M_PI / 2);
}

#undef _TEMPLATE
#undef _CLASS
} // namespace manifolds
