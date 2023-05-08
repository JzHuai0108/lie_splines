/*
 * SO3Manifold.hpp
 *
 *  Created on: Oct 5, 2021
 *      Author: jhuai
 */

#ifndef SO3_MANIFOLD_HPP_
#define SO3_MANIFOLD_HPP_

#include "LieGroup.hpp"
#include <limits>

namespace manifolds {
/**
 * SO3 Manifold configuration.
 * dimension 3 is the tangent space dimension.
 * pointsize 4 since a SO3 element is represented by a 4-element Eigen unit quaternion.
 */
template <typename TScalar = double>
struct SO3ManifoldConf : public LieGroupConf<3, 4, TScalar> {
  typedef LieGroupConf<3, 4, TScalar> ParentConf;
  typedef DiffManifold<ParentConf> ParentManifold;
  typedef SO3ManifoldConf Conf;
  typedef DiffManifold<Conf> Manifold;

  typename ParentConf::Dimension getDimension() const {
    return ParentConf::Dimension::VALUE;
  }
  typename ParentConf::PointSize getPointSize() const {
    return ParentConf::PointSize::VALUE;
  }
};

template <typename TScalar, typename TConfigurationDerived>
class DiffManifold<SO3ManifoldConf<TScalar>, TConfigurationDerived>
    : public DiffManifold<typename SO3ManifoldConf<TScalar>::ParentConf,
                          TConfigurationDerived> {
public:
  typedef DiffManifold<typename SO3ManifoldConf<TScalar>::ParentConf,
                       TConfigurationDerived>
      parent_t;
  typedef TConfigurationDerived configuration_t;
  typedef internal::DiffManifoldConfigurationTypeTrait<configuration_t> Types;
  typedef typename Types::scalar_t scalar_t;
  typedef typename Types::point_t point_t;
  typedef typename Types::tangent_vector_t tangent_vector_t;
  typedef typename Types::dmatrix_t dmatrix_t;
  typedef typename Types::dmatrix_transposed_t dmatrix_transposed_t;
  typedef typename Types::dmatrix_point2point_t dmatrix_point2point_t;
  using parent_t::_configuration;

  DiffManifold(configuration_t configuration) : parent_t(configuration){};
  DiffManifold() : parent_t(configuration_t()){};
  template <typename ScalarJet>
  DiffManifold<SO3ManifoldConf<ScalarJet>, SO3ManifoldConf<ScalarJet>> cast() const {
     SO3ManifoldConf<ScalarJet> config;
     return DiffManifold<SO3ManifoldConf<ScalarJet>, SO3ManifoldConf<ScalarJet>>(config);
  }

  static const dmatrix_t &V();
  static Eigen::Matrix3d S(const tangent_vector_t &vec);
  static Eigen::Matrix3d LByVec(const tangent_vector_t &vec);

  static void getIdentityInto(point_t &pt);
  static bool isInManifold(const point_t &pt);
  static void projectIntoManifold(point_t &pt);
  static void randomizePoint(point_t &pt);

  static void multInto(const point_t &a, const point_t &b, point_t &result);
  inline dmatrix_point2point_t dMultL(const point_t &mult,
                                      bool oppositeMult) const;
  inline void invertInto(const point_t &p, point_t &result) const;

  /**
   * @brief expAtIdInto
   * @param vec a rotation represented by the AxisAngle expression, i.e.,
   * rotation vector.
   * @param result the quaternion for the rotation.
   */
  static void expAtIdInto(const tangent_vector_t &vec, point_t &result);
  static point_t expAtId(const tangent_vector_t &vec);
  void dexpAtIdInto(const tangent_vector_t &vec, dmatrix_t &result) const;

  /**
   * @brief logAtIdInto
   * @param to the rotation represented by a quaternion
   * @param result the AxisAngle expression for the rotation.
   */
  static void logAtIdInto(const point_t &to, tangent_vector_t &result);
  static tangent_vector_t logAtId(const point_t &to);
  void dlogAtIdInto(const point_t &to, dmatrix_transposed_t &result) const;
};
} // namespace manifolds

#include "implementation/SO3ManifoldImpl.hpp"
#endif /* SO3_MANIFOLD_HPP_ */
