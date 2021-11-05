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
#include "ceres/ceres.h"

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

class SO3BSplineRelMotion : public ::ceres::SizedCostFunction<3, 4, 4> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  
  typedef ::ceres::CostFunction base_t;

  virtual ~SO3BSplineRelMotion() {}

  SO3BSplineRelMotion();

  SO3BSplineRelMotion(const Eigen::Quaterniond &measured_q_AB);

  bool Evaluate(double const *const *parameters, double *residuals,
                double **jacobians) const final;

private:
  Eigen::Quaterniond measured_q_AB_;
};


} // namespace bsplines

#endif /* SO3_REL_MOTION_HPP */
