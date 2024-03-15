#ifndef BSPLINES_CERES_CT_MAP_H
#define BSPLINES_CERES_CT_MAP_H

#include <unordered_map>

#include <ceres/manifold.h>
#include <ceres/problem.h>

#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SO3BSpline.hpp>

#include <bsplines_ceres/ReprojectionFactors.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/PriorFactors.h>
#include <bsplines_ceres/RelativeError.h>

namespace bsplines {
namespace ceres {
namespace CTMap { // continuous time mapping
  static constexpr int MySplineOrder = 5;
  typedef bsplines::EuclideanBSpline<MySplineOrder, 3, bsplines::NsecTimePolicy>::TYPE R3Spline;
  typedef bsplines::SO3BSpline<MySplineOrder, bsplines::NsecTimePolicy>::TYPE SO3Spline;
  typedef bsplines::NsecTimePolicy::time_t time_t;
  typedef bsplines::NsecTimePolicy::duration_t duration_t;

  using ReprojectionT = ReprojectionFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using HPReprojectionT = HPReprojectionFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using AccelConstBiasFactorT = AccelConstBiasFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using GyroConstBiasFactorT = GyroConstBiasFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using R3PriorT = RnSplinePrior<MySplineOrder, 3, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using SO3PriorT = SO3SplinePrior<MySplineOrder, bsplines::NsecTimePolicy>;
}  // namespace CTMap
}  // namespace ceres
}  // namespace bsplines

#endif