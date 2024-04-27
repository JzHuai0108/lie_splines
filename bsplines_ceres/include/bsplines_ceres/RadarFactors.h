/**
 * @file   RadarFactors.hpp
 * @author Jianzhu Huai
 * @date   April 26 2024
 *
 * @brief  The ceres solver error terms for radar observations based on R3 and SO3 b splines.
 */

#ifndef RADAR_FACTORS_HPP
#define RADAR_FACTORS_HPP

#include <ceres/dynamic_cost_function.h>
#include <ceres/loss_function.h>
#include <ceres/manifold.h>

#include <Eigen/Geometry>

#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"

namespace bsplines {
namespace ceres {
/**
 * @brief radar ego velocity measurement
 */
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy>
class EgoVelocityFactor {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    typedef double TScalar;
    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy, TScalar> so3spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy,TScalar> r3spline_t;

    virtual ~EgoVelocityFactor() {}

    EgoVelocityFactor(time_t measurementTime,
                  const Eigen::Matrix<double, 3, 1> &meas,
                  const Eigen::Matrix<double, 3, 1> &sigmas,
                  const so3spline_t &so3spline, const r3spline_t &r3spline)
        : measurementTime_(measurementTime), meas_(meas), sigmas_(sigmas),
          so3spline_(so3spline), r3spline_(r3spline) {}

    void setControlVertexRange(const std::pair<typename so3spline_t::SegmentConstIterator, 
                  typename so3spline_t::SegmentConstIterator> &rangeSO3,
              const std::pair<typename r3spline_t::SegmentConstIterator,
                  typename r3spline_t::SegmentConstIterator> &rangeT, size_t totalBlocks) {
        firstVertexItSO3_ = rangeSO3.first;
        firstVertexItEu_ = rangeT.first;
        numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
        numTranslationControlPoints_ = std::distance(rangeT.first, rangeT.second);
        sensorParameterIndex_ = numRotationControlPoints_ + numTranslationControlPoints_;
        totalParameterBlocks_ = totalBlocks;
    }

    /**
     * @brief ceres operator() to compute the residuals
     * @param parameters the parameters to be optimized.
     * memory layout: the so3 spline control points, the r3 spline control points, q_BR, p_BR, td_BR
     * @param residuals the residuals to be computed. 
     */
    template <typename JScalar>
    bool operator() (JScalar const *const *parameters, JScalar *residuals) const {
        Eigen::Map<const Eigen::Quaternion<JScalar>> q_BR(parameters[sensorParameterIndex_]);
        Eigen::Map<const Eigen::Matrix<JScalar, 3, 1>> p_BR(parameters[sensorParameterIndex_ + 1]);
        JScalar stime(parameters[sensorParameterIndex_ + 2][0]);
        JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
        auto result = so3spline_.template clampTimeJet(mtime + stime);
        JScalar clampedTime = result.first;
    //    bool validTime = result.second;
        auto evaluator = so3spline_.template getEvaluatorJetAt<JScalar, 1>(
            clampedTime, parameters, firstVertexItSO3_, numRotationControlPoints_);
        Eigen::Matrix<JScalar, 4, 1> R = evaluator.eval();
        Eigen::Map<Eigen::Quaternion<JScalar>> q_WB(R.data());
        Eigen::Matrix<JScalar, 3, 1> omegaB = evaluator.evalAngularVelocityLocal();
        auto evaluatorT = r3spline_.template getEvaluatorJetAt<JScalar, 1>(
            clampedTime, parameters + numRotationControlPoints_, firstVertexItEu_, numTranslationControlPoints_);
        Eigen::Matrix<JScalar, 3, 1> v_WB = evaluatorT.evalD(1);
        Eigen::Map<Eigen::Matrix<JScalar, 3, 1>> res(residuals);
        res = q_BR.inverse() * (q_WB.inverse() * v_WB + omegaB.cross(p_BR)) - meas_.template cast<JScalar>();
        res = res.cwiseQuotient(sigmas_.template cast<JScalar>());
        return true;
    }

private:
    time_t measurementTime_; // time of measurement in sensor clock.
    Eigen::Matrix<TScalar, 3, 1> meas_; // radar ego velocity R_v_WR
    Eigen::Matrix<TScalar, 3, 1> sigmas_; // velocity sigmas
    const so3spline_t &so3spline_; // shared ptr to the SO3 Bspline.
    const r3spline_t &r3spline_; // shared ptr to the radar ego velocity Bspline.
    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;

    // the first SO3 spline control vertex in the parameters passed to this cost function
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;

    // the first rd spline control vertex in the parameters passed to this cost function
    typename r3spline_t::SegmentConstIterator firstVertexItEu_;

    size_t sensorParameterIndex_; // start index of the first sensor parameter block, q_BR
    size_t totalParameterBlocks_;
};

}  // namespace ceres
}  // namespace bsplines

#endif