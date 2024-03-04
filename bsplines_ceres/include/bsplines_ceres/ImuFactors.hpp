/**
 * @file   ImuFactors.hpp
 * @author ShangJia Liu, Jianzhu Huai
 * @date   April 3 2023, Dec 6 2023
 *
 * @brief  The IMU factors ceres solver error term based on SO3 b splines.
 *
 *
 */

#ifndef IMUFACTORS_HPP
#define IMUFACTORS_HPP

#include <ceres/dynamic_cost_function.h>
#include <ceres/loss_function.h>
#include <ceres/manifold.h>

#include <Eigen/Geometry>

#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"

namespace bsplines {
namespace ceres {

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class AccelFactor : public ::ceres::DynamicCostFunction {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> so3spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy,TScalar> rdspline_t;
    static constexpr int BiasSplineOrder = 4;
    typedef bsplines::EuclideanBSpline<BiasSplineOrder, 6, TTimePolicy,TScalar> biasspline_t;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~AccelFactor() {}

    /**
     * @brief AccelFactor
     * @param measurementTime
     * @param measured_a
     * @param imuNoiseSigmas accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
     */
    AccelFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a,const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
                const so3spline_t &spline, const rdspline_t &euspline,
                const biasspline_t &bspline, ::ceres::Manifold *rotationManifold, TScalar gravity_mag):
        measurementTime_(measurementTime),measured_a_(measured_a),
        imuNoiseSigmas_(imuNoiseSigmas), spline_(spline),euspline_(euspline),biaspline_(bspline),
        rotationManifold_(rotationManifold), gravity_mag_(gravity_mag) {
        computeSqrtInfo();
    }

    void computeSqrtInfo() {
        double acc_noise_density = imuNoiseSigmas_[0];
        double imu_frequency = 200;
        double sigma2 = acc_noise_density * acc_noise_density * imu_frequency; // discrete noise covariance.
        Eigen::Matrix<TScalar, 3, 3> covariance;
        covariance.setIdentity();
        covariance(0, 0) = sigma2;
        covariance(1, 1) = sigma2;
        covariance(2, 2) = sigma2;
        Eigen::Matrix<TScalar, 3, 3> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 3, 3>> lltofinformation(information);
        sqrtInfo_ = lltofinformation.matrixL().transpose();
    }

    Eigen::Matrix<TScalar,3,1> unwhitenError(const Eigen::Matrix<TScalar,3,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
    }

    void setControlVertexRange(const std::pair<typename so3spline_t::SegmentConstIterator, 
                typename so3spline_t::SegmentConstIterator> &rangeSO3,
            const std::pair<typename rdspline_t::SegmentConstIterator,
                typename rdspline_t::SegmentConstIterator> &rangeT,
            const std::pair<typename biasspline_t::SegmentConstIterator,
                typename biasspline_t::SegmentConstIterator> &rangeB,
            size_t totalBlocks) {
        firstVertexItSO3_ = rangeSO3.first; 
        firstVertexItEu_ = rangeT.first;
        firstVertexItBias_ = rangeB.first;
        numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
        numTranslationControlPoints_ = std::distance(rangeT.first, rangeT.second);
        numBiasControlPoints_ = std::distance(rangeB.first, rangeB.second);
        totalParamBlocks_ = totalBlocks;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout: rotation spline blocks, translation spline blocks, bias spline blocks
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const override {
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        // bool isvalidtime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<0>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorT = euspline_.template getEvaluatorAt<2>(clampedTime,parameters+numRotationControlPoints_,firstVertexItEu_,numTranslationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<0>(clampedTime,parameters+numRotationControlPoints_+numTranslationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        Eigen::Map<const Eigen::Matrix<TScalar,3,1>> unitgW(parameters[totalParamBlocks_-1]);
        typename biasspline_t::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> accbias = bias.template tail<3>();
        typename so3spline_t::point_t R = evaluatorR.eval();
        typename rdspline_t::point_t a_wb = evaluatorT.evalD(2);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        Eigen::Matrix<TScalar,3,1> gW = gravity_mag_ * unitgW;
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - gW) + accbias;
        res = predicted_a - measured_a_;
        res = sqrtInfo_ * res;

        if(jacobians){
            // rotation
            int i = 0;
            int numControlVerticesR = numRotationControlPoints_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }

            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacs;
            evaluatorR.evalJacobian(jacs);
            Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - gW;
            Eigen::Matrix3d skewacc = sm::kinematics::crossMx(acc_tmp);
            Eigen::Matrix<TScalar,3,3> da_dtheta_wb = R_WB.transpose()*skewacc;
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);

                    Eigen::Matrix<TScalar,3,3> j = sqrtInfo_ * da_dtheta_wb * jacs.template block<3,3>(0,3*k);

                    Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
                    rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
                    jR2 = j * minusJac;
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesR, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            // translation
            int firstRelevantIndexT = std::distance(
                        firstVertexItEu_,evaluatorT.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexT, 0, "First parameter should be used when time offset is not considered!");

            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT1(
                                jacobians[i]);
                    jT1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsT;
            evaluatorT.evalJacobian(2, jacsT);
            k = 0;
            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_ + ISplineOrder; ++i,++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT2(
                                jacobians[i]);
                    jT2 = sqrtInfo_ * R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, (int)(numRotationControlPoints_ + numTranslationControlPoints_),
                         "Last parameter should also be used when time offset is not considered!");
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_); ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT3(
                                jacobians[i]);
                    jT3.setZero();
                }
            }

            // bias
            Eigen::Matrix<TScalar,6,6*BiasSplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            k = 0;
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_ + BiasSplineOrder); ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = sqrtInfo_ * jacsB.template block<3,6>(3,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 2 + BiasSplineOrder, "Inconsistent number of parameters!");

            // gravity direction
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jG(
                            jacobians[i]);
                jG = - sqrtInfo_ * R_WB.transpose() * gravity_mag_; // ambient space Jacobian.
            }
        }
        return true;
    }

    void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                                 TScalar **jacobians) const {
        Evaluate(parameters, residuals, nullptr);
        Eigen::Matrix<TScalar, 3, 1> residuals0 = Eigen::Map<Eigen::Matrix<TScalar, 3, 1>>(residuals);
        Eigen::Matrix<TScalar, 3, 1> residuals1;
        for (size_t i = 0; i < numRotationControlPoints_; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 3, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 3; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 4, 1>> qblock(parameters[i]);
                    Eigen::Matrix<TScalar, 4, 1> oldq = qblock;
                    qblock = hamilton::qplus(hamilton::axisAngle2quat(delta), qblock);
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jR.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    qblock = oldq;
                }
                jR.col(3).setZero();
            }
        }
        for (size_t i = numRotationControlPoints_; i < numRotationControlPoints_ + numTranslationControlPoints_; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jT(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 3, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 3; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> tblock(parameters[i]);
                    Eigen::Matrix<TScalar, 3, 1> oldt = tblock;
                    tblock += delta;
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jT.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    tblock = oldt;
                }
            }
        }
        // bias
        for (size_t i = numRotationControlPoints_ + numTranslationControlPoints_; i < totalParamBlocks_ - 1; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 6, Eigen::RowMajor>> jB(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 6, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 6; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 6, 1>> bblock(parameters[i]);
                    Eigen::Matrix<TScalar, 6, 1> oldb = bblock;
                    bblock += delta;
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jB.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    bblock = oldb;
                }
            }
        }
        // gravity
        if (jacobians[totalParamBlocks_ - 1]) {
            Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jG(
                        jacobians[totalParamBlocks_ - 1]);
            Eigen::Matrix<TScalar, 3, 1> delta;
            delta.setZero();
            for (size_t j = 0; j < 3; ++j) {
                delta[j] = 1e-5;
                Eigen::Map<Eigen::Matrix<TScalar, 3, 1>> gblock(parameters[totalParamBlocks_ - 1]);
                Eigen::Matrix<TScalar, 3, 1> oldg = gblock;
                gblock += delta;
                Evaluate(parameters, residuals1.data(), nullptr);
                jG.col(j) = (residuals1 - residuals0) / 1e-5;
                delta[j] = 0;
                gblock = oldg;
            }
        }
    }

    Eigen::Matrix<TScalar, 3, 1> measurement() const {
        return measured_a_;
    }

protected:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_a_;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas_;
    const so3spline_t & spline_;
    const rdspline_t & euspline_;
    const biasspline_t & biaspline_;  // bg ba
    ::ceres::Manifold *rotationManifold_;
    TScalar gravity_mag_;
    Eigen::Matrix<TScalar,3,3> sqrtInfo_;

    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;
    size_t numBiasControlPoints_;

    // the first control vertex in the parameters passed to this cost function
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;

    // the first EU control vertex parameters passed to this cost function
    typename rdspline_t::SegmentConstIterator firstVertexItEu_;

    typename biasspline_t::SegmentConstIterator firstVertexItBias_;

    size_t totalParamBlocks_;
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class AccelConstBiasFactor : public ::ceres::DynamicCostFunction {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;
    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> so3spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy,TScalar> rdspline_t;
    static constexpr int BiasSplineOrder = 4;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~AccelConstBiasFactor() {}

    /**
     * @brief AccelConstBiasFactor
     * @param measurementTime
     * @param measured_a
     * @param imuNoiseSigmas accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
     */
    AccelConstBiasFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a,
                const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
                const so3spline_t &spline, const rdspline_t &euspline,
                ::ceres::Manifold *rotationManifold, TScalar gravity_mag):
        measurementTime_(measurementTime),measured_a_(measured_a),
        imuNoiseSigmas_(imuNoiseSigmas), spline_(spline),euspline_(euspline),
        rotationManifold_(rotationManifold), gravity_mag_(gravity_mag) {
        computeSqrtInfo();
    }

    void computeSqrtInfo() {
        double acc_noise_density = imuNoiseSigmas_[0];
        double imu_frequency = 200;
        double sigma2 = acc_noise_density * acc_noise_density * imu_frequency; // discrete noise covariance.
        Eigen::Matrix<TScalar, 3, 3> covariance;
        covariance.setIdentity();
        covariance(0, 0) = sigma2;
        covariance(1, 1) = sigma2;
        covariance(2, 2) = sigma2;
        Eigen::Matrix<TScalar, 3, 3> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 3, 3>> lltofinformation(information);
        sqrtInfo_ = lltofinformation.matrixL().transpose();
    }

    Eigen::Matrix<TScalar,3,1> unwhitenError(const Eigen::Matrix<TScalar,3,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
    }

    void setControlVertexRange(const std::pair<typename so3spline_t::SegmentConstIterator,
                typename so3spline_t::SegmentConstIterator> &rangeSO3,
            const std::pair<typename rdspline_t::SegmentConstIterator,
                typename rdspline_t::SegmentConstIterator> &rangeT,
            size_t totalBlocks) {
        firstVertexItSO3_ = rangeSO3.first; 
        firstVertexItEu_ = rangeT.first;
        numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
        numTranslationControlPoints_ = std::distance(rangeT.first, rangeT.second);
        totalParamBlocks_ = totalBlocks;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout: rotation spline blocks, translation spline blocks, bias spline blocks
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const override {
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        // bool isvalidtime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<0>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorT = euspline_.template getEvaluatorAt<2>(clampedTime,parameters+numRotationControlPoints_,firstVertexItEu_,numTranslationControlPoints_);
        Eigen::Map<const Eigen::Matrix<TScalar, 6, 1>> bias(parameters[totalParamBlocks_-2]);
        Eigen::Map<const Eigen::Matrix<TScalar,3,1>> unitgW(parameters[totalParamBlocks_-1]);
        Eigen::Matrix<TScalar,3,1> accbias = bias.template tail<3>();
        typename so3spline_t::point_t R = evaluatorR.eval();
        typename rdspline_t::point_t a_wb = evaluatorT.evalD(2);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        Eigen::Matrix<TScalar,3,1> gW = gravity_mag_ * unitgW;
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - gW) + accbias;
        res = predicted_a - measured_a_;
        res = sqrtInfo_ * res;

        if(jacobians){
            // rotation
            int i = 0;
            int numControlVerticesR = numRotationControlPoints_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }

            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacs;
            evaluatorR.evalJacobian(jacs);
            Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - gW;
            Eigen::Matrix3d skewacc = sm::kinematics::crossMx(acc_tmp);
            Eigen::Matrix<TScalar,3,3> da_dtheta_wb = R_WB.transpose()*skewacc;
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);

                    Eigen::Matrix<TScalar,3,3> j = sqrtInfo_ * da_dtheta_wb * jacs.template block<3,3>(0,3*k);

                    Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
                    rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
                    jR2 = j * minusJac;
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesR, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            // translation
            int firstRelevantIndexT = std::distance(
                        firstVertexItEu_,evaluatorT.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexT, 0, "First parameter should be used when time offset is not considered!");

            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT1(
                                jacobians[i]);
                    jT1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsT;
            evaluatorT.evalJacobian(2, jacsT);
            k = 0;
            for(; i < firstRelevantIndexT + (int)numRotationControlPoints_ + ISplineOrder; ++i,++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT2(
                                jacobians[i]);
                    jT2 = sqrtInfo_ * R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, (int)(numRotationControlPoints_ + numTranslationControlPoints_),
                         "Last parameter should also be used when time offset is not considered!");
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_); ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT3(
                                jacobians[i]);
                    jT3.setZero();
                }
            }

            // bias
            k = 0;
            if(jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                            jacobians[i]);
                jB.template rightCols<3>() = sqrtInfo_;
                jB.template leftCols<3>().setZero();
            }
            ++i;
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 2 + 1, "Inconsistent number of parameters!");

            // gravity direction
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 3, Eigen::RowMajor>> jG(
                            jacobians[i]);
                jG = - sqrtInfo_ * R_WB.transpose() * gravity_mag_; // ambient space Jacobian.
            }
        }
        return true;
    }
protected:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_a_;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas_;
    const so3spline_t & spline_;
    const rdspline_t & euspline_;
    ::ceres::Manifold *rotationManifold_;
    TScalar gravity_mag_;
    Eigen::Matrix<TScalar, 3, 3> sqrtInfo_;

    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;

    // the first control vertex in the parameters passed to this cost function
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;

    // the first EU control vertex parameters passed to this cost function
    typename rdspline_t::SegmentConstIterator firstVertexItEu_;

    size_t totalParamBlocks_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class GyroFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> so3spline_t;
    static constexpr int BiasSplineOrder = 4;
    typedef bsplines::EuclideanBSpline<BiasSplineOrder, 6, TTimePolicy, TScalar> biasspline_t;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~GyroFactor(){}

    GyroFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w,const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
               const so3spline_t &spline,
               const biasspline_t &splineb, ::ceres::Manifold *rotationManifold):
        measurementTime_(measurementTime),measured_w_(measured_w),imuNoiseSigmas_(imuNoiseSigmas),
        spline_(spline),biaspline_(splineb), rotationManifold_(rotationManifold) {
        computeSqrtInfo();
    }

    void computeSqrtInfo() {
        double gyro_noise_density = imuNoiseSigmas_[2];
        double imu_frequency = 200;
        double sigma2 = gyro_noise_density * gyro_noise_density * imu_frequency;
        Eigen::Matrix<TScalar, 3, 3> covariance;
        covariance.setIdentity();
        covariance(0, 0) = sigma2;
        covariance(1, 1) = sigma2;
        covariance(2, 2) = sigma2;
        Eigen::Matrix<TScalar, 3, 3> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 3, 3>> lltofinformation(information);
        sqrtInfo_ = lltofinformation.matrixL().transpose();
    }

    Eigen::Matrix<TScalar,3,1> unwhitenError(const Eigen::Matrix<TScalar,3,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
    }

    void setControlVertexRange(const std::pair<typename so3spline_t::SegmentConstIterator,
            typename so3spline_t::SegmentConstIterator> &rangeSO3,
        const std::pair<typename biasspline_t::SegmentConstIterator,
            typename biasspline_t::SegmentConstIterator> &rangeB,
        size_t totalBlocks) {
        firstVertexItSO3_ = rangeSO3.first;
        firstVertexItBias_ = rangeB.first;
        numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
        numBiasControlPoints_ = std::distance(rangeB.first, rangeB.second);
        totalParamBlocks_ = totalBlocks;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout: rotation spline blocks, bias spline blocks
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        // bool isvalidTime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<1>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<0>(clampedTime,parameters+numRotationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        typename biasspline_t::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + bias.template head<3>();
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w_;
        res = sqrtInfo_ * res;
        if(jacobians){
            int i = 0;
            int numControlVerticesR = numRotationControlPoints_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsOmega;
            evaluatorR.evalAngularVelocityLocalJacobian(jacsOmega);
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);

                    Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
                    rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
                    jR2 = sqrtInfo_ * jacsOmega.template block<3,3>(0,3*k) * minusJac;
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }
            // calculate the bias Jac
            int current = i;
            k = 0;
            Eigen::Matrix<TScalar,6,6*BiasSplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            for(; i < current + BiasSplineOrder; ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = sqrtInfo_ * jacsB.template block<3,6>(0,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder + BiasSplineOrder, "wrong i in gyrofactor ");
        }
        return true;
    }

    void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                                 TScalar **jacobians) const {
        Evaluate(parameters, residuals, nullptr);
        Eigen::Matrix<TScalar, 3, 1> residuals0 = Eigen::Map<Eigen::Matrix<TScalar, 3, 1>>(residuals);
        Eigen::Matrix<TScalar, 3, 1> residuals1;
        for (size_t i = 0; i < numRotationControlPoints_; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor>> jR(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 3, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 3; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 4, 1>> qblock(parameters[i]);
                    Eigen::Matrix<TScalar, 4, 1> oldq = qblock;
                    qblock = hamilton::qplus(hamilton::axisAngle2quat(delta), qblock);
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jR.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    qblock = oldq;
                }
                jR.col(3).setZero();
            }
        }
        for (size_t i = numRotationControlPoints_; i < totalParamBlocks_; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 3, 6, Eigen::RowMajor>> jB(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 6, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 6; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 6, 1>> bblock(parameters[i]);
                    Eigen::Matrix<TScalar, 6, 1> oldb = bblock;
                    bblock += delta;
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jB.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    bblock = oldb;
                }
            }
        }
    }

    Eigen::Matrix<TScalar, 3, 1> measurement() const {
        return measured_w_;
    }


private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_w_;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas_;
    const so3spline_t & spline_;
    const biasspline_t & biaspline_; // bg ba
    ::ceres::Manifold *rotationManifold_;
    Eigen::Matrix<TScalar, 3, 3> sqrtInfo_;

    size_t numRotationControlPoints_;
    size_t numBiasControlPoints_;
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;
    typename biasspline_t::SegmentConstIterator firstVertexItBias_;
    size_t totalParamBlocks_;
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class GyroConstBiasFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> so3spline_t;
    static constexpr int BiasSplineOrder = 4;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~GyroConstBiasFactor(){}

    GyroConstBiasFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w,
                        const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
                        const so3spline_t &spline, ::ceres::Manifold *rotationManifold):
        measurementTime_(measurementTime),measured_w_(measured_w),imuNoiseSigmas_(imuNoiseSigmas),
        spline_(spline), rotationManifold_(rotationManifold) {
        computeSqrtInfo();
    }

    void computeSqrtInfo() {
        double gyro_noise_density = imuNoiseSigmas_[2];
        double imu_frequency = 200;
        double sigma2 = gyro_noise_density * gyro_noise_density * imu_frequency;
        Eigen::Matrix<TScalar, 3, 3> covariance;
        covariance.setIdentity();
        covariance(0, 0) = sigma2;
        covariance(1, 1) = sigma2;
        covariance(2, 2) = sigma2;
        Eigen::Matrix<TScalar, 3, 3> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 3, 3>> lltofinformation(information);
        sqrtInfo_ = lltofinformation.matrixL().transpose();
    }

    Eigen::Matrix<TScalar,3,1> unwhitenError(const Eigen::Matrix<TScalar,3,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
    }

    void setControlVertexRange(const std::pair<typename so3spline_t::SegmentConstIterator,
            typename so3spline_t::SegmentConstIterator> &rangeSO3,
        size_t totalBlocks) {
        firstVertexItSO3_ = rangeSO3.first;
        numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
        totalParamBlocks_ = totalBlocks;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout: rotation spline blocks, bias spline blocks
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        // bool isvalidTime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<1>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        Eigen::Map<const Eigen::Matrix<TScalar, 6, 1>> bias(parameters[totalParamBlocks_-1]);
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();
        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + bias.template head<3>();
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w_;
        res = sqrtInfo_ * res;
        if(jacobians){
            int i = 0;
            int numControlVerticesR = numRotationControlPoints_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexR, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsOmega;
            evaluatorR.evalAngularVelocityLocalJacobian(jacsOmega);
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);

                    Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
                    rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
                    jR2 = sqrtInfo_ * jacsOmega.template block<3,3>(0,3*k) * minusJac;
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }
            // calculate the bias Jac
            if(jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                            jacobians[i]);
                jB.template rightCols<3>().setZero();
                jB.template leftCols<3>() = sqrtInfo_;
            }
            ++i;
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder + 1, "wrong i in gyrofactor ");
        }
        return true;
    }

    Eigen::Matrix<TScalar, 3, 1> measurement() const {
        return measured_w_;
    }

private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_w_;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas_;
    const so3spline_t & spline_;
    ::ceres::Manifold *rotationManifold_;
    Eigen::Matrix<TScalar, 3, 3> sqrtInfo_;

    size_t numRotationControlPoints_;
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;
    size_t totalParamBlocks_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class ImuBiasFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy,TScalar> biasspline_t;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~ImuBiasFactor(){}

    ImuBiasFactor(time_t bkm1time, time_t bktime, const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
                  const biasspline_t &bspline):
        bkm1time_(bkm1time), bktime_(bktime), imuNoiseSigmas_(imuNoiseSigmas), biaspline_(bspline) {
        computeSqrtInfo();
    }

    void computeSqrtInfo() {
        double acc_walk = imuNoiseSigmas_[1];
        double gyro_walk = imuNoiseSigmas_[3];
        double deltat = (bktime_ - bkm1time_) * 1e-9;
        double acc_sigma2 = acc_walk * acc_walk * deltat;
        double gyro_sigma2 = gyro_walk * gyro_walk * deltat;
        Eigen::Matrix<TScalar, 6, 6> covariance;
        covariance.setIdentity();
        covariance(0, 0) = gyro_sigma2;
        covariance(1, 1) = gyro_sigma2;
        covariance(2, 2) = gyro_sigma2;
        covariance(3, 3) = acc_sigma2;
        covariance(4, 4) = acc_sigma2;
        covariance(5, 5) = acc_sigma2;
        Eigen::Matrix<TScalar, 6, 6> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 6, 6>> lltofinformation(information);
        sqrtInfo_ = lltofinformation.matrixL().transpose();
    }

    Eigen::Matrix<TScalar,3,1> unwhitenError(const Eigen::Matrix<TScalar,3,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
    }

    void setControlVertexRange(const std::pair<typename biasspline_t::SegmentConstIterator,
            typename biasspline_t::SegmentConstIterator> &rangeBkm1,
        const std::pair<typename biasspline_t::SegmentConstIterator,
            typename biasspline_t::SegmentConstIterator> &rangeBk,
        size_t firstIterBkStartId) {
        firstIterBkm1_ = rangeBkm1.first;
        firstIterBk_ = rangeBk.first;
        firstIterBkStartId_ = firstIterBkStartId;
        numBiasControlPoints_ = firstIterBkStartId + std::distance(rangeBk.first, rangeBk.second);
    }

    /**
     * @brief Evaluate
     * @param parameters array layout: bias spline blocks for time k-1, blocks for time k
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto evaluatorB = biaspline_.template getEvaluatorAt<0>(bkm1time_, parameters, firstIterBkm1_, numBiasControlPoints_);
        Eigen::Matrix<TScalar,6,1> biaskm1 = evaluatorB.eval();
        auto evaluatorBk = biaspline_.template getEvaluatorAt<0>(bktime_, parameters + firstIterBkStartId_, firstIterBk_, numBiasControlPoints_ - firstIterBkStartId_);
        Eigen::Matrix<TScalar,6,1> biask = evaluatorBk.eval();
        Eigen::Map<Eigen::Matrix<TScalar,6,1>> res(residuals);
        res = biask - biaskm1;
        res = sqrtInfo_ * res;

        if (jacobians) {
            int i = 0;
            // jacs for parameter blocks of time k-1
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            int firstRelevantIndexB = std::distance(
                        firstIterBkm1_, evaluatorB.getFirstRelevantSegmentIterator());
            SM_ASSERT_EQ(std::runtime_error, firstRelevantIndexB, 0, "First parameter should be used when time offset is not considered!");
            for(; i < firstRelevantIndexB; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,6,6,Eigen::RowMajor>> jB1(
                                jacobians[i]);
                    jB1.setZero();
                }
            }
            int k = 0;
            for(; i < firstRelevantIndexB + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,6,6,Eigen::RowMajor>> jB2(
                                jacobians[i]);
                    jB2 = sqrtInfo_ * (-jacsB.template block<6,6>(0,6*k));
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder, "The number of parameter blocks for the first time should be the spline order!");
            // Now we initialize the other Jacobians zero in order to accumulate for the overlapping parameter blocks for the time k.            
            for(; i < (int)numBiasControlPoints_; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,6,6,Eigen::RowMajor>> jB3(
                                jacobians[i]);
                    jB3.setZero();
                }
            }
            // jacs for parameter blocks of time k
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsBk;
            evaluatorBk.evalJacobian(0,jacsBk);
            k = 0;
            for(i = (int)firstIterBkStartId_; i < (int)numBiasControlPoints_; ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,6,6,Eigen::RowMajor>> jB2(
                                jacobians[i]);
                    jB2 += sqrtInfo_ * jacsBk.template block<6,6>(0,6*k);
                }
            }
        }
        return true;
    }

    void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                                 TScalar **jacobians) const {
        Evaluate(parameters, residuals, nullptr);
        Eigen::Matrix<TScalar, 6, 1> residuals0 = Eigen::Map<Eigen::Matrix<TScalar, 6, 1>>(residuals);
        Eigen::Matrix<TScalar, 6, 1> residuals1;
        for (size_t i = 0; i < numBiasControlPoints_; ++i) {
            if (jacobians[i]) {
                Eigen::Map<Eigen::Matrix<TScalar, 6, 6, Eigen::RowMajor>> jB(
                            jacobians[i]);
                Eigen::Matrix<TScalar, 6, 1> delta;
                delta.setZero();
                for (size_t j = 0; j < 6; ++j) {
                    delta[j] = 1e-5;
                    Eigen::Map<Eigen::Matrix<TScalar, 6, 1>> bblock(parameters[i]);
                    Eigen::Matrix<TScalar, 6, 1> oldb = bblock;
                    bblock += delta;
                    Evaluate(parameters, residuals1.data(), nullptr);
                    jB.col(j) = (residuals1 - residuals0) / 1e-5;
                    delta[j] = 0;
                    bblock = oldb;
                }
            }
        }
    }

    Eigen::Matrix<TScalar, 6, 1> measurement() const {
        return Eigen::Matrix<TScalar, 6, 1>::Zero();
    }

private:
    time_t bkm1time_;
    time_t bktime_;
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas_;
    const biasspline_t & biaspline_; // bg ba
    Eigen::Matrix<TScalar, 6, 6> sqrtInfo_;

    typename biasspline_t::SegmentConstIterator firstIterBkm1_;
    typename biasspline_t::SegmentConstIterator firstIterBk_;
    // the index in the parameter blocks of the block corresponding to firstIterBk_.
    size_t firstIterBkStartId_;
    // total number of control points from the bias spline.
    size_t numBiasControlPoints_;
};
}  // namespace ceres
}  // namespace bsplines

#endif // IMUFACTORS_HPP
