/**
 * @file   ImuFactors.hpp
 * @author ShangJia Liu
 * @date   April 3 2023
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

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class AccelFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> so3spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder,3,TTimePolicy,TScalar> rdspline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy,TScalar> biasspline_t;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~AccelFactor(){}

    AccelFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a,const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
                const so3spline_t &spline, const rdspline_t &euspline,
                const biasspline_t &bspline, ::ceres::Manifold *rotationManifold):
        measurementTime_(measurementTime),measured_a(measured_a),
        imuNoiseSigmas(imuNoiseSigmas), spline_(spline),euspline_(euspline),biaspline_(bspline),
        rotationManifold_(rotationManifold) {}

    void setControlVertexRange(
            typename so3spline_t::SegmentConstIterator firstVertexIter,
            typename so3spline_t::SegmentConstIterator lastVertexIter,
            typename rdspline_t::SegmentConstIterator firstVertexIterEu,
            typename rdspline_t::SegmentConstIterator lastVertexIterEu,
            typename biasspline_t::SegmentConstIterator firstVertexIterBias,
            typename biasspline_t::SegmentConstIterator lastVertexIterBias,
        size_t id, size_t totalBlocks){
        firstVertexItSO3_ = firstVertexIter; firstVertexItEu_ = firstVertexIterEu;
        firstVertexItBias_ = firstVertexIterBias;
        numRotationControlPoints_ = std::distance(firstVertexIter, lastVertexIter) + 1;
        numTranslationControlPoints_ = std::distance(firstVertexIterEu, lastVertexIterEu) + 1;
        numBiasControlPoints_ = std::distance(firstVertexIterBias,lastVertexIterBias) + 1;
        id_ = id;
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
                  TScalar **jacobians) const final{
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        // bool isvalidtime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<2>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorT = euspline_.template getEvaluatorAt<3>(clampedTime,parameters+numRotationControlPoints_,firstVertexItEu_,numTranslationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(clampedTime,parameters+numRotationControlPoints_+numTranslationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        typename biasspline_t::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> accbias = bias.template head<3>();
        typename so3spline_t::point_t R = evaluatorR.eval();
        typename rdspline_t::point_t a_wb = evaluatorT.evalD(2);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        constexpr double G_constant = 9.80665;
        Eigen::Matrix<TScalar,3,1> g(0,0,-G_constant);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - g) + accbias;
        res = predicted_a - measured_a;

        double acc_noise_density = imuNoiseSigmas[0];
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
        Eigen::Matrix<TScalar, 3, 3> squareRootinformation;
        squareRootinformation = lltofinformation.matrixL().transpose();
        res = squareRootinformation * res;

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
            Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - g;
            Eigen::Matrix3d skewacc = sm::kinematics::crossMx(acc_tmp);
            Eigen::Matrix<TScalar,3,3> da_dtheta_wb = R_WB.transpose()*skewacc;
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);

                    Eigen::Matrix<TScalar,3,3> j = da_dtheta_wb * jacs.template block<3,3>(0,3*k);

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
                    jT2 = R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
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
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            k = 0;
            for(; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_ + ISplineOrder); ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(0,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 3, "Inconsistent number of parameters!");

        }
        return true;
    }

private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_a;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas;
    const so3spline_t & spline_;
    const rdspline_t & euspline_;
    const biasspline_t & biaspline_;
    ::ceres::Manifold *rotationManifold_;
    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;
    size_t numBiasControlPoints_;

    // the first control vertex in the parameters passed to this cost function
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;

    // the first EU control vertex parameters passed to this cost function
    typename rdspline_t::SegmentConstIterator firstVertexItEu_;

    typename biasspline_t::SegmentConstIterator firstVertexItBias_;

    size_t id_;
    size_t totalParamBlocks_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class GyroFactor : public ::ceres::DynamicCostFunction{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> so3spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder,6,TTimePolicy,TScalar> biasspline_t;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~GyroFactor(){}

    GyroFactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w,const Eigen::Matrix<TScalar,4,1>& imuNoiseSigmas,
               const so3spline_t &spline,
               const biasspline_t &splineb, ::ceres::Manifold *rotationManifold):
        measurementTime_(measurementTime),measured_w(measured_w),imuNoiseSigmas(imuNoiseSigmas), 
        spline_(spline),biaspline_(splineb), rotationManifold_(rotationManifold) {}
    void setControlVertexRange(
            typename so3spline_t::SegmentConstIterator firstVertexIter,
            typename so3spline_t::SegmentConstIterator lastVertexIter,
            typename biasspline_t::SegmentConstIterator firstVertexIterB,
            typename biasspline_t::SegmentConstIterator lastVertexIterB,
        size_t id, size_t totalBlocks){
        firstVertexItSO3_ = firstVertexIter;
        firstVertexItBias_ = firstVertexIterB;
        numRotationControlPoints_ = std::distance(firstVertexIter, lastVertexIter) + 1;
        numBiasControlPoints_ = std::distance(firstVertexIterB, lastVertexIterB) + 1;
        id_ = id;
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
        auto evaluatorR = spline_.template getEvaluatorAt<2>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(clampedTime,parameters+numRotationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        typename biasspline_t::point_t gyro_bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + gyro_bias.template tail<3>();
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w;

        double gyro_noise_density = imuNoiseSigmas[2];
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
        Eigen::Matrix<TScalar, 3, 3> squareRootinformation;
        squareRootinformation = lltofinformation.matrixL().transpose();
        res = squareRootinformation * res;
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
                    jR2 = jacsOmega.template block<3,3>(0,3*k) * minusJac;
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
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            for(; i < current + ISplineOrder; ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,3,6,Eigen::RowMajor>> jB(
                                jacobians[i]);
                    jB = jacsB.template block<3,6>(3,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder * 2, "wrong i in gyrofactor ");
        }
        return true;
    }
private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_w;
    // accel noise density, accel random walk, gyro noise density, gyro random walk in metric units.
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas;
    const so3spline_t & spline_;
    const biasspline_t & biaspline_;
    ::ceres::Manifold *rotationManifold_;

    size_t numRotationControlPoints_;
    size_t numBiasControlPoints_;
    typename so3spline_t::SegmentConstIterator firstVertexItSO3_;
    typename biasspline_t::SegmentConstIterator firstVertexItBias_;
    size_t id_;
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
        bkm1time_(bkm1time), bktime_(bktime), imuNoiseSigmas(imuNoiseSigmas), biaspline_(bspline){}
    void setControlVertexRange(
            typename biasspline_t::SegmentConstIterator firstIterBkm1,
            typename biasspline_t::SegmentConstIterator lastIterBkm1,
            typename biasspline_t::SegmentConstIterator firstIterBk,
            typename biasspline_t::SegmentConstIterator lastIterBk,
            int firstIterBkStartId) {
        firstIterBkm1_ = firstIterBkm1;
        lastIterBkm1_ = lastIterBkm1;
        firstIterBk_ = firstIterBk;
        lastIterBk_ = lastIterBk;
        firstIterBkStartId_ = firstIterBkStartId;
        numBiasControlPoints_ = firstIterBkStartId + std::distance(firstIterBk,lastIterBk) + 1;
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
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(bkm1time_, parameters, firstIterBkm1_, numBiasControlPoints_);
        Eigen::Matrix<TScalar,6,1> biasVel = evaluatorB.evalD(1);
        auto evaluatorBk = biaspline_.template getEvaluatorAt<1>(bktime_, parameters + firstIterBkStartId_, firstIterBk_, numBiasControlPoints_ - firstIterBkStartId_);
        Eigen::Matrix<TScalar,6,1> biasVelk = evaluatorBk.evalD(1);
        Eigen::Map<Eigen::Matrix<TScalar,6,1>> res(residuals);
        res = biasVelk - biasVel;

        double acc_walk = imuNoiseSigmas[1];
        double gyro_walk = imuNoiseSigmas[3];
        double deltat = (bktime_ - bkm1time_) * 1e-9;
        double acc_sigma2 = acc_walk * acc_walk * deltat;
        double gyro_sigma2 = gyro_walk * gyro_walk * deltat;
        Eigen::Matrix<TScalar, 6, 6> covariance;
        covariance.setIdentity();
        covariance(0, 0) = acc_sigma2;
        covariance(1, 1) = acc_sigma2;
        covariance(2, 2) = acc_sigma2;
        covariance(3, 3) = gyro_sigma2;
        covariance(4, 4) = gyro_sigma2;
        covariance(5, 5) = gyro_sigma2;
        Eigen::Matrix<TScalar, 6, 6> information;
        information = covariance.inverse().eval();
        Eigen::LLT<Eigen::Matrix<TScalar, 6, 6>> lltofinformation(information);
        Eigen::Matrix<TScalar, 6, 6> squareRootinformation;
        squareRootinformation = lltofinformation.matrixL().transpose();
        res = squareRootinformation * res;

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
                    jB2 = -jacsB.template block<6,6>(0,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, ISplineOrder, "The number of parameter blocks for the first time should be the spline order!");
            // Now we initialize the other Jacobians zero in order to accumulate for the overlapping parameter blocks for the time k.            
            for(; i < numBiasControlPoints_; ++i){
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
            for(i = firstIterBkStartId_; i < numBiasControlPoints_; ++i, ++k){
                if(jacobians[i]) {
                    Eigen::Map<Eigen::Matrix<TScalar,6,6,Eigen::RowMajor>> jB2(
                                jacobians[i]);
                    jB2 += jacsBk.template block<6,6>(0,6*k);
                }
            }
        }
        return true;
    }
private:
    time_t bkm1time_;
    time_t bktime_;
    Eigen::Matrix<TScalar, 4, 1> imuNoiseSigmas;
    const biasspline_t & biaspline_;

    typename biasspline_t::SegmentConstIterator firstIterBkm1_;
    typename biasspline_t::SegmentConstIterator lastIterBkm1_;
    typename biasspline_t::SegmentConstIterator firstIterBk_;
    typename biasspline_t::SegmentConstIterator lastIterBk_;
    // the index in the parameter blocks of the block corresponding to firstIterBk_.
    int firstIterBkStartId_;
    // total number of control points from the bias spline.
    int numBiasControlPoints_;
};
}  // namespace bsplines

#endif // IMUFACTORS_HPP
