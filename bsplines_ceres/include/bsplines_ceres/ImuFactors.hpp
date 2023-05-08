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

#include "ceres/ceres.h"
#include "ceres/local_parameterization.h"

#include <Eigen/Geometry>

#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"

namespace bsplines {

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class Accelfactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t; //stands for matrix R
    typedef bsplines::EuclideanBSpline<ISplineOrder,3,TTimePolicy,TScalar> Euspline_t; //stands for matrix T
    typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Accelfactor(){}

    Accelfactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a,const Eigen::Matrix<TScalar,4,1>& intrinsics_imu,
                const spline_t &spline, const Euspline_t &euspline,
                const biaspline &bspline):
        measurementTime_(measurementTime),measured_a(measured_a),intrinsics_imu(intrinsics_imu), spline_(spline),euspline_(euspline),biaspline_(bspline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename spline_t::SegmentConstIterator lastVertexIter,
            typename Euspline_t::SegmentConstIterator firstVertexIterEu,
            typename Euspline_t::SegmentConstIterator lastVertexIterEu,
            typename biaspline::SegmentConstIterator firstVertexIterBias,
            typename biaspline::SegmentConstIterator lastVertexIterBias,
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
     * @param parameters array layout:
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        auto validTime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<3>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorT = euspline_.template getEvaluatorAt<3>(clampedTime,parameters+numRotationControlPoints_,firstVertexItEu_,numTranslationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(clampedTime,parameters+numTranslationControlPoints_+numRotationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        typename biaspline::point_t bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> accbias = bias.template head<3>();
        typename spline_t::point_t R = evaluatorR.eval();
        typename Euspline_t::point_t a_wb = evaluatorT.evalD(2);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        constexpr double G_constant = 9.80665;
        Eigen::Matrix<TScalar,3,1> g(0,0,-G_constant);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - g) + accbias; // huai: a_wb - g; where are biases?
        res = predicted_a - measured_a;

        double acc_noise_density = intrinsics_imu[0];
        double imu_frequency = 200;
        double sigma2 = acc_noise_density * imu_frequency;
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

            Eigen::Matrix<TScalar,3,3*4> jacs;
            evaluatorR.evalJacobian(jacs);
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - g;
                    Eigen::Matrix3d ainv = sm::kinematics::crossMx(acc_tmp);
                    Eigen::Matrix<TScalar,3,3> tmp = R_WB.transpose()*ainv;
                    Eigen::Matrix<TScalar,3,3> j = tmp * jacs.template block<3,3>(0,3*k);
                    jR2.template leftCols<3>() = j;
                    jR2.template rightCols<1>().setZero();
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
            Eigen::Matrix<TScalar, 3, 1> jerk = evaluatorT.evalD(3);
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

            // timeDelay jac
            /*if(jacobians[i]){
                Eigen::Map<Eigen::Matrix<TScalar,3,1>> JTi(jacobians[i]);
                if (validTime) {
                    //JTi = w * (a_wb - g);
                    JTi = R_WB.transpose() * jerk;
                    std::cout << JTi << std::endl;
                } else {
                    JTi.setZero();
                }
            }*/
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_a;
    const spline_t & spline_;
    const Euspline_t & euspline_;
    const biaspline & biaspline_;
    size_t numRotationControlPoints_;
    size_t numTranslationControlPoints_;
    size_t numBiasControlPoints_;
    Eigen::Matrix<TScalar, 4, 1>
        intrinsics_imu;

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function

    typename Euspline_t::SegmentConstIterator firstVertexItEu_; //time of the first EU control vertex parameters passed to the function

    typename biaspline::SegmentConstIterator firstVertexItBias_;

    size_t id_;
    size_t totalParamBlocks_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class Gyrofactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder,6,TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Gyrofactor(){}

    Gyrofactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w,const Eigen::Matrix<TScalar,4,1>& intrinsics_imu,
               const spline_t &spline,
               const biaspline &splineb):
        measurementTime_(measurementTime),measured_w(measured_w),intrinsics_imu(intrinsics_imu), spline_(spline),biaspline_(splineb){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename spline_t::SegmentConstIterator lastVertexIter,
            typename biaspline::SegmentConstIterator firstVertexIterB,
            typename biaspline::SegmentConstIterator lastVertexIterB,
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
     * @param parameters array layout:
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto result = spline_.clampTime(measurementTime_);
        auto clampedTime = result.first;
        auto validTime = result.second;
        auto evaluatorR = spline_.template getEvaluatorAt<3>(clampedTime,parameters,firstVertexItSO3_,numRotationControlPoints_);
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(clampedTime,parameters+numRotationControlPoints_,firstVertexItBias_,numBiasControlPoints_);
        typename biaspline::point_t gyro_bias = evaluatorB.eval();
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + gyro_bias.template tail<3>();
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w;

        double gyro_noise_density = intrinsics_imu[2];
        double imu_frequency = 200;
        double sigma2 = gyro_noise_density * imu_frequency;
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
            Eigen::Matrix<TScalar,3,1> angular_acc = evaluatorR.evalAngularAccelerationLocal();
            int k = 0;
            for(; i < firstRelevantIndexR + ISplineOrder; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    jR2.template leftCols<3>() = jacsOmega.template block<3,3>(0,3*k);
                    jR2.template rightCols<1>().setZero();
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
            // calculate the biaspline Jac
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

            // timeDelay jac
            /* if(jacobians[i]){
                Eigen::Map<Eigen::Matrix<TScalar,3,1>> JTi(jacobians[i]);
                if (validTime)
                    JTi = angular_acc;
                else
                    JTi.setZero();
            } */
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_;
    Eigen::Matrix<TScalar,3,1> measured_w;
    const spline_t & spline_;
    const biaspline & biaspline_;

    size_t numRotationControlPoints_;
    size_t numBiasControlPoints_;
    Eigen::Matrix<TScalar, 4, 1>
        intrinsics_imu;
    typename spline_t::SegmentConstIterator firstVertexItSO3_;
    typename biaspline::SegmentConstIterator firstVertexItBias_;
    size_t id_;
    size_t totalParamBlocks_;
};
template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class ImuBiasfactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::EuclideanBSpline<ISplineOrder, 6, TTimePolicy,TScalar> biaspline;
    typedef typename TTimePolicy::time_t time_t;

    virtual ~ImuBiasfactor(){}

    ImuBiasfactor(time_t measurementTime,const Eigen::Matrix<TScalar,4,1>& intrinsics_imu,
                  double splineFrequency,const biaspline &bspline):
        measurementTime_(measurementTime),intrinsics_imu(intrinsics_imu), splineFrequency(splineFrequency), biaspline_(bspline){}
    void setControlVertexRange(
            typename biaspline::SegmentConstIterator firstVertexIterBias,
            typename biaspline::SegmentConstIterator lastVertexIterBias){
        firstVertexItBias_=firstVertexIterBias;
        numBiasControlPoints_ = std::distance(firstVertexIterBias,lastVertexIterBias) + 1;
    }

    /**
     * @brief Evaluate
     * @param parameters array layout:
     * @param residuals
     * @param jacobians
     * @return
     */
    bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                  TScalar **jacobians) const final{
        auto evaluatorB = biaspline_.template getEvaluatorAt<1>(measurementTime_,parameters,firstVertexItBias_,numBiasControlPoints_);
        Eigen::Matrix<TScalar,6,1> biasVel = evaluatorB.evalD(1);
        Eigen::Map<Eigen::Matrix<TScalar,6,1>> res(residuals);
        res = biasVel;

        double acc_walk = intrinsics_imu[1];
        double gyro_walk = intrinsics_imu[3];
        double acc_sigma2 = acc_walk / splineFrequency;
        double gyro_sigma2 = gyro_walk / splineFrequency;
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

        if(jacobians){
            int i = 0;
            int numControlVerticesB = numBiasControlPoints_;
            Eigen::Matrix<TScalar,6,6*ISplineOrder> jacsB;
            evaluatorB.evalJacobian(0,jacsB);
            int firstRelevantIndexB = std::distance(
                        firstVertexItBias_, evaluatorB.getFirstRelevantSegmentIterator());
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
                    jB2 = jacsB.template block<6,6>(0,6*k);
                }
            }
            SM_ASSERT_EQ(std::runtime_error, i, numControlVerticesB, "Last parameter should also be used when time offset is not considered!");
            for(; i < numControlVerticesB; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,6,6,Eigen::RowMajor>> jB3(
                                jacobians[i]);
                    jB3.setZero();
                }
            }
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    const biaspline & biaspline_;
    size_t numBiasControlPoints_;
    double splineFrequency;
    Eigen::Matrix<TScalar, 4, 1>
        intrinsics_imu;
    typename biaspline::SegmentConstIterator firstVertexItBias_;
};
}  // namespace bsplines

#endif // IMUFACTORS_HPP
