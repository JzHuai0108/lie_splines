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
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Accelfactor(){}

    Accelfactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_a, const spline_t &spline, const Euspline_t &euspline):
        measurementTime_(measurementTime),measured_a(measured_a), spline_(spline),euspline_(euspline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter,
            typename Euspline_t::SegmentConstIterator firstVertexIterEu){
        firstVertexItSO3_ = firstVertexIter; firstVertexItEu_ = firstVertexIterEu;
        sensorParameterIndexSO3_ = 4;
        sensorParameterIndexEu_ = 8;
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
        typename TTimePolicy::duration_t timeDelay = parameters[sensorParameterIndexEu_ + 1][0];
        auto clampedTime = measurementTime_ + timeDelay;
        auto evaluatorR = spline_.template getEvaluatorAt<3>(clampedTime,parameters,firstVertexItSO3_,4);
        auto evaluatorT = euspline_.template getEvaluatorAt<3>(clampedTime,parameters+4,firstVertexItEu_,4);
        //accbias = parameters[xx];
        //std::cout<<"enter evaluate!"<<std::endl;
        Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
          accbias(parameters[sensorParameterIndexEu_]);
        typename spline_t::point_t R = evaluatorR.eval();
        typename Euspline_t::point_t a = evaluatorT.evalD(2);
        //std::cout<<"a:"<<a<<std::endl;

        Eigen::Matrix<TScalar,3,1> a_wb(a[0],a[1],a[2]);
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Map<Eigen::Vector3d> res(residuals);
        constexpr double G_constant = 9.80665;
        Eigen::Matrix<TScalar,3,1> g(0,0,-G_constant);
        Eigen::Matrix<TScalar,3,1> predicted_a = R_WB.transpose()*(a_wb - g) + accbias; // huai: a_wb - g; where are biases?
        //std::cout<<"R_WB.transpose():"<<R_WB.transpose()<<std::endl;
        //std::cout<<"predicted_a:"<<predicted_a<<std::endl;
        res = predicted_a - measured_a;
        //std::cout<<"measuer_a"<<measured_a<<std::endl;
        //std::cout<<"res="<<res<<std::endl;

        //计算R、T的雅可比矩阵
        if(jacobians){
            int i = 0;
            int numControlVerticesR = sensorParameterIndexSO3_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*4> jacs;

            evaluatorR.evalJacobian(jacs);
            Eigen::Matrix<TScalar,3,1> w = evaluatorR.evalAngularVelocityLocal();
            int k = 0;
            for(; i < firstRelevantIndexR + 4; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    Eigen::Matrix<TScalar,3,1> acc_tmp = a_wb - g;
                    Eigen::Matrix3d ainv(3,3);
                    ainv(0,0) = 0; ainv(0,1) = (-1) * acc_tmp[2]; ainv(0,2) = acc_tmp[1];
                    ainv(1,0) = acc_tmp[2]; ainv(1,1) = 0; ainv(1,2) = (-1) * acc_tmp[0];
                    ainv(2,0) = (-1) * acc_tmp[1]; ainv(2,1) = acc_tmp[0]; ainv(2,2) = 0;
                    Eigen::Matrix<TScalar,3,3> tmp = R_WB.transpose()*ainv;
                    Eigen::Matrix<TScalar,3,3> j;
                    j = tmp * jacs.template block<3,3>(0,3*k);
                    Eigen::Matrix<TScalar,3,4> I;
                    I(0,0) = 1; I(0,1) = 0; I(0,2) = 0; I(0,3) = 0;
                    I(1,0) = 0; I(1,1) = 1; I(1,2) = 0; I(1,3) = 0;
                    I(2,0) = 0; I(2,1) = 0; I(2,2) = 1; I(2,3) = 0;
                    jR2 = j * I;
                }
            }
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }

            //然后计算T的二阶时间导数也就是加速度a的雅可比矩阵
            int numControlVerticesT = sensorParameterIndexEu_;
            int firstRelevantIndexT = std::distance(
                        firstVertexItEu_,evaluatorT.getFirstRelevantSegmentIterator());
            int current = i;
            for(i = current; i < firstRelevantIndexT + 4; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT1(
                                jacobians[i]);
                    jT1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*ISplineOrder> jacsT;
            evaluatorT.evalJacobian(2,jacsT);
            Eigen::Matrix<TScalar, 3, 1> jerk = evaluatorT.evalD(3);
            k = 0;
            for(; i < firstRelevantIndexT + current + 4; ++i,++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT2(
                                jacobians[i]);
                    jT2 = R_WB.transpose() * jacsT.template block<3,3>(0,3*k);
                }
            }
            for(; i < numControlVerticesT; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> jT3(
                                jacobians[i]);
                    jT3.setZero();
                }
            }
            // bias jac
            if(jacobians[i]){
                Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> JB(jacobians[i]);
                JB.setIdentity();
            }
            /*
            // timeDelay jac
            if(jacobians[i + 1]){
                Eigen::Map<Eigen::Matrix<TScalar,3,1>> JTi(jacobians[i + 1]);
                //JTi = w * (a_wb - g);
                JTi = R_WB.transpose() * jerk;
            }*/
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,3,1> measured_a;
    const spline_t & spline_; //share ptr to the SO3 Bspline
    const Euspline_t & euspline_; //share ptr to the Euclidean Bspline

    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function
    size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the parameters passed to the cost function

    typename Euspline_t::SegmentConstIterator firstVertexItEu_; //time of the first EU control vertex parameters passed to the function
    size_t sensorParameterIndexEu_; // index of the first sensor parameter in the parameters passed to the cost function
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy, typename TScalar = double>
class Gyrofactor : public ::ceres::DynamicCostFunction{
public:
    //Eigen 字节对齐
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

    typedef ::ceres::CostFunction base_t;
    typedef bsplines::SO3BSpline<4,TTimePolicy> spline_t; //stands for matrix R
    typedef typename TTimePolicy::time_t time_t;

    virtual ~Gyrofactor(){}

    Gyrofactor(time_t measurementTime, const Eigen::Matrix<TScalar,3,1> & measured_w, const spline_t &spline):
        measurementTime_(measurementTime),measured_w(measured_w), spline_(spline){}
    void setControlVertexRange(
            typename spline_t::SegmentConstIterator firstVertexIter){
        firstVertexItSO3_ = firstVertexIter;
        sensorParameterIndexSO3_ = 4;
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
        typename TTimePolicy::duration_t timeDelay = parameters[sensorParameterIndexSO3_ + 1][0];
        auto clampedTime = measurementTime_ + timeDelay;
        auto evaluatorR = spline_.template getEvaluatorAt<3>(clampedTime,parameters,firstVertexItSO3_,4);
        Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
          gyro_bias(parameters[sensorParameterIndexSO3_]);
        Eigen::Matrix<TScalar,3,1> w_body = evaluatorR.evalAngularVelocityLocal();
        typename spline_t::point_t R = evaluatorR.eval();
        Eigen::Map<Eigen::Quaternion<TScalar>> q(R.data());
        Eigen::Matrix3d R_WB = q.toRotationMatrix();

        Eigen::Matrix<TScalar,3,1> predicted_w = w_body + gyro_bias;
        //std::cout<<"predicted_w:"<<predicted_w<<std::endl;
        //std::cout<<"measured_w:"<<measured_w<<std::endl;
        Eigen::Map<Eigen::Vector3d> res(residuals);
        res = predicted_w - measured_w;
        //std::cout<<"gyro_res:"<<res<<std::endl;
        if(jacobians){
            int i = 0;
            int numControlVerticesR = sensorParameterIndexSO3_;
            int firstRelevantIndexR = std::distance(
                        firstVertexItSO3_,evaluatorR.getFirstRelevantSegmentIterator());
            for(; i < firstRelevantIndexR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<double,3,4,Eigen::RowMajor>> jR1(
                                jacobians[i]);
                    jR1.setZero();
                }
            }
            Eigen::Matrix<TScalar,3,3*4> jacsOmega;
            Eigen::Matrix<TScalar,3,3*4> jacs;
            evaluatorR.evalJacobian(jacs);
            evaluatorR.evalAngularVelocityLocalJacobian(jacsOmega);
            Eigen::Matrix<TScalar,3,1> angular_acc = evaluatorR.evalAngularAccelerationLocal();
            int k = 0;
            for(; i < firstRelevantIndexR + 4; ++i, ++k){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR2(
                                jacobians[i]);
                    jR2.template leftCols<3>() = jacsOmega.template block<3,3>(0,3*k);
                    jR2.template rightCols<1>().setZero();
                }
            }
            for(; i < numControlVerticesR; ++i){
                if(jacobians[i]){
                    Eigen::Map<Eigen::Matrix<TScalar,3,4,Eigen::RowMajor>> jR3(
                                jacobians[i]);
                    jR3.setZero();
                }
            }
            // bias jac
            if(jacobians[i]){
                Eigen::Map<Eigen::Matrix<TScalar,3,3,Eigen::RowMajor>> JB(jacobians[i]);
                JB.setIdentity();
            }
            /*
            // timeDelay jac
            if(jacobians[i + 1]){
                Eigen::Map<Eigen::Matrix<TScalar,3,1>> JTi(jacobians[i+1]);
                JTi = angular_acc;
            }*/
        }
        return true;
    }
    ::ceres::LossFunction *cauchyLossFunctionPtr_;
private:
    time_t measurementTime_; //time of measurement in sensor clock
    Eigen::Matrix<TScalar,3,1> measured_w;
    const spline_t & spline_; //share ptr to the SO3 Bspline


    typename spline_t::SegmentConstIterator firstVertexItSO3_; //time of the first control vertex in the parameters passed to the cost function
    size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the parameters passed to the cost function

};

}  // namespace bsplines

#endif // IMUFACTORS_HPP
