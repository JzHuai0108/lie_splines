/**
 * @file   ReprojectionFacotors.hpp
 * @author ShangJia Liu
 * @date   April 3 2023
 *
 * @brief  The Camera Reprojection ceres solver error term based on SO3 b splines.
 *
 *
 */

#ifndef REPROJECTIONFACTORS_HPP
#define REPROJECTIONFACTORS_HPP

#include "bsplines/DiffManifoldBSpline.hpp"
#include "bsplines/EuclideanBSpline.hpp"
#include "bsplines/NsecTimePolicy.hpp"
#include "bsplines/SO3BSpline.hpp"
#include "bsplines/hamilton_quaternion.h"
#include "ceres/ceres.h"
#include <Eigen/Geometry>
#include <cstdlib>

namespace bsplines {

// class for calculation of the kannala_brandt_camera4 distortion model
template <typename Scalar_ = double>
class KannalaBrandtCamera4 {
 public:
  using Scalar = Scalar_;
  static constexpr int N = 8;  ///< Number of intrinsic parameters.

  using Vec2 = Eigen::Matrix<Scalar, 2, 1>;
  using Vec4 = Eigen::Matrix<Scalar, 4, 1>;

  using VecN = Eigen::Matrix<Scalar, N, 1>;

  using Mat24 = Eigen::Matrix<Scalar, 2, 4>;
  using Mat2N = Eigen::Matrix<Scalar, 2, N>;

  using Mat42 = Eigen::Matrix<Scalar, 4, 2>;
  using Mat4N = Eigen::Matrix<Scalar, 4, N>;

  /// @brief Default constructor with zero intrinsics
  KannalaBrandtCamera4() { param_.setZero(); }

  /// @brief Construct camera model with given vector of intrinsics
  ///
  /// @param[in] p vector of intrinsic parameters [fx, fy, cx, cy, k1, k2, k3,
  /// k4]
  explicit KannalaBrandtCamera4(const VecN& p) { param_ = p; }

  /// @brief Camera model name
  ///
  /// @return "kb4"
  static std::string getName() { return "kb4"; }

  /// @brief Cast to different scalar type
  template <class Scalar2>
  KannalaBrandtCamera4<Scalar2> cast() const {
    return KannalaBrandtCamera4<Scalar2>(param_.template cast<Scalar2>());
  }

  /// @brief Project the point and optionally compute Jacobians
  ///
  /// Projection function is defined as follows:
  /// \f{align}{
  ///  \DeclareMathOperator{\atantwo}{atan2}
  ///  \pi(\mathbf{x}, \mathbf{i}) &=
  ///  \begin{bmatrix}
  ///  f_x ~ d(\theta) ~ \frac{x}{r}
  ///  \\ f_y ~ d(\theta) ~ \frac{y}{r}
  ///  \\ \end{bmatrix}
  ///  +
  ///  \begin{bmatrix}
  ///   c_x
  ///   \\ c_y
  /// \\ \end{bmatrix},
  ///  \\ r &= \sqrt{x^2 + y^2},
  ///  \\ \theta &= \atantwo(r, z),
  ///  \\ d(\theta) &= \theta + k_1 \theta^3 + k_2 \theta^5 + k_3 \theta^7 + k_4
  ///  \theta^9.
  /// \f}
  ///
  /// @param[in] p3d point to project
  /// @param[out] proj result of projection
  /// @param[out] d_proj_d_p3d if not nullptr computed Jacobian of projection
  /// with respect to p3d
  /// @return if projection is valid
  inline bool project(const Eigen::Matrix<Scalar,3,1>& p3d,
                      Eigen::Matrix<Scalar,2,1>& proj,
                      Eigen::Matrix<Scalar,2,3>& d_proj_d_p3d = nullptr) const {
    const Scalar& fx = param_[0];
    const Scalar& fy = param_[1];
    const Scalar& cx = param_[2];
    const Scalar& cy = param_[3];
    const Scalar& k1 = param_[4];
    const Scalar& k2 = param_[5];
    const Scalar& k3 = param_[6];
    const Scalar& k4 = param_[7];

    const Scalar& x = p3d[0];
    const Scalar& y = p3d[1];
    const Scalar& z = p3d[2];

    const Scalar r2 = x * x + y * y;
    const Scalar r = sqrt(r2);

    bool is_valid = true;
    if (r > 1e-5) {
      const Scalar theta = atan2(r, z);
      const Scalar theta2 = theta * theta;

      Scalar r_theta = k4 * theta2;
      r_theta += k3;
      r_theta *= theta2;
      r_theta += k2;
      r_theta *= theta2;
      r_theta += k1;
      r_theta *= theta2;
      r_theta += 1;
      r_theta *= theta;

      const Scalar mx = x * r_theta / r;
      const Scalar my = y * r_theta / r;

      proj[0] = fx * mx + cx;
      proj[1] = fy * my + cy;

      const Scalar d_r_d_x = x / r;
      const Scalar d_r_d_y = y / r;

      const Scalar tmp = (z * z + r2);
      const Scalar d_theta_d_x = d_r_d_x * z / tmp;
      const Scalar d_theta_d_y = d_r_d_y * z / tmp;
      const Scalar d_theta_d_z = -r / tmp;

      Scalar d_r_theta_d_theta = Scalar(9) * k4 * theta2;
      d_r_theta_d_theta += Scalar(7) * k3;
      d_r_theta_d_theta *= theta2;
      d_r_theta_d_theta += Scalar(5) * k2;
      d_r_theta_d_theta *= theta2;
      d_r_theta_d_theta += Scalar(3) * k1;
      d_r_theta_d_theta *= theta2;
      d_r_theta_d_theta += Scalar(1);

      d_proj_d_p3d.setZero();

      (d_proj_d_p3d)(0, 0) =
          fx *
          (r_theta * r + x * r * d_r_theta_d_theta * d_theta_d_x -
           x * x * r_theta / r) /
          r2;
      (d_proj_d_p3d)(1, 0) =
          fy * y * (d_r_theta_d_theta * d_theta_d_x * r - x * r_theta / r) /
          r2;

      (d_proj_d_p3d)(0, 1) =
          fx * x * (d_r_theta_d_theta * d_theta_d_y * r - y * r_theta / r) /
          r2;

      (d_proj_d_p3d)(1, 1) =
          fy *
          (r_theta * r + y * r * d_r_theta_d_theta * d_theta_d_y -
           y * y * r_theta / r) /
          r2;

      (d_proj_d_p3d)(0, 2) = fx * x * d_r_theta_d_theta * d_theta_d_z / r;
      (d_proj_d_p3d)(1, 2) = fy * y * d_r_theta_d_theta * d_theta_d_z / r;

    } else {
      // Check that the point is not cloze to zero norm
      // Sophus::Constants<Scalar>::eqsilonSqrt 1e-5
      if (z < 1e-5) {
        is_valid = false;
      }

      proj[0] = fx * x / z + cx;
      proj[1] = fy * y / z + cy;
      d_proj_d_p3d.setZero();
      const Scalar z2 = z * z;
      (d_proj_d_p3d)(0, 0) = fx / z;
      (d_proj_d_p3d)(0, 2) = -fx * x / z2;
      (d_proj_d_p3d)(1, 1) = fy / z;
      (d_proj_d_p3d)(1, 2) = -fy * y / z2;
    }

    return is_valid;
  }

  /// @brief Increment intrinsic parameters by inc
    ///
    /// @param[in] inc increment vector
    void operator+=(const VecN& inc) { param_ += inc; }

    /// @brief Returns a const reference to the intrinsic parameters vector
    ///
    /// The order is following: \f$ \left[f_x, f_y, c_x, c_y, k_1, k_2, k_3, k_4
    /// \right]^T \f$
    /// @return const reference to the intrinsic parameters vector
    const VecN& getParam() const { return param_; }

    /// @brief Set parameters from initialization
    ///
    /// Initializes the camera model to  \f$ \left[f_x, f_y, c_x, c_y, 0, 0, 0, 0
    /// \right]^T \f$
    ///
    /// @param[in] init vector [fx, fy, cx, cy]
    inline void setFromInit(const Vec4& init) {
      param_[0] = init[0];
      param_[1] = init[1];
      param_[2] = init[2];
      param_[3] = init[3];
      param_[4] = 0;
      param_[5] = 0;
      param_[6] = 0;
      param_[7] = 0;
    }

    /// @brief Projections used for unit-tests
    /*static Eigen::aligned_vector<KannalaBrandtCamera4> getTestProjections() {
      Eigen::aligned_vector<KannalaBrandtCamera4> res;

      VecN vec1;
      vec1 << 379.045, 379.008, 505.512, 509.969, 0.00693023, -0.0013828,
          -0.000272596, -0.000452646;
      res.emplace_back(vec1);

      return res;
    }*/

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
   private:
    VecN param_;
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class Reprojectionfactor : public ::ceres::DynamicCostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

  //the spline order is assumed to be 4 by the Reprojectionfactor.
  typedef ::ceres::CostFunction base_t;

  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> splineR_; // stands for matrix R
  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      Euspline_; // stands for matrix T
  typedef typename TTimePolicy::time_t time_t;

  virtual ~Reprojectionfactor() {}

  Reprojectionfactor(time_t measurementTime,
                     const Eigen::Matrix<TScalar, 2, 1> &measured_z,
                     Eigen::Matrix<TScalar, 8, 1> &intrinsics,
                     Eigen::Matrix<TScalar, 3, 3> _R_CB,
                     Eigen::Matrix<TScalar, 3, 1> _p_CB, const splineR_ &spline,
                     const Euspline_ &euspline, int distortionModel)
      : spline_(spline), euspline_(euspline), measurementTime_(measurementTime), measured_z_(measured_z),
        intrinsics(intrinsics), R_CB(_R_CB), p_CB(_p_CB),distortionModel(distortionModel) {}

  void setControlVertexRange(
      typename splineR_::SegmentConstIterator firstVertexIter,
      typename Euspline_::SegmentConstIterator firstVertexIterEu) {
    firstVertexItSO3_ = firstVertexIter;
    firstVertexItEu_ = firstVertexIterEu;
    sensorParameterIndexSO3_ = 4;
    sensorParameterIndexEu_ = 8;
    //这里需要说明的是对应的pararmeter
    //block中参数的存储方式，先是对应B样条阶数的R矩阵,然后是对应B样条阶数的T，跟着sensordelay
    //最后是整个重投影误差问题的3D点X
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    //首先通过获得的参数将世界坐标系的3D点坐标变换到相机坐标系
    typename TTimePolicy::duration_t timeDelay =
        parameters[sensorParameterIndexEu_][0];
    auto clampedTime = spline_.clampTime(measurementTime_ + timeDelay);
    auto evaluatorR = spline_.template getEvaluatorAt<2>(
        clampedTime, parameters, firstVertexItSO3_, sensorParameterIndexSO3_);
    auto evaluatorT = euspline_.template getEvaluatorAt<2>(
        clampedTime, parameters + sensorParameterIndexSO3_, firstVertexItEu_, 4);
    Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
      vectorX(parameters[sensorParameterIndexEu_+1]);
    typename splineR_::point_t q_WB = evaluatorR.evalGeneric();
    typename Euspline_::point_t p_WB = evaluatorT.eval();
    Eigen::Matrix<TScalar, 3, 3> R_WB = hamilton::quat2r(q_WB);
    Eigen::Matrix<TScalar, 3, 3> R_BW = R_WB.transpose();
    Eigen::Matrix<TScalar, 3, 1> p_BX_W = vectorX - p_WB;
    Eigen::Matrix<TScalar, 3, 1> p = R_CB * R_BW * p_BX_W + p_CB;
    Eigen::Matrix<TScalar, 3, 3> Xinv = hamilton::skew(p_BX_W);

    Eigen::Matrix<TScalar, 2, 1> predicted_z;
    Eigen::Matrix<TScalar, 2, 3> d_proj_d_p3d;

    //然后在相机投影的过程中加入畸变，目前分两种情况讨论：1.radial-tangential畸变模型（default） 2. 鱼眼相机的kannala-brandt8畸变模型
    //这一步得到的是：（1）在相机坐标系的坐标点投影到像素平面的坐标predicted_z （2）相机平面的坐标(u,v)相对于相机坐标系坐标p3d的雅可比d_proj_d_p3d

    if(distortionModel == 0){
        TScalar invz = 1.0 / p[2];
        TScalar xp = p[0] * invz;
        TScalar yp = p[1] * invz;
        TScalar r2 = xp * xp + yp * yp;
        const TScalar &l1 = intrinsics[4]; // k1
        const TScalar &l2 = intrinsics[5]; // k2
        // Compute final projected point position
        const TScalar &focal_x = intrinsics[0];
        const TScalar &focal_y = intrinsics[1];
        TScalar x_dis = xp * (1.0 + r2 * (l1 + l2 * r2)) +
                        2 * intrinsics[6] * xp * yp +
                        intrinsics[7] * (r2 + 2 * xp * xp);
        TScalar y_dis = yp * (1.0 + r2 * (l1 + l2 * r2)) +
                        2 * intrinsics[7] * xp * yp +
                        intrinsics[6] * (r2 + 2 * yp * yp);
        x_dis = focal_x * x_dis + intrinsics[2];
        y_dis = focal_y * y_dis + intrinsics[3];
        predicted_z[0] = x_dis;
        predicted_z[1] = y_dis;
        //calculate d_proj_d_p3d
        TScalar rp = 1 + intrinsics[4] * r2 + intrinsics[5] * r2 * r2;
        Eigen::Matrix<TScalar, 2, 3> Cin;
        Cin(0, 0) = invz;
        Cin(0, 1) = 0;
        Cin(0, 2) = -p[0] * invz * invz;
        Cin(1, 0) = 0;
        Cin(1, 1) = invz;
        Cin(1, 2) = -p[1] * invz * invz;
        Eigen::Matrix<TScalar, 2, 2> r1;
        r1(0, 0) = focal_x;
        r1(0, 1) = 0;
        r1(1, 0) = 0;
        r1(1, 1) = focal_y;
        Eigen::Matrix<TScalar, 2, 2> r3;
        // 判断投影过程是否需要去除畸变
        int is_corrected = 1;
        r3(0, 0) = rp + 2 * intrinsics[4] * xp * xp + 4 * intrinsics[5] * xp * xp * xp * xp + 4 * xp * xp * yp * yp * is_corrected +
                2 * intrinsics[6] * yp + 6 * intrinsics[7] * xp;
        r3(0, 1) = 2 * intrinsics[4] * yp + 4 * intrinsics[5] * yp * yp * yp + 4 * xp * xp * yp * is_corrected + 2 * intrinsics[6] * xp + 2 * intrinsics[7] * yp;
        r3(1, 0) = 2 * intrinsics[4] * xp + 4 * intrinsics[5] * xp * xp * xp + 4 * xp * yp * yp * is_corrected + 2 * intrinsics[6] * xp + 2 * intrinsics[7] * yp;
        r3(1, 1) = rp + 2 * intrinsics[4] * yp * yp + 4 * intrinsics[5] * yp * yp * yp * yp + 4 * xp * xp * yp * yp * is_corrected +
                2 * intrinsics[6] * xp + 6 * intrinsics[7] * yp;
        d_proj_d_p3d =  r1 * r3 * Cin;
    }
    else if(distortionModel == 1){
        using KB4 = KannalaBrandtCamera4<TScalar>;
        KB4* kb4 = new KB4(intrinsics);
        kb4->project(p,predicted_z,d_proj_d_p3d);
        delete kb4;
    }
    else{
        std::cout << "unknown distortion model, error!" << std::endl;
    }

    //计算重投影误差redisuals
    Eigen::Map<Eigen::Matrix<TScalar, 2, 1>> res(residuals);
    res = predicted_z - measured_z_;
    //if(abs(res[0]) > 50 || abs(res[1]) > 50) std::cout << "too much error!" << std::endl;
    Eigen::Matrix<TScalar, 2, 2> covariance;
    covariance(0, 0) = 4;
    covariance(0, 1) = 0;
    covariance(1, 0) = 0;
    covariance(1, 1) = 4;
    Eigen::Matrix<TScalar, 2, 2> information;
    information = covariance.inverse().eval();
    Eigen::LLT<Eigen::Matrix<TScalar, 2, 2>> lltofinformation(information);
    Eigen::Matrix<TScalar, 2, 2> squareRootinformation;
    squareRootinformation = lltofinformation.matrixL().transpose();
    res = squareRootinformation * res;

    //接下来计算R、T的雅可比矩阵
    if (jacobians) {
      //首先计算R的
      int i = 0;
      int numControlVerticesR = sensorParameterIndexSO3_;
      int firstRelevantIndexR = std::distance(
          firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
      for (; i < firstRelevantIndexR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          jR1.setZero();
        }
      }
      Eigen::Matrix<TScalar,3,1> w = evaluatorR.evalAngularVelocityLocal();
      Eigen::Matrix<TScalar,3,3> winv = hamilton::skew(w);
      //雅可比矩阵的大小问题？在这里为什么是3，3*splineOrder？
      Eigen::Matrix<TScalar, 3, 3 * 4> jacs;

      // typename So3Spline::angular_jacobian_t J_spline;
      evaluatorR.evalJacobian(jacs);
      int k = 0;
      for (; i < firstRelevantIndexR + 4; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR2(
              jacobians[i]);

          Eigen::Matrix<TScalar, 2, 3> j = squareRootinformation * d_proj_d_p3d * R_CB * R_BW * Xinv *
              jacs.template block<3, 3>(0, 3 * k);
          jR2.template leftCols<3>() = j;
          jR2.template col(3).setZero();
        }
      }
      for (; i < numControlVerticesR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR3(
              jacobians[i]);
          jR3.setZero();
        }
      }

      //然后计算T的
      int numControlVerticesT = sensorParameterIndexEu_;
      int firstRelevantIndexT = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      int current = i;
      for (i = current; i < firstRelevantIndexT + (int)sensorParameterIndexSO3_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT1(
              jacobians[i]);
          jT1.setZero();
        }
      }
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT;
      evaluatorT.evalJacobian(0, jacsT);
      Eigen::Matrix<TScalar, 3, 1> vel = evaluatorT.evalD(1);
      k = 0;
      for (; i < firstRelevantIndexT + current + (int)sensorParameterIndexSO3_; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT2(
              jacobians[i]);
          jT2 = squareRootinformation * d_proj_d_p3d * R_CB * -R_BW *
                 jacsT.template block<3, 3>(0, 3 * k);
        }
      }
      for (; i < numControlVerticesT; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT3(
              jacobians[i]);
          jT3.setZero();
        }
      }

      //jacs for the timeDelay
      /*if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,1>> jTi(jacobians[i]);
          jTi = squareRootinformation * r1 * r3 * Cin * (R_CB * (R_WB * winv).transpose() * p_BX_W - R_CB * R_BW * vel);
      }*/
      i++;

      //jacs for the vectorX
      /*if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,3,Eigen::RowMajor>> jX(jacobians[i]);
          jX = squareRootinformation * d_proj_d_p3d * R_CB * R_BW;
      }*/
    }
    return true;
  }

  void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                               TScalar **jacobians) const {
    Evaluate(parameters, residuals, nullptr);
    const double initial_res_x = residuals[0];
    const double initial_res_y = residuals[1];
    const double eps = 1e-5;

    for (size_t i = 0; i < 4; i++) {
      Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jT(
          jacobians[i]);
      for (int k = 0; k < 3; k++) {
        Eigen::Vector4d qblock(parameters[i][0], parameters[i][1],
                               parameters[i][2], parameters[i][3]);
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Eigen::Matrix<TScalar, 4, 1> oldvalue;
        oldvalue(0) = parameters[i][0];
        oldvalue(1) = parameters[i][1];
        oldvalue(2) = parameters[i][2];
        oldvalue(3) = parameters[i][3];
        Eigen::Matrix<TScalar, 3, 1> epsvec(0, 0, 0);
        epsvec(k) = eps;
        qblock = hamilton::qplus(hamilton::axisAngle2quat(epsvec), qblock);
        parameters[i][0] = qblock(0);
        parameters[i][1] = qblock(1);
        parameters[i][2] = qblock(2);
        parameters[i][3] = qblock(3);
        Evaluate(parameters, residualplus.data(), nullptr);

        Eigen::Matrix<TScalar, 2, 1> temp;
        temp(0, 0) = (residualplus[0] - initial_res_x) / eps;
        temp(1, 0) = (residualplus[1] - initial_res_y) / eps;
        jT.col(k) = temp;
        parameters[i][0] = oldvalue(0);
        parameters[i][1] = oldvalue(1);
        parameters[i][2] = oldvalue(2);
        parameters[i][3] = oldvalue(3);
      }
    }
    for (size_t i = 4; i < 8; i++) {
      TScalar *block = parameters[i];
      Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT(
          jacobians[i]);
      for (size_t j = 0; j < 3; j++) {
        block[j] += eps;
        Eigen::Matrix<TScalar, 2, 1> residualplus;

        Evaluate(parameters, residualplus.data(), nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp(0, 0) = (residualplus[0] - initial_res_x) / eps;
        temp(1, 0) = (residualplus[1] - initial_res_y) / eps;
        jT.col(j) = temp;
        block[j] -= eps;
      }
    }
  }
  ::ceres::LossFunction *cauchyLossFunctionPtr_;

private:
  const splineR_ &spline_;     // share ptr to the SO3 Bspline.
  const Euspline_ &euspline_; // share ptr to the Euclidean Bspline.

  time_t measurementTime_; // time of measurement in sensor clock
  Eigen::Matrix<TScalar, 2, 1> measured_z_;

  typename splineR_::SegmentConstIterator
      firstVertexItSO3_; // time of the first control vertex int he parameters
                         // passed to cost function
  size_t sensorParameterIndexSO3_; // index of the first sensor parameter in the
                                   // parameters passed to the cost function.

  typename Euspline_::SegmentConstIterator
      firstVertexItEu_; // time of the first EU control vertex parameters passed
                        // to cost function
  size_t sensorParameterIndexEu_; // index of the first sensor parameter in the
                                  // parameters passed to the cost function.

  Eigen::Matrix<TScalar, 8, 1>
      intrinsics; //纠正相机畸变的内参
                  //无论是针孔相机模型的radial-tangential畸变模型还是鱼眼相机的Kannala-brandt8畸变模型，纠正相机畸变的内参统统定义为：
                  //fx, fy, cx, cy, k1, k2, k3(p1), k4(p2)
  int distortionModel = 0; //用于判断传入相机的畸变参数模型
                  // 0 stands for radial-tangential; 1 stands for kannala-brandt8

  Eigen::Matrix<TScalar, 3, 3> R_CB; // body frame到相机坐标系的旋转矩阵
  Eigen::Matrix<TScalar, 3, 1> p_CB; // body frame到相机坐标系的平移矩阵
};

class RotationLocalParamization : public ::ceres::Manifold {
public:
  ~RotationLocalParamization() {}
  bool Plus(const double *x, const double *delta,
            double *x_plus_delta) const final {
    Eigen::Map<const Eigen::Matrix<double, 3, 1>> delta_(delta);
    Eigen::Vector4d R(x[0], x[1], x[2], x[3]);
    Eigen::Map<Eigen::Matrix<double, 4, 1>> Rplus(x_plus_delta);
    Rplus = hamilton::qplus(hamilton::axisAngle2quat(delta_), R);

    return true;
  }
  bool PlusJacobian(const double * /*x*/, double *jacobian) const final {
    Eigen::Map<Eigen::Matrix<double, 4, 3, Eigen::RowMajor>> Jp(jacobian);
    Jp.setIdentity();
    return true;
  }

  bool RightMultiplyByPlusJacobian(const double * /*x*/, const int num_rows,
                                   const double *ambient_matrix,
                                   double *tangent_matrix) const final {
    Eigen::Map<const Eigen::Matrix<double, -1, 4, Eigen::RowMajor>> am(ambient_matrix, num_rows, 4);
    Eigen::Map<Eigen::Matrix<double, -1, 3, Eigen::RowMajor>> tm(tangent_matrix, num_rows, 3);
    tm = am.leftCols<3>();
    return true;
  }

  bool Minus(const double* y, const double* x, double* y_minus_x) const final {
    Eigen::Map<const Eigen::Matrix<double, 4, 1>> ym(y);
    Eigen::Map<const Eigen::Matrix<double, 4, 1>> xm(x);
    Eigen::Map<Eigen::Matrix<double, 3, 1>> delta(y_minus_x);
    delta = hamilton::quat2AxisAngle(hamilton::qplus(ym, hamilton::quatInv(xm)));
    return true;
  }

  bool MinusJacobian(const double* /*x*/, double* jacobian) const final {
    Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> Jp(jacobian);
    Jp.setIdentity();
    return true;
  }

  int AmbientSize() const { return 4; }

  int TangentSize() const { return 3; }
};


} // namespace bsplines

#endif // REPROJECTIONFACTORS_HPP
