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
#include <ceres/dynamic_cost_function.h>
#include <ceres/loss_function.h>
#include <ceres/manifold.h>

#include <Eigen/Geometry>
#include <cstdlib>

namespace bsplines {
enum class DistortionModel { KannalaBrandt = 0, RadialTangential = 1 };
namespace ceres {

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
                      Eigen::Matrix<Scalar,2,3>* d_proj_d_p3d = nullptr) const {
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
    if (z < Scalar(0.15)) {  // we require a point to be at least 15 cm away from the camera center.
      is_valid = false;
    }
    if (r > Scalar(1e-5)) {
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
      if (d_proj_d_p3d) {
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

        d_proj_d_p3d->setZero();

        (*d_proj_d_p3d)(0, 0) =
            fx *
            (r_theta * r + x * r * d_r_theta_d_theta * d_theta_d_x -
            x * x * r_theta / r) /
            r2;
        (*d_proj_d_p3d)(1, 0) =
            fy * y * (d_r_theta_d_theta * d_theta_d_x * r - x * r_theta / r) /
            r2;

        (*d_proj_d_p3d)(0, 1) =
            fx * x * (d_r_theta_d_theta * d_theta_d_y * r - y * r_theta / r) /
            r2;

        (*d_proj_d_p3d)(1, 1) =
            fy *
            (r_theta * r + y * r * d_r_theta_d_theta * d_theta_d_y -
            y * y * r_theta / r) /
            r2;

        (*d_proj_d_p3d)(0, 2) = fx * x * d_r_theta_d_theta * d_theta_d_z / r;
        (*d_proj_d_p3d)(1, 2) = fy * y * d_r_theta_d_theta * d_theta_d_z / r;
      }
    } else {
      // Check that the point is not cloze to zero norm
      // Sophus::Constants<Scalar>::eqsilonSqrt 1e-5
      proj[0] = fx * x / z + cx;
      proj[1] = fy * y / z + cy;
      if (d_proj_d_p3d) {
        d_proj_d_p3d->setZero();
        const Scalar z2 = z * z;
        (*d_proj_d_p3d)(0, 0) = fx / z;
        (*d_proj_d_p3d)(0, 2) = -fx * x / z2;
        (*d_proj_d_p3d)(1, 1) = fy / z;
        (*d_proj_d_p3d)(1, 2) = -fy * y / z2;
      }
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
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
   private:
    VecN param_;
};

template <typename T>
class RadialTangentialCamera {
public:
  static constexpr int N = 8;  ///< Number of intrinsic parameters.

  using VecN = Eigen::Matrix<T, N, 1>;

  RadialTangentialCamera() { intrinsics.setZero(); }

  /// @brief Construct camera model with given vector of intrinsics
  ///
  /// @param[in] p vector of intrinsic parameters [fx, fy, cx, cy, k1, k2, k3,
  /// k4]
  explicit RadialTangentialCamera(const VecN& p) { intrinsics = p; }

  static std::string getName() { return "rt4"; }

  inline bool project(const Eigen::Matrix<T,3,1>& p,
                      Eigen::Matrix<T,2,1>& predicted_z,
                      Eigen::Matrix<T,2,3>* d_proj_d_p3d = nullptr) const {
    T invz = 1.0 / p[2];
    T xp = p[0] * invz;
    T yp = p[1] * invz;
    T r2 = xp * xp + yp * yp;
    const T &fx = intrinsics[0];
    const T &fy = intrinsics[1];
    const T &cx = intrinsics[2];
    const T &cy = intrinsics[3];
    const T &k1 = intrinsics[4];
    const T &k2 = intrinsics[5];
    const T &p1 = intrinsics[6];
    const T &p2 = intrinsics[7];

    T x_dis = xp * (1.0 + r2 * (k1 + k2 * r2)) +
                    2 * p1 * xp * yp +
                    p2 * (r2 + 2 * xp * xp);
    T y_dis = yp * (1.0 + r2 * (k1 + k2 * r2)) +
                    2 * p2 * xp * yp +
                    p1 * (r2 + 2 * yp * yp);
    x_dis = fx * x_dis + cx;
    y_dis = fy * y_dis + cy;
    predicted_z[0] = x_dis;
    predicted_z[1] = y_dis;

    if (d_proj_d_p3d) {
      Eigen::Matrix<T, 2, 3> Cin;
      Cin(0, 0) = invz;
      Cin(0, 1) = 0;
      Cin(0, 2) = -p[0] * invz * invz;
      Cin(1, 0) = 0;
      Cin(1, 1) = invz;
      Cin(1, 2) = -p[1] * invz * invz;
      Eigen::Matrix<T, 2, 2> r1;
      r1(0, 0) = fx;
      r1(0, 1) = 0;
      r1(1, 0) = 0;
      r1(1, 1) = fy;
      Eigen::Matrix<T, 2, 2> r3;
      /*
        matlab script
        syms xp yp xd yd k1 k2 p1 p2 r2 real
        r2 = xp * xp + yp * yp;

        xd = xp * (1 + k1 * r2 + k2 * r2 * r2) + 2 * p1 * xp * yp  + p2 * (r2 + 2 * xp * xp);
        yd = yp * (1 + k1 * r2 + k2 * r2 * r2) + 2 * p2 * xp * yp  + p1 * (r2 + 2 * yp * yp);
        [diff(xd, xp); diff(xd, yp)]
        [diff(yd, xp); diff(yd, yp)]
      */

      r3(0, 0) = k2*r2*r2 + 6*p2*xp + 2*p1*yp + xp*(2*k1*xp + 4*k2*xp*r2) + k1*r2 + 1;
      r3(0, 1) = 2*p1*xp + 2*p2*yp + xp*(2*k1*yp + 4*k2*yp*r2);
      r3(1, 0) = 2*p1*xp + 2*p2*yp + yp*(2*k1*xp + 4*k2*xp*r2);
      r3(1, 1) = k2*r2*r2 + 2*p2*xp + 6*p1*yp + yp*(2*k1*yp + 4*k2*yp*r2) + k1*r2 + 1;
      *d_proj_d_p3d =  r1 * r3 * Cin;
    }
    if (p[2] < T(0.15)) {
      return false;
    } else {
      return true;
    }
  }
  /// @brief Projections used for unit-tests
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
private:
  VecN intrinsics;
};


template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class ReprojectionFactor : public ::ceres::DynamicCostFunction {
  /* Parameters: 
   * param blocks for the rotation bspline
   * param blocks for the translation bspline
   * time delay
   * 3D point coordinates in the world frame
   * extrinsics: p_CB, q_CB
   */
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

  typedef ::ceres::CostFunction base_t;

  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> splineR_;
  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      Euspline_;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~ReprojectionFactor() {}

  ReprojectionFactor(time_t measurementTime,
                     const Eigen::Matrix<TScalar, 2, 1> &measured_z,
                     const TScalar sigmaz,
                     const Eigen::Matrix<TScalar, 8, 1> &intrinsics, DistortionModel distortionModel,
                     const splineR_ &spline,
                     const Euspline_ &euspline,
                     ::ceres::Manifold *rotationManifold, 
                     ::ceres::Manifold *poseManifold)
      : measurementTime_(measurementTime), measured_z_(measured_z), sigmaz_(sigmaz),
        intrinsics_(intrinsics), distortionModel_(distortionModel),
        spline_(spline), euspline_(euspline),
        rotationManifold_(rotationManifold), poseManifold_(poseManifold) {
    computeSqrtInfo();
  }

  void computeSqrtInfo() {
    Eigen::Matrix<TScalar, 2, 2> covariance;
    covariance(0, 0) = sigmaz_ * sigmaz_;
    covariance(0, 1) = 0;
    covariance(1, 0) = 0;
    covariance(1, 1) = sigmaz_ * sigmaz_;
    Eigen::Matrix<TScalar, 2, 2> information;
    information = covariance.inverse();
    Eigen::LLT<Eigen::Matrix<TScalar, 2, 2>> lltofinformation(information);
    sqrtInfo_ = lltofinformation.matrixL().transpose();
  }

  Eigen::Matrix<TScalar,2,1> unwhitenError(const Eigen::Matrix<TScalar,2,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
  }

  void setControlVertexRange(const std::pair<typename splineR_::SegmentConstIterator, 
        typename splineR_::SegmentConstIterator> &rangeSO3,
    const std::pair<typename Euspline_::SegmentConstIterator, 
        typename Euspline_::SegmentConstIterator> &rangeEu) {
    firstVertexItSO3_ = rangeSO3.first;
    firstVertexItEu_ = rangeEu.first;
    numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
    numTranslationControlPoints_ = std::distance(rangeEu.first, rangeEu.second);
  }

  Eigen::Matrix<TScalar, 2, 1> measurement() const {
    return measured_z_;
  }

  void setJacobiansZero(TScalar **jacobians) const {
    size_t i = 0;
    for (; i < numRotationControlPoints_; ++i) {
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR(
            jacobians[i]);
        jR.setZero();
      }
    }
    for (; i < numRotationControlPoints_ + numTranslationControlPoints_; ++i) {
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT(
            jacobians[i]);
        jT.setZero();
      }
    }
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,1>> jt(jacobians[i]);
      jt.setZero();
    }
    i++;
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,3,Eigen::RowMajor>> jp(jacobians[i]);
      jp.setZero();
    }
    i++;
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,7,Eigen::RowMajor>> jCB(jacobians[i]);
      jCB.setZero();
    }
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    double timeDelay =
        parameters[numRotationControlPoints_+numTranslationControlPoints_][0];
    typename TTimePolicy::duration_t onesec = TTimePolicy::getOne();
    typename TTimePolicy::duration_t timeDelayNs = timeDelay * onesec;
    auto result = spline_.clampTime(measurementTime_ + timeDelayNs);
    auto clampedTime = result.first;
    istimevalid_ = result.second;
    auto evaluatorR = spline_.template getEvaluatorAt<1>(
        clampedTime, parameters, firstVertexItSO3_, numRotationControlPoints_);
    auto evaluatorT = euspline_.template getEvaluatorAt<1>(
        clampedTime, parameters + numRotationControlPoints_, firstVertexItEu_, numTranslationControlPoints_);
    Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>>
      pointW(parameters[numRotationControlPoints_+numTranslationControlPoints_+1]);
    Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>> p_CB(parameters[numRotationControlPoints_+numTranslationControlPoints_+2]);
    Eigen::Map<const Eigen::Quaternion<TScalar>> q_CB(parameters[numRotationControlPoints_+numTranslationControlPoints_+2] + 3);
    typename splineR_::point_t q_WB_coef = evaluatorR.eval();
    typename Euspline_::point_t p_WB = evaluatorT.eval();
    Eigen::Quaternion<TScalar> q_WB(q_WB_coef);
    Eigen::Quaternion<TScalar> q_BW(q_WB.conjugate());
    Eigen::Matrix<TScalar, 3, 1> p_BX_W = pointW - p_WB;
    Eigen::Matrix<TScalar, 3, 1> p = q_CB * q_BW * p_BX_W + p_CB;
    Eigen::Matrix<TScalar, 3, 3> skew_p_BX_W = hamilton::skew(p_BX_W);

    Eigen::Matrix<TScalar, 2, 1> predicted_z;
    Eigen::Matrix<TScalar, 2, 3> d_proj_d_p3d;
    isprojectionvalid_ = false;
    switch (distortionModel_) {
      case DistortionModel::RadialTangential: {
        using RTCamera = RadialTangentialCamera<TScalar>;
        RTCamera rtcam(intrinsics_);
        isprojectionvalid_ = rtcam.project(p, predicted_z, &d_proj_d_p3d);
      } break;
      case DistortionModel::KannalaBrandt: {
        using KB4 = KannalaBrandtCamera4<TScalar>;
        KB4 kb4(intrinsics_);
        isprojectionvalid_ = kb4.project(p,predicted_z, &d_proj_d_p3d);
      } break;
      default:
        std::cerr << "Unknown distortion model " << static_cast<int>(distortionModel_) << std::endl;
        break;
    }

    Eigen::Map<Eigen::Matrix<TScalar, 2, 1>> res(residuals);
    res = predicted_z - measured_z_;
    res = sqrtInfo_ * res;
    if (jacobians) {
      if (!isprojectionvalid_) {
        setJacobiansZero(jacobians);
        return true;
      }
      // rotation
      int i = 0;
      int firstRelevantIndexR = std::distance(
          firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
      for (; i < firstRelevantIndexR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          jR1.setZero();
        }
      }
      Eigen::Matrix<TScalar,3,1> omegaB = evaluatorR.evalAngularVelocityLocal();
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      Eigen::Matrix<TScalar, 2, 3> leftMultiplier = sqrtInfo_ * d_proj_d_p3d * (q_CB * q_WB.conjugate()).toRotationMatrix();
      evaluatorR.evalJacobian(jacs);
      int k = 0;
      for (; i < firstRelevantIndexR + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR2(
              jacobians[i]);

          Eigen::Matrix<TScalar, 2, 3> j = leftMultiplier * skew_p_BX_W *
              jacs.template block<3, 3>(0, 3 * k);
          Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
          rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
          jR2 = j * minusJac;
        }
      }
      for (; i < (int)numRotationControlPoints_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR3(
              jacobians[i]);
          jR3.setZero();
        }
      }

      // translation
      int firstRelevantIndexT = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      for (; i < firstRelevantIndexT + (int)numRotationControlPoints_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT1(
              jacobians[i]);
          jT1.setZero();
        }
      }
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT;
      evaluatorT.evalJacobian(0, jacsT);
      Eigen::Matrix<TScalar, 3, 1> vW = evaluatorT.evalD(1);
      k = 0;
      for (; i < firstRelevantIndexT + ISplineOrder + (int)numRotationControlPoints_; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT2(
              jacobians[i]);
          jT2 = (-leftMultiplier) * jacsT.template block<3, 3>(0, 3 * k);
        }
      }
      for (; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_); ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT3(
              jacobians[i]);
          jT3.setZero();
        }
      }

      // timeDelay
      if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,1>> jTi(jacobians[i]);
          if (istimevalid_)
            jTi = leftMultiplier * (p_BX_W.cross(q_WB * omegaB)  - vW);
          else
            jTi.setZero();
      }
      i++;

      // pointW
      if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,3,Eigen::RowMajor>> jX(jacobians[i]);
          jX = leftMultiplier;
      }
      i++;

      // p_CB, q_CB
      if(jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar,2,7,Eigen::RowMajor>> jCB(jacobians[i]);
          jCB.template leftCols<3>() = sqrtInfo_ * d_proj_d_p3d;
          jCB.template middleCols<3>(3) = sqrtInfo_ * d_proj_d_p3d * hamilton::skew(q_CB * q_BW * (-p_BX_W));
          jCB.template col(6).setZero();
          Eigen::Matrix<TScalar, 6, 7, Eigen::RowMajor> minusJac;
          poseManifold_->MinusJacobian(parameters[i], minusJac.data());
          jCB = jCB.template leftCols<6>() * minusJac;
      }
    }
    return true;
  }

  void EvaluateNumericJacobian(TScalar **parameters, TScalar *residuals,
                               TScalar **jacobians) const {
    Evaluate(parameters, residuals, nullptr);
    const double initial_res_x = residuals[0];
    const double initial_res_y = residuals[1];
    double eps = 1e-5;
    if (jacobians) {
      if (!isprojectionvalid_) {
        setJacobiansZero(jacobians);
        return;
      }
      for (size_t i = 0; i < numRotationControlPoints_; i++) {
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
          temp[0] = (residualplus[0] - initial_res_x) / eps;
          temp[1] = (residualplus[1] - initial_res_y) / eps;
          jT.col(k) = temp;
          parameters[i][0] = oldvalue(0);
          parameters[i][1] = oldvalue(1);
          parameters[i][2] = oldvalue(2);
          parameters[i][3] = oldvalue(3);
        }
        jT.col(3).setZero();
      }
      for (size_t i = numRotationControlPoints_; i < numRotationControlPoints_+numTranslationControlPoints_; i++) {
        TScalar *block = parameters[i];
        Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT(
            jacobians[i]);
        for (size_t j = 0; j < 3; j++) {
          block[j] += eps;
          Eigen::Matrix<TScalar, 2, 1> residualplus;

          Evaluate(parameters, residualplus.data(), nullptr);
          Eigen::Matrix<TScalar, 2, 1> temp;
          temp[0] = (residualplus[0] - initial_res_x) / eps;
          temp[1] = (residualplus[1] - initial_res_y) / eps;
          jT.col(j) = temp;
          block[j] -= eps;
        }
      }
      // time delay
      TScalar *block = parameters[numRotationControlPoints_ + numTranslationControlPoints_];
      Eigen::Map<Eigen::Matrix<TScalar, 2, 1>> jTi(jacobians[numRotationControlPoints_ + numTranslationControlPoints_]);
      if (istimevalid_) {
        block[0] += eps;
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Evaluate(parameters,residualplus.data(),nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp[0] = (residualplus[0] - initial_res_x) / eps;
        temp[1] = (residualplus[1] - initial_res_y) / eps;
        jTi.col(0) = temp;
        block[0] -= eps;
      } else {
        jTi.setZero();
      }

      // point W
      TScalar *pw = parameters[numRotationControlPoints_ + numTranslationControlPoints_ + 1];
      Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jpw(jacobians[numRotationControlPoints_ + numTranslationControlPoints_ + 1]);
      for (size_t j = 0; j < 3; ++j) {
        pw[j] += eps;
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Evaluate(parameters,residualplus.data(),nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp[0] = (residualplus[0] - initial_res_x) / eps;
        temp[1] = (residualplus[1] - initial_res_y) / eps;
        jpw.col(j) = temp;
        pw[j] -= eps;
      }

      // p_CB, q_CB
      TScalar *p_CB = parameters[numRotationControlPoints_ + numTranslationControlPoints_ + 2];
      TScalar *q_CB = parameters[numRotationControlPoints_ + numTranslationControlPoints_ + 2] + 3;
      Eigen::Map<Eigen::Matrix<TScalar, 2, 7, Eigen::RowMajor>> jCB(jacobians[numRotationControlPoints_ + numTranslationControlPoints_ + 2]);
      for (size_t j = 0; j < 3; ++j) {
        p_CB[j] += eps;
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Evaluate(parameters,residualplus.data(),nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp[0] = (residualplus[0] - initial_res_x) / eps;
        temp[1] = (residualplus[1] - initial_res_y) / eps;
        jCB.col(j) = temp;
        p_CB[j] -= eps;
      }
      Eigen::Map<Eigen::Matrix<TScalar, 4, 1>> q_CB_handle(q_CB);
      Eigen::Matrix<TScalar, 4, 1> ref_q_CB = q_CB_handle;
      for (size_t j = 0; j < 3; ++j) {
        Eigen::Matrix<TScalar, 3, 1> delta;
        delta.setZero();
        delta[j] = eps;
        Eigen::Matrix<TScalar, 4, 1> q_CB_plus = hamilton::qplus(hamilton::axisAngle2quat(delta), ref_q_CB);
        q_CB_handle = q_CB_plus;
        Eigen::Matrix<TScalar, 2, 1> residualplus;
        Evaluate(parameters,residualplus.data(),nullptr);
        Eigen::Matrix<TScalar, 2, 1> temp;
        temp[0] = (residualplus[0] - initial_res_x) / eps;
        temp[1] = (residualplus[1] - initial_res_y) / eps;
        jCB.col(j+3) = temp;
        q_CB_handle = ref_q_CB;
      }
      jCB.col(6).setZero();
    }
  }

private:
  size_t numRotationControlPoints_;
  size_t numTranslationControlPoints_;

  time_t measurementTime_;
  Eigen::Matrix<TScalar, 2, 1> measured_z_;
  TScalar sigmaz_;

  typename splineR_::SegmentConstIterator
      firstVertexItSO3_;

  typename Euspline_::SegmentConstIterator
      firstVertexItEu_;
  // fx, fy, cx, cy, k1, k2, k3(p1), k4(p2)
  Eigen::Matrix<TScalar, 8, 1> intrinsics_;
  DistortionModel distortionModel_; // 0 radial-tangential; 1 kannala-brandt8

  const splineR_ &spline_;
  const Euspline_ &euspline_;
  ::ceres::Manifold *rotationManifold_;
  ::ceres::Manifold *poseManifold_;
  Eigen::Matrix<TScalar, 2, 2> sqrtInfo_;

  mutable bool isprojectionvalid_; 
  mutable bool istimevalid_;
};

template <int ISplineOrder = Eigen::Dynamic,
          typename TTimePolicy = bsplines::NsecTimePolicy,
          typename TScalar = double>
class HPReprojectionFactor : public ::ceres::DynamicCostFunction {
  /* Parameters: 
   * param blocks for the rotation bspline
   * param blocks for the translation bspline
   * time delay
   * 4D homogeneous point coordinates in the world frame, [X,Y,Z,W]. x = X/W, y = Y/W, z = Z/W.
   * extrinsics: p_BC, q_BC
   */
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW;

  typedef ::ceres::CostFunction base_t;

  typedef bsplines::SO3BSpline<ISplineOrder, TTimePolicy> splineR_;
  typedef bsplines::EuclideanBSpline<ISplineOrder, 3, TTimePolicy, TScalar>
      Euspline_;
  typedef typename TTimePolicy::time_t time_t;

  virtual ~HPReprojectionFactor() {}

  HPReprojectionFactor(time_t measurementTime,
                     const Eigen::Matrix<TScalar, 2, 1> &measured_z,
                     const TScalar sigmaz,
                     const Eigen::Matrix<TScalar, 8, 1> &intrinsics, DistortionModel distortionModel,
                     const splineR_ &spline,
                     const Euspline_ &euspline,
                     ::ceres::Manifold *rotationManifold, 
                     ::ceres::Manifold *poseManifold)
      : measurementTime_(measurementTime), measured_z_(measured_z), sigmaz_(sigmaz),
        intrinsics_(intrinsics), distortionModel_(distortionModel),
        spline_(spline), euspline_(euspline),
        rotationManifold_(rotationManifold), poseManifold_(poseManifold) {
    computeSqrtInfo();
  }

  void computeSqrtInfo() {
    Eigen::Matrix<TScalar, 2, 2> covariance;
    covariance(0, 0) = sigmaz_ * sigmaz_;
    covariance(0, 1) = 0;
    covariance(1, 0) = 0;
    covariance(1, 1) = sigmaz_ * sigmaz_;
    Eigen::Matrix<TScalar, 2, 2> information;
    information = covariance.inverse();
    Eigen::LLT<Eigen::Matrix<TScalar, 2, 2>> lltofinformation(information);
    sqrtInfo_ = lltofinformation.matrixL().transpose();
  }
  /**
   * @brief compute the raw error given the normalized error
   * @warning this costly function is for debugging only.
   */
  Eigen::Matrix<TScalar,2,1> unwhitenError(const Eigen::Matrix<TScalar,2,1> &whitened_error) const {
        return sqrtInfo_.inverse() * whitened_error;
  }

  void setControlVertexRange(const std::pair<typename splineR_::SegmentConstIterator, 
          typename splineR_::SegmentConstIterator> &rangeSO3,
      const std::pair<typename Euspline_::SegmentConstIterator, 
          typename Euspline_::SegmentConstIterator> &rangeEu) {
    firstVertexItSO3_ = rangeSO3.first;
    firstVertexItEu_ = rangeEu.first;
    numRotationControlPoints_ = std::distance(rangeSO3.first, rangeSO3.second);
    numTranslationControlPoints_ = std::distance(rangeEu.first, rangeEu.second);
  }

  Eigen::Matrix<TScalar, 2, 1> measurement() const {
    return measured_z_;
  }

  void setJacobiansZero(TScalar **jacobians) const {
    size_t i = 0;
    for (; i < numRotationControlPoints_; ++i) {
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR(
            jacobians[i]);
        jR.setZero();
      }
    }
    for (; i < numRotationControlPoints_ + numTranslationControlPoints_; ++i) {
      if (jacobians[i]) {
        Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT(
            jacobians[i]);
        jT.setZero();
      }
    }
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,1>> jt(jacobians[i]);
      jt.setZero();
    }
    i++;
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,4,Eigen::RowMajor>> jp(jacobians[i]);
      jp.setZero();
    }
    i++;
    if (jacobians[i]) {
      Eigen::Map<Eigen::Matrix<TScalar,2,7,Eigen::RowMajor>> jBC(jacobians[i]);
      jBC.setZero();
    }
  }

  bool Evaluate(TScalar const *const *parameters, TScalar *residuals,
                TScalar **jacobians) const final {
    double timeDelay =
        parameters[numRotationControlPoints_+numTranslationControlPoints_][0];
    typename TTimePolicy::duration_t onesec = TTimePolicy::getOne();
    typename TTimePolicy::duration_t timeDelayNs = timeDelay * onesec;
    auto result = spline_.clampTime(measurementTime_ + timeDelayNs);
    auto clampedTime = result.first;
    istimevalid_ = result.second;
    auto evaluatorR = spline_.template getEvaluatorAt<1>(
        clampedTime, parameters, firstVertexItSO3_, numRotationControlPoints_);
    auto evaluatorT = euspline_.template getEvaluatorAt<1>(
        clampedTime, parameters + numRotationControlPoints_, firstVertexItEu_, numTranslationControlPoints_);
    Eigen::Map<const Eigen::Matrix<TScalar, 4, 1>>
      pointW(parameters[numRotationControlPoints_+numTranslationControlPoints_+1]);
    Eigen::Matrix<TScalar, 4, 1> hpW = pointW;

    Eigen::Map<const Eigen::Matrix<TScalar, 3, 1>> p_BC(parameters[numRotationControlPoints_+numTranslationControlPoints_+2]);
    Eigen::Map<const Eigen::Quaternion<TScalar>> q_BC(parameters[numRotationControlPoints_+numTranslationControlPoints_+2] + 3);
    typename splineR_::point_t q_WB_coef = evaluatorR.eval();
    typename Euspline_::point_t p_WB = evaluatorT.eval();
    Eigen::Quaternion<TScalar> q_WB(q_WB_coef);
    Eigen::Quaternion<TScalar> q_BW(q_WB.conjugate());
    Eigen::Quaternion<TScalar> q_CB = q_BC.conjugate();

    // [qT, -qT p] [hv; hw] = qT * (hv - p hw), hw
    // [q, p] [hv; hw] = q * hv + p * hw, hw

    Eigen::Matrix<TScalar, 3, 1> p_BX_W = hpW.template head<3>() - p_WB * hpW[3];
    Eigen::Matrix<TScalar, 3, 1> p_CX_B = q_BW * p_BX_W - p_BC * hpW[3];
    Eigen::Matrix<TScalar, 3, 1> p = q_CB * p_CX_B;
    Eigen::Matrix<TScalar, 3, 3> skew_p_BX_W = hamilton::skew(p_BX_W);
    Eigen::Matrix<TScalar, 3, 3> skew_p_CX_B = hamilton::skew(p_CX_B);
    // dp_dhw = q_CB * (q_BW * (-p_WB) - p_BC)
    Eigen::Matrix<TScalar, 2, 1> predicted_z;
    Eigen::Matrix<TScalar, 2, 3> d_proj_d_p3d;
    isprojectionvalid_ = false;
    switch (distortionModel_) {
      case DistortionModel::RadialTangential: {
        using RTCamera = RadialTangentialCamera<TScalar>;
        RTCamera rtcam(intrinsics_);
        isprojectionvalid_ = rtcam.project(p, predicted_z, &d_proj_d_p3d);
      } break;
      case DistortionModel::KannalaBrandt: {
        using KB4 = KannalaBrandtCamera4<TScalar>;
        KB4 kb4(intrinsics_);
        isprojectionvalid_ = kb4.project(p,predicted_z, &d_proj_d_p3d);
      } break;
      default:
        std::cerr << "Unknown distortion model " << static_cast<int>(distortionModel_) << std::endl;
        break;
    }

    Eigen::Map<Eigen::Matrix<TScalar, 2, 1>> res(residuals);
    if (isprojectionvalid_) {
      res = sqrtInfo_ * (predicted_z - measured_z_);
      CHECK(!res.hasNaN()) << "residuals has NaN: " << predicted_z.transpose() 
          << " " << measured_z_.transpose() << " sqrt " << sqrtInfo_;
    } else {
      res.setZero();
    }

    if (jacobians) {
      if (!isprojectionvalid_) {
        setJacobiansZero(jacobians);
        return true;
      }
      // rotation
      int i = 0;
      int firstRelevantIndexR = std::distance(
          firstVertexItSO3_, evaluatorR.getFirstRelevantSegmentIterator());
      for (; i < firstRelevantIndexR; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jR1(
              jacobians[i]);
          jR1.setZero();
        }
      }
      Eigen::Matrix<TScalar,3,1> omegaB = evaluatorR.evalAngularVelocityLocal();
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacs;
      Eigen::Matrix<TScalar, 2, 3> leftMultiplier = sqrtInfo_ * d_proj_d_p3d * (q_CB * q_WB.conjugate()).toRotationMatrix();
      evaluatorR.evalJacobian(jacs);
      int k = 0;
      for (; i < firstRelevantIndexR + ISplineOrder; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR2(
              jacobians[i]);

          Eigen::Matrix<TScalar, 2, 3> j = leftMultiplier * skew_p_BX_W *
              jacs.template block<3, 3>(0, 3 * k);
          Eigen::Matrix<TScalar, 3, 4, Eigen::RowMajor> minusJac;
          rotationManifold_->MinusJacobian(parameters[i], minusJac.data());
          jR2 = j * minusJac;
        }
      }
      for (; i < (int)numRotationControlPoints_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 4, Eigen::RowMajor>> jR3(
              jacobians[i]);
          jR3.setZero();
        }
      }

      // translation
      int firstRelevantIndexT = std::distance(
          firstVertexItEu_, evaluatorT.getFirstRelevantSegmentIterator());
      for (; i < firstRelevantIndexT + (int)numRotationControlPoints_; ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT1(
              jacobians[i]);
          jT1.setZero();
        }
      }
      Eigen::Matrix<TScalar, 3, 3 * ISplineOrder> jacsT;
      evaluatorT.evalJacobian(0, jacsT);
      Eigen::Matrix<TScalar, 3, 1> vW = evaluatorT.evalD(1);
      k = 0;
      for (; i < firstRelevantIndexT + ISplineOrder + (int)numRotationControlPoints_; ++i, ++k) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT2(
              jacobians[i]);
          jT2 = (-leftMultiplier) * (hpW[3] * jacsT.template block<3, 3>(0, 3 * k));
        }
      }
      for (; i < (int)(numRotationControlPoints_ + numTranslationControlPoints_); ++i) {
        if (jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar, 2, 3, Eigen::RowMajor>> jT3(
              jacobians[i]);
          jT3.setZero();
        }
      }

      // timeDelay
      if(jacobians[i]){
          Eigen::Map<Eigen::Matrix<TScalar,2,1>> jTi(jacobians[i]);
          if (istimevalid_)
            jTi = leftMultiplier * (p_BX_W.cross(q_WB * omegaB)  - vW);
          else
            jTi.setZero();
      }
      i++;
      Eigen::Matrix<TScalar, 3, 3> R_CB = q_CB.toRotationMatrix();
      // pointW
      if(jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar,2,4,Eigen::RowMajor>> jX(jacobians[i]);
          jX.template leftCols<3>() = leftMultiplier;
          jX.col(3) = leftMultiplier * (-p_WB) + sqrtInfo_ * d_proj_d_p3d * R_CB * (-p_BC);
      }
      i++;

      // p_BC, q_BC
      if(jacobians[i]) {
          Eigen::Map<Eigen::Matrix<TScalar,2,7,Eigen::RowMajor>> jBC(jacobians[i]);
          jBC.template leftCols<3>() = sqrtInfo_ * d_proj_d_p3d * (R_CB * -hpW[3]);
          jBC.template middleCols<3>(3) = sqrtInfo_ * d_proj_d_p3d * R_CB * skew_p_CX_B;
          jBC.template col(6).setZero();
          Eigen::Matrix<TScalar, 6, 7, Eigen::RowMajor> minusJac;
          poseManifold_->MinusJacobian(parameters[i], minusJac.data());
          jBC = jBC.template leftCols<6>() * minusJac;
      }
    }
    return true;
  }

  template <class JScalar>
  bool operator()(JScalar const* const* parameters, JScalar *residuals) const {
    JScalar stime = parameters[numRotationControlPoints_+numTranslationControlPoints_][0];
    JScalar mtime(TTimePolicy::getTimeAsDouble(measurementTime_));
    auto result = spline_.template clampTimeJet(mtime + stime);
    JScalar clampedTime = result.first;
    istimevalid_ = result.second;

    auto evaluatorR = spline_.template getEvaluatorJetAt<JScalar, 0>(
        clampedTime, parameters, firstVertexItSO3_, numRotationControlPoints_);
    auto evaluatorT = euspline_.template getEvaluatorJetAt<JScalar, 0>(
        clampedTime, parameters + numRotationControlPoints_, firstVertexItEu_, numTranslationControlPoints_);
    Eigen::Map<const Eigen::Matrix<JScalar, 4, 1>>
      pointW(parameters[numRotationControlPoints_+numTranslationControlPoints_+1]);
    Eigen::Matrix<JScalar, 4, 1> hpW = pointW;

    Eigen::Map<const Eigen::Matrix<JScalar, 3, 1>> p_BC(parameters[numRotationControlPoints_+numTranslationControlPoints_+2]);
    Eigen::Map<const Eigen::Quaternion<JScalar>> q_BC(parameters[numRotationControlPoints_+numTranslationControlPoints_+2] + 3);
    Eigen::Matrix<JScalar, 4, 1> q_WB_coef = evaluatorR.eval();
    Eigen::Matrix<JScalar, 3, 1> p_WB = evaluatorT.eval();
    Eigen::Quaternion<JScalar> q_WB(q_WB_coef);
    Eigen::Quaternion<JScalar> q_BW(q_WB.conjugate());
    Eigen::Quaternion<JScalar> q_CB = q_BC.conjugate();

    // [qT, -qT p] [hv; hw] = qT * (hv - p hw), hw
    // [q, p] [hv; hw] = q * hv + p * hw, hw

    Eigen::Matrix<TScalar, 3, 1> p_BX_W = hpW.template head<3>() - p_WB * hpW[3];
    Eigen::Matrix<TScalar, 3, 1> p_CX_B = q_BW * p_BX_W - p_BC * hpW[3];
    Eigen::Matrix<TScalar, 3, 1> p = q_CB * p_CX_B;

    // dp_dhw = q_CB * (q_BW * -p_WB - p_BC)
    Eigen::Matrix<JScalar, 2, 1> predicted_z;
    isprojectionvalid_ = false;
    switch (distortionModel_) {
      case DistortionModel::RadialTangential: {
        using RTCamera = RadialTangentialCamera<JScalar>;
        RTCamera rtcam(intrinsics_.template cast<JScalar>());
        isprojectionvalid_ = rtcam.project(p, predicted_z, nullptr);
      } break;
      case DistortionModel::KannalaBrandt: {
        using KB4 = KannalaBrandtCamera4<JScalar>;
        KB4 kb4(intrinsics_.template cast<JScalar>());
        isprojectionvalid_ = kb4.project(p,predicted_z, nullptr);
      } break;
      default:
        std::cerr << "Unknown distortion model " << static_cast<int>(distortionModel_) << std::endl;
        break;
    }

    Eigen::Map<Eigen::Matrix<JScalar, 2, 1>> res(residuals);
    res = predicted_z - measured_z_.template cast<JScalar>();
    res = sqrtInfo_.template cast<JScalar>() * res;
    return true;
  }

private:
  size_t numRotationControlPoints_;
  size_t numTranslationControlPoints_;

  time_t measurementTime_;
  Eigen::Matrix<TScalar, 2, 1> measured_z_;
  TScalar sigmaz_;

  typename splineR_::SegmentConstIterator firstVertexItSO3_;

  typename Euspline_::SegmentConstIterator firstVertexItEu_;
  // fx, fy, cx, cy, k1, k2, k3(p1), k4(p2)
  Eigen::Matrix<TScalar, 8, 1> intrinsics_;
  DistortionModel distortionModel_; // 0 radial-tangential; 1 kannala-brandt8

  const splineR_ &spline_;
  const Euspline_ &euspline_;
  ::ceres::Manifold *rotationManifold_;
  ::ceres::Manifold *poseManifold_;
  Eigen::Matrix<TScalar, 2, 2> sqrtInfo_;

  mutable bool isprojectionvalid_; 
  mutable bool istimevalid_;
};


} // namespace ceres
} // namespace bsplines
#endif // REPROJECTIONFACTORS_HPP
