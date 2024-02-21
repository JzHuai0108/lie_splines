#ifndef INCLUDE_FACTOR_ERRORINTERFACE_HPP_
#define INCLUDE_FACTOR_ERRORINTERFACE_HPP_

#include <vector>
#include <Eigen/Core>

namespace bsplines {
namespace ceres {

class ErrorInterface {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// @brief Constructor
  ErrorInterface() {
  }
  /// @brief Destructor (does nothing).
  virtual ~ErrorInterface() {
  }

  /// @name Sizes
  /// @{

  /// @brief Get dimension of residuals.
  /// @return The residual dimension.
  virtual size_t residualDim() const = 0;

  /// @}
  // Error and Jacobian computation
  /**
   * @brief This evaluates the error term and additionally computes
   *        the Jacobians in the minimal internal representation.
   * @param parameters Pointer to the parameters (see ceres)
   * @param residuals Pointer to the residual vector (see ceres)
   * @param jacobians Pointer to the Jacobians (see ceres)
   * @param jacobiansMinimal Pointer to the minimal Jacobians (equivalent to jacobians).
   * @return Success of the evaluation.
   */
  virtual bool EvaluateWithMinimalJacobians(
      double const* const * parameters, double* residuals, double** jacobians,
      double** jacobiansMinimal) const = 0;

  virtual bool EvaluateWithMinimalJacobiansNumeric(
      double *const * /*parameters*/, double* /*residuals*/, double** /*jacobians*/,
      double** /*jacobiansMinimal*/) const {
    return false;
  }

  /**
   * @brief check analytic Jacobians against numeric Jacobians.
   * @param parameters
   * @param residuals
   * @return true if Jacobians are very close.
   */
  virtual bool checkJacobians(double *const * /*parameters*/) { return false; }

  /// @brief Residual block type as string
  virtual std::string typeInfo() const = 0;
};

}  // namespace ceres
}  // namespace bsplines
#endif /* INCLUDE_FACTOR_ERRORINTERFACE_HPP_ */
