/*********************************************************************************
 *  OKVIS - Open Keyframe-based Visual-Inertial SLAM
 *  Copyright (c) 2015, Autonomous Systems Lab / ETH Zurich
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions are met:
 * 
 *   * Redistributions of source code must retain the above copyright notice,
 *     this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright notice,
 *     this list of conditions and the following disclaimer in the documentation
 *     and/or other materials provided with the distribution.
 *   * Neither the name of Autonomous Systems Lab / ETH Zurich nor the names of
 *     its contributors may be used to endorse or promote products derived from
 *     this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 *  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 *  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 *  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *  Created on: Sep 12, 2013
 *      Author: Stefan Leutenegger (s.leutenegger@imperial.ac.uk)
 *********************************************************************************/

/**
 * @file ceres/MarginalizationError.hpp
 * @brief Header file for the MarginalizationError class.
 * @author Stefan Leutenegger
 */

#ifndef INCLUDE_BSPLINES_CERES_MARGINALIZATIONERROR_HPP_
#define INCLUDE_BSPLINES_CERES_MARGINALIZATIONERROR_HPP_

#include <vector>
#include <deque>
#include <map>
#include <memory>
#include <Eigen/Core>
//#include <bsplines_okvis/Transformation.hpp>
// #include <bsplines_okvis/Measurements.hpp>
// #include <bsplines_okvis/Variables.hpp>
#include <ceres/cost_function.h>
#include <ceres/loss_function.h>

#include <ceres/manifold.h>
// #include <bsplines_okvis/assert_macros.hpp>
#include <glog/logging.h>

namespace bsplines {
namespace ceres {

struct ParameterBlockMeta {
  double *blockPtr;
  uint64_t blockId;
  const ::ceres::Manifold *manifold;
  bool fixed;
  int ambientSize;
  int tangentSize;
  bool isLandmark;

  ParameterBlockMeta(double *_blockPtr, uint64_t _blockId, 
                     const ::ceres::Manifold *_manifold, bool _fixed,
                     int _ambientSize, int _tangentSize, bool _isLandmark)
      : blockPtr(_blockPtr),
        blockId(_blockId),
        manifold(_manifold),
        fixed(_fixed),
        ambientSize(_ambientSize),
        tangentSize(_tangentSize),
        isLandmark(_isLandmark) {
  }
};

// struct ResidualSpec {
//   std::shared_ptr<::ceres::CostFunction> error_interface;
//   std::vector<ParameterBlockMeta> param_block_specs;
//   std::shared_ptr<::ceres::LossFunction> loss_function;

//   ResidualSpec(std::shared_ptr<::ceres::CostFunction> _error_interface,
//                const std::vector<ParameterBlockMeta> &_param_block_specs,
//                std::shared_ptr<::ceres::LossFunction> _loss_function)
//       : error_interface(_error_interface),
//         param_block_specs(_param_block_specs),
//         loss_function(_loss_function) {
//   }
// };

class MarginalizationInfo {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  virtual ~MarginalizationInfo() {}

  MarginalizationInfo();

  void computeError(double const* const * parameters, double* residuals) const;

  void computeJacobians(double** jacobians, double** jacobiansMinimal) const;

  /// \brief Add one residual to this marginalisation error. This means, it will get linearised.
  /// \warning Note that once added here, it will be removed from the okvis::ceres::Map and stay linerised
  ///          at exactly the point passed here.
  /// @param[in] residualBlockId Residual block id, the corresponding term of which will be added.
  bool addResidualBlock(std::shared_ptr<::ceres::CostFunction> errorInterfacePtr, const std::vector<ParameterBlockMeta> &parameters,
      ::ceres::LossFunction *lossFunction);

  /// \brief Info: is this parameter block connected to this marginalization error?
  /// @param[in] parameterBlockId Parameter block id of interest.
  bool isParameterBlockConnected(uint64_t parameterBlockId);

  /// \brief Marginalise out a set of parameter blocks.
  /// \warning The parameter blocks to be marginalised must have been added before.
  ///          Also: make sure to add all the needed residual blocks beforehand for this to make sense.
  /// \return False if not all necessary residual blocks were added before.
  bool marginalizeOut(const std::vector<uint64_t> & parameterBlockIds,
                      const std::vector<bool> & keepParameterBlocks =
                          std::vector<bool>());

  /// \brief This must be called before optimization after adding residual blocks and/or marginalizing,
  ///        since it performs all the lhs and rhs computations on from a given _H and _b.
  void updateErrorComputation();

  /// \brief Call this in order to (re-)add this error term after whenever it had been modified.
  /// @param[in] parameterBlockIds Parameter block IDs in question.
  void getParameterBlockIds(std::vector<uint64_t>& parameterBlockIds);

  void getParameterBlockPtrs(std::vector<double*>& parameterBlockPtrs);

  void getParameterBlockSizes(std::vector<int> *parameterBlockSizes) const;

  const Eigen::MatrixXd& H() const {
    return H_;
  }

  bool errorComputationValid() const {
    return errorComputationValid_;
  }

  int num_residuals() const {
    return H_.rows();
  }

  size_t parameterBlocks() const
  {
    return parameterBlockInfos_.size();
  }

 protected:
  /// \brief Checks the internal datastructure (debug)
  void check();

  /// \brief Computes the linearized deviation from the references (linearization points)
  bool computeDeltaChi(double const* const * parameters,
                       Eigen::VectorXd& DeltaChi) const;  // use the provided estimates

  /// \brief Split for Schur complement op.
  template<typename Derived_A, typename Derived_U, typename Derived_W,
      typename Derived_V>
  static void splitSymmetricMatrix(
      const std::vector<std::pair<int, int> >& marginalizationStartIdxAndLengthPairs,
      const Eigen::MatrixBase<Derived_A>& A,  // input
      const Eigen::MatrixBase<Derived_U>& U,  // output
      const Eigen::MatrixBase<Derived_W>& W,  // output
      const Eigen::MatrixBase<Derived_V>& V);  // output

  /// \brief Split for Schur complement op.
  template<typename Derived_b, typename Derived_b_a, typename Derived_b_b>
  static void splitVector(
      const std::vector<std::pair<int, int> >& marginalizationStartIdxAndLengthPairs,
      const Eigen::MatrixBase<Derived_b>& b,  // input
      const Eigen::MatrixBase<Derived_b_a>& b_a,  // output
      const Eigen::MatrixBase<Derived_b_b>& b_b);  // output

  /// @name The internal storage of the linearised system.
  /// lhs and rhs:
  /// H_*delta_Chi = _b - H_*Delta_Chi .
  /// the lhs Hessian matrix is decomposed as _H = J^T*J = _U*S*_U^T ,
  /// the rhs is decomposed as _b - _H*Delta_Chi = -J^T * (-pinv(J^T) * _b + J*Delta_Chi) ,
  /// i.e. we have the ceres standard form with weighted Jacobians _J,
  /// an identity information matrix, and an error
  /// _e = -pinv(J^T) * _b + J*Delta_Chi .
  /// _e = _e0 + J*Delta_Chi .
  /// @{
  Eigen::MatrixXd H_;  ///< lhs - Hessian
  Eigen::VectorXd b0_;  ///<  rhs constant part
  Eigen::VectorXd e0_;  ///<  _e0 := pinv(J^T) * _b0
  Eigen::MatrixXd J_;  ///<  Jacobian such that _J^T * J == _H
  Eigen::MatrixXd U_;  ///<  H_ = _U*_S*_U^T lhs Eigen decomposition
  Eigen::VectorXd S_;  ///<  singular values
  Eigen::VectorXd S_sqrt_;  ///<  cwise sqrt of _S, i.e. _S_sqrt*_S_sqrt=_S; _J=_U^T*_S_sqrt
  Eigen::VectorXd S_pinv_;  ///<  pseudo inverse of _S
  Eigen::VectorXd S_pinv_sqrt_;  ///<  cwise sqrt of _S_pinv, i.e. pinv(J^T)=_U^T*_S_pinv_sqrt
  Eigen::VectorXd p_;
  Eigen::VectorXd p_inv_;
  volatile bool errorComputationValid_;  ///<  adding residual blocks will invalidate this. before optimizing, call updateErrorComputation()

  /// \brief Book-keeping of the ordering.
  struct ParameterBlockInfo
  {
    uint64_t parameterBlockId;
    // Warning: To use the marg factor properly, this block should not change address after initialized.
    // That is, the variables in the marg factor when used in ceres solver should not be copied or reallocated.
    double *parameterBlockPtr;
    const ::ceres::Manifold *manifold;
    size_t orderingIdx;
    size_t dimension;
    size_t minimalDimension;
    bool fixed;
    std::shared_ptr<double> linearizationPoint;
    bool isLandmark;
    ParameterBlockInfo()
        : parameterBlockId(0u),
          parameterBlockPtr(nullptr),
          orderingIdx(0),
          dimension(0),
          minimalDimension(0),
          fixed(false),
          isLandmark(false)
    { }
    ParameterBlockInfo(const ParameterBlockMeta &blockspec,
                       size_t orderingIdx, bool isLandmark)
        : parameterBlockId(blockspec.blockId),
          parameterBlockPtr(blockspec.blockPtr),
          manifold(blockspec.manifold),
          orderingIdx(orderingIdx),
          dimension(blockspec.ambientSize),
          minimalDimension(blockspec.tangentSize),
          fixed(blockspec.fixed),
          isLandmark(isLandmark)
    {
      if (fixed) {
        minimalDimension = 0;
		  }
      linearizationPoint.reset(new double[dimension],
                               std::default_delete<double[]>());
      memcpy(linearizationPoint.get(), blockspec.blockPtr,
             dimension * sizeof(double));
    }

    /// \brief Reset the linearisation point. Use with caution.
    void resetLinearizationPoint(const double *parameterBlockPtr)
    {
      memcpy(linearizationPoint.get(), parameterBlockPtr,
             dimension * sizeof(double));
    }
  };

  std::vector<ParameterBlockInfo> parameterBlockInfos_;  ///< Book keeper.
  std::map<uint64_t, size_t> parameterBlockId2parameterBlockInfoIdx_;  ///< Maps parameter block Ids to index in _parameterBlockInfos
  size_t denseIndices_;  ///< Keep track of the size of the dense part of the equation system

  /// @}

};

/**
 * @brief The MarginalizationError class. This is a cost function that
 * jhuai: marg factor is a prior factor e for a list of variables
 * e = e0 + J * (x - x0) where x0 is the linearization point, e0 the residual at linearization
 * e0 = -J^(-T) b0
 * J can be seen as the sqrt info matrix, J^T J = H.
 * The resulting contribution to the least squares system is J^T J (x - x0) = J^T -e0 = b0.
 */
class MarginalizationError : public ::ceres::CostFunction
{
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// \brief The base class type.
  typedef ::ceres::CostFunction base_t;

  /// \brief Trivial destructor.
  virtual ~MarginalizationError()
  {
  }

  /// \brief Default constructor. Initialises a new okvis::ceres::Map.
  MarginalizationError(std::shared_ptr<const ceres::MarginalizationInfo> marg_info);


  // error term and Jacobian implementation (inherited pure virtuals from ::ceres::CostFunction)
  /**
    * @brief This evaluates the error term and additionally computes the Jacobians.
    * @param parameters Pointer to the parameters (see ceres)
    * @param residuals Pointer to the residual vector (see ceres)
    * @param jacobians Pointer to the Jacobians (see ceres)
    * @return success of th evaluation.
    */
  virtual bool Evaluate(double const* const * parameters, double* residuals,
                        double** jacobians) const;

  /**
   * @brief This evaluates the error term and additionally computes
   *        the Jacobians in the minimal internal representation.
   * @param parameters Pointer to the parameters (see ceres)
   * @param residuals Pointer to the residual vector (see ceres)
   * @param jacobians Pointer to the Jacobians (see ceres)
   * @param jacobiansMinimal Pointer to the minimal Jacobians (equivalent to jacobians).
   * @return Success of the evaluation.
   */
  bool EvaluateWithMinimalJacobians(double const* const * parameters,
                                    double* residuals, double** jacobians,
                                    double** jacobiansMinimal) const;

  /// \brief Residual dimension.
  size_t residualDim() const
  {
    return base_t::num_residuals();
  }

  /// \brief Number of parameter blocks.
  size_t parameterBlocks() const
  {
    return base_t::parameter_block_sizes().size();
  }

  /// \brief Dimension of an individual parameter block.
  /// @param[in] parameterBlockId ID of the parameter block of interest.
  /// \return The dimension.
  size_t parameterBlockDim(size_t parameterBlockId) const
  {
    return base_t::parameter_block_sizes().at(parameterBlockId);
  }

  /// @brief Return parameter block type as string
  virtual std::string typeInfo() const
  {
    return "MarginalizationError";
  }

 protected:
  std::shared_ptr<const ceres::MarginalizationInfo> marg_info_;
};

}  // namespace ceres
}  // namespace bsplines
#include "impl/MarginalizationError.hpp"

#endif /* INCLUDE_BSPLINES_CERES_MARGINALIZATIONERROR_HPP_ */
