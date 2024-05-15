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
 *  Created on: Sep 8, 2013
 *      Author: Stefan Leutenegger (s.leutenegger@imperial.ac.uk)
 *********************************************************************************/

/**
 * @file Map.hpp
 * @brief Header file for the Map class. This essentially encapsulates the ceres::Problem.
 * @author Stefan Leutenegger
 */

#ifndef INCLUDE_BSPLINES_CERES_MAP_HPP_
#define INCLUDE_BSPLINES_CERES_MAP_HPP_

#include <memory>
#include <unordered_map>

#include <ceres/cost_function.h>
#include <ceres/evaluation_callback.h>
#include <ceres/loss_function.h>
#include <ceres/manifold.h>
#include <ceres/problem.h>
#include <ceres/solver.h>

#include <bsplines_okvis/MarginalizationError.hpp> // for ParameterBlockMeta only.

namespace bsplines {
/// \brief ceres Namespace for ceres-related functionality implemented in okvis.
namespace ceres {

/// @brief The Map class. This keeps track of how parameter blocks are connected to residual blocks.
///        In essence, it encapsulates the ceres::Problem. This way, we can easily manipulate the optimisation
///        problem. You could argue why not use cere's internal mechanisms to do that. We found that our
///        implementation was faster...
class Map {
 public:
  /// @brief Constructor.
  Map(::ceres::EvaluationCallback* evaluation_callback = nullptr);

  ~Map();

  // definitions
  /// @brief Struct to store some infos about a residual.
  struct ResidualBlockSpec {
    ResidualBlockSpec()
        : residualBlockId(0),
          lossFunctionPtr(0),
          errorInterfacePtr(std::shared_ptr<::ceres::CostFunction>()) {
    }

    /// @brief Constructor
    /// @param[in] residualBlockId ID of residual block.
    /// @param[in] lossFunctionPtr The m-estimator.
    /// @param[in] errorInterfacePtr The pointer to the error interface of the respective residual block.
    ResidualBlockSpec(::ceres::ResidualBlockId residualBlockId,
                      ::ceres::LossFunction* lossFunctionPtr,
                      std::shared_ptr<::ceres::CostFunction> errorInterfacePtr, 
                      const std::string &type_info)
        : residualBlockId(residualBlockId),
          lossFunctionPtr(lossFunctionPtr),
          errorInterfacePtr(errorInterfacePtr), typeInfo(type_info) {
    }

    ::ceres::ResidualBlockId residualBlockId;           ///< ID of residual block.
    ::ceres::LossFunction* lossFunctionPtr;             ///< The m-estimator.
    std::shared_ptr<::ceres::CostFunction> errorInterfacePtr;  ///< The pointer to the error interface of the respective residual block.
    std::string typeInfo;
  };

  struct ParameterBlockSpec {
    uint64_t id;
    double *data;
    bool managed;
    bool isLandmark;

    ParameterBlockSpec(uint64_t _id, double *_data, bool _managed, bool _isLandmark)
        : id(_id), data(_data), managed(_managed), isLandmark(_isLandmark) {}
  };

  typedef std::pair<uint64_t, double *> ParameterBlockData;

  typedef std::vector<ResidualBlockSpec> ResidualBlockCollection;
  typedef std::vector<ParameterBlockData> ParameterBlockCollection;

  /**
   * @brief Check whether a certain parameter block is part of the map.
   * @param parameterBlockId ID of parameter block to find.
   * @return True if parameter block is part of map.
   */
  bool parameterBlockExists(uint64_t parameterBlockId) const;

  /// @name Print info
  /// @{

  /// @brief Log information on a parameter block.
  void printParameterBlockInfo(uint64_t parameterBlockId) const;

  /// @brief Log information on a residual block.
  void printResidualBlockInfo(::ceres::ResidualBlockId residualBlockId) const;

  /// @}

  // for quality assessment
  /**
   * @brief Obtain the Hessian block for a specific parameter block.
   * @param[in] parameterBlockId Parameter block ID of interest.
   * @param[out] H the output Hessian block.
   */
  void getLhs(uint64_t parameterBlockId, Eigen::MatrixXd& H);

  /// @name add/remove
  /// @{

  /**
   * @brief Add a parameter block to the map.
   * @param parameterBlock    Parameter block to insert.
   * @param manifold
   * @param isLandmark  mark the marginalization group for landmarks
   * @return True if successful.
   */
  bool addParameterBlock(double *parameterBlock, int size,
      ::ceres::Manifold *manifold, uint64_t id, bool copy, bool addToCeresProblem, 
      bool isLandmark);

  bool isLandmark(uint64_t id) const {
    auto it = id2ParameterBlock_Map_.find(id);
    if (it == id2ParameterBlock_Map_.end()) {
      return false;
    }
    return it->second.isLandmark;
  }

  /**
   * @brief Remove a parameter block from the map.
   * @param parameterBlockId ID of block to remove.
   * @return True if successful.
   */
  bool removeParameterBlock(uint64_t parameterBlockId);

  bool removeParameterBlockNotInCeres(uint64_t parameterBlockId);

  /**
   * @brief Adds a residual block.
   * @param[in] cost_function The error term to be used.
   * @param[in] loss_function Use an m-estimator? NULL, if not needed.
   * @param[in] parameterBlockPtrs A vector that contains all the parameter blocks the error term relates to.
   * @return
   */
  ::ceres::ResidualBlockId addResidualBlock(
      std::shared_ptr< ::ceres::CostFunction> cost_function,
      ::ceres::LossFunction* loss_function,
      const std::vector<double *>& parameterBlockPtrs, const std::vector<uint64_t> &ids, 
      const std::string & type_info);

  ::ceres::ResidualBlockId addResidualBlock(
      std::shared_ptr< ::ceres::CostFunction> cost_function,
      ::ceres::LossFunction* loss_function,
      double *parameterBlockPtr, uint64_t id,
      const std::string & type_info);

  /**
   * @brief Replace the parameters connected to a residual block ID.
   * @param[in] residualBlockId The ID of the residual block the parameter blocks of which are to be to be replaced.
   * @param[in] parameterBlockPtrs A vector containing the parameter blocks to be replaced.
   */
  void resetResidualBlock(
      ::ceres::ResidualBlockId residualBlockId,
      const std::vector<double *>& parameterBlockPtrs,
      const std::vector<uint64_t> &ids);

  /**
   * @brief Remove a residual block.
   * @param[in] id The residual block ID of the residual block to be removed.
   * @return True on success.
   */
  bool removeResidualBlock(::ceres::ResidualBlockId id);

  size_t removeAllResidualBlocks();

  size_t numReprojectionErrors() const;

  /// @}

  /// @name Set constant/variable/local parameterization
  /// @{

  /**
   * @brief Do not optimise a certain parameter block.
   * @param[in] parameterBlockId The parameter block ID of the parameter block to set fixed.
   * @return True on success.
   */
  bool setParameterBlockConstant(uint64_t parameterBlockId);

  /**
   * @brief Optimise a certain parameter block (this is the default).
   * @param[in] parameterBlockId The parameter block ID of the parameter block to set fixed.
   * @return True on success.
   */
  bool setParameterBlockVariable(uint64_t parameterBlockId);

  /**
   * @brief Do not optimise a certain parameter block.
   * @param[in] parameterBlock Pointer to the parameter block that should be constant.
   * @return True on success.
   */
  bool setParameterBlockConstant(
      double *parameterBlock) {
    problem_->SetParameterBlockConstant(parameterBlock);
    return true;
  }

  /**
   * @brief Optimise a certain parameter block (this is the default).
   * @param[in] parameterBlock Pointer to the parameter block that should be optimised.
   * @return True on success.
   */
  bool setParameterBlockVariable(
      double *parameterBlock) {
    problem_->SetParameterBlockVariable(parameterBlock);
    return true;
  }

  /**
   * @brief Set the (local) parameterisation of a parameter block.
   * @param[in] parameterBlockId The ID of the parameter block in question.
   * @param[in] local_parameterization Give it an actual local parameterisation object.
   * @return True on success.
   */
  bool setParameterization(
      uint64_t parameterBlockId,
      ::ceres::Manifold* local_parameterization);

  /**
   * @brief Set the (local) parameterisation of a parameter block.
   * @param[in] parameterBlock The pointer to the parameter block in question.
   * @param[in] local_parameterization Give it an actual local parameterisation object.
   * @return True on success.
   */
  bool setParameterization(
      double *parameterBlock,
      ::ceres::Manifold* local_parameterization) {
    problem_->SetManifold(parameterBlock, local_parameterization);
    return true;
  }

  /// @}

  /// @name Getters
  /// @{

  /// @brief Get a shared pointer to a parameter block.
  double *parameterBlockPtr(
      uint64_t parameterBlockId);  // get a vertex

  /// @brief Get a shared pointer to a parameter block.
  const double *parameterBlockPtr(
      uint64_t parameterBlockId) const;  // get a vertex

  void getParameterBlockData(uint64_t parameterBlockId, double **parameterBlockPtr, int *size) const;

  bool isParameterBlockFixed(uint64_t parameterBlockId) const {
    return problem_->IsParameterBlockConstant(parameterBlockPtr(parameterBlockId));
  }

  /// @brief Get a shared pointer to an error term.
  std::shared_ptr<::ceres::CostFunction> errorInterfacePtr(
      ::ceres::ResidualBlockId residualBlockId);  // get a vertex

  /// @brief Get a shared pointer to an error term.
  std::shared_ptr<const ::ceres::CostFunction> errorInterfacePtr(
      ::ceres::ResidualBlockId residualBlockId) const;  // get a vertex

  /// @brief Get the residual blocks of a parameter block.
  /// @param[in] parameterBlockId The ID of the parameter block in question.
  /// @return Infos about all the residual blocks connected.
  ResidualBlockCollection residuals(uint64_t parameterBlockId) const;

  /// @brief Get the parameters of a residual block.
  /// @param[in] residualBlockId The ID of the residual block in question.
  /// @return Infos about all the parameter blocks connected.
  ParameterBlockCollection parameters(
      ::ceres::ResidualBlockId residualBlockId) const;  // get the parameter blocks connected

  void parameterBlockMetas(
      ::ceres::ResidualBlockId residualBlockId, 
      std::shared_ptr<::ceres::CostFunction> *costFunction,
      std::vector<ParameterBlockMeta> *blockmetas, 
      ::ceres::LossFunction **lossFunction) const;

  /// @}
  const ::ceres::Problem* problem() const {
    return problem_.get();
  }

  ::ceres::Problem* problemUnsafe() {
    return problem_.get();
  }

  /**
   * @brief printMapInfo print basic info of the problem's graph.
   */
  void printMapInfo() const;

  /**
   * @brief getParameterBlockMinimalCovariance
   * @param parameterBlockId
   * @param problem
   * @param param_covariance Row Major covariance block for the parameter block.
   * @param covAlgorithm SPARSE_QR or DENSE_SVD. DENSE_SVD handles rank
   * deficient hessians, and is about 50 times slower than SPARSE_QR.
   * @return true if covariance is computed successfully, false otherwise.
   */
  bool getParameterBlockMinimalCovariance(
      uint64_t parameterBlockId, ::ceres::Problem *problem,
      Eigen::Matrix<double, -1, -1, Eigen::RowMajor> *param_covariance,
      ::ceres::CovarianceAlgorithmType covAlgorithm =
          ::ceres::CovarianceAlgorithmType::SPARSE_QR) const;

  /**
   * @brief getParameterBlockMinimalCovariance by ceres functions
   * @param parameterBlockIds
   * @param problem
   * @param covList list of Row Major covariance blocks for parameter block index pairs,
   * (0, 0), (0, 1), ... (0, n-1), (1, 1), (1, 2), ....
   * @param covAlgorithm SPARSE_QR or DENSE_SVD. DENSE_SVD handles rank
   * deficient hessians, and is about 50 times slower than SPARSE_QR.
   * @return true if covariance is computed successfully, false otherwise.
   */
  bool getParameterBlockMinimalCovariance(
      const std::vector<uint64_t> &parameterBlockIds, ::ceres::Problem *problem,
      std::vector<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>,
                  Eigen::aligned_allocator<
                      Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>> *covList,
      ::ceres::CovarianceAlgorithmType covAlgorithm =
          ::ceres::CovarianceAlgorithmType::SPARSE_QR) const;

  /**
   * @brief computeNavStateCovariance compute covariance of the navigation state
   * by Schur complement technique.
   * This method handles rank deficiency, but is 50 times slower than SPARSE_QR for
   * VIO nav state covariance computation.
   * @return True if successful.
   */
  bool computeNavStateCovariance(uint64_t poseId, const std::vector<uint64_t> &speedAndBiasIdList,
                                 ::ceres::ResidualBlockId marginalResidualId,
                                 Eigen::MatrixXd* cov);

  // Jacobian checker
  /**
   * @brief Check a Jacobian with numeric differences.
   * @warning Checks the minimal version only.
   * @param[in] residualBlockId The ID of the residual block to be checked.
   * @param[in] relTol Relative numeric tolerance.
   * @return True if correct.
   */
  bool isJacobianCorrect(::ceres::ResidualBlockId residualBlockId,
                         double relTol = 1e-6) const;

  // access to the map as such
  /// \brief The actual map from Id to parameter block pointer.
  typedef std::unordered_map<uint64_t, ParameterBlockSpec> Id2ParameterBlock_Map;

  /// \brief The actual map from Id to residual block specs.
  typedef std::unordered_map< ::ceres::ResidualBlockId, ResidualBlockSpec> ResidualBlockId2ResidualBlockSpec_Map;

  /// @brief Get map connecting parameter block IDs to parameter blocks
  const Id2ParameterBlock_Map& id2parameterBlockMap() const {
    return id2ParameterBlock_Map_;
  }
  /// @brief Get the actual map from Id to residual block specs.
  const ResidualBlockId2ResidualBlockSpec_Map& residualBlockId2ResidualBlockSpecMap() const {
    return residualBlockId2ResidualBlockSpec_Map_;
  }

  // these are public for convenient manipulation
  /// \brief Ceres options
  ::ceres::Solver::Options options;

  /// \brief Ceres optimization summary
  ::ceres::Solver::Summary summary;

  /// @brief Solve the optimization problem.
  void solve() {
    Solve(options, problem_.get(), &summary);
  }

 protected:

  /// \brief count the inserted residual blocks.
  uint64_t residualCounter_;

  // member variables related to optimization
  /// \brief The ceres problem
  std::shared_ptr< ::ceres::Problem> problem_;

  // the actual maps
  /// \brief Go from Id to residual block pointer.
  typedef std::unordered_multimap<uint64_t, ResidualBlockSpec> Id2ResidualBlock_Multimap;

  /// \brief Go from residual block id to its parameter blocks.
  typedef std::unordered_map< ::ceres::ResidualBlockId,
      ParameterBlockCollection> ResidualBlockId2ParameterBlockCollection_Map;

  /// \brief The map connecting parameter block ID's and parameter blocks
  Id2ParameterBlock_Map id2ParameterBlock_Map_;

  /// \brief Go from residual ID to specs.
  ResidualBlockId2ResidualBlockSpec_Map residualBlockId2ResidualBlockSpec_Map_;

  /// \brief Go from Id to residual block pointer.
  Id2ResidualBlock_Multimap id2ResidualBlock_Multimap_;

  /// \brief Go from residual block id to its parameter blocks.
  ResidualBlockId2ParameterBlockCollection_Map residualBlockId2ParameterBlockCollection_Map_;
};

}  //namespace ceres
}  //namespace bsplines

#endif /* INCLUDE_BSPLINES_CERES_MAP_HPP_ */
