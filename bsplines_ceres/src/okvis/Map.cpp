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
 *    Modified: Andreas Forster (an.forster@gmail.com)
 *********************************************************************************/

/**
 * @file Map.cpp
 * @brief Source file for the Map class.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#include <bsplines_okvis/Map.hpp>
// #include <ceres/ordered_groups.h>
#include <bsplines_okvis/MarginalizationError.hpp>
#include <bsplines_okvis/MatrixPseudoInverse.hpp>

#include <ceres/covariance.h>

/// \brief okvis Main namespace of this package.
namespace bsplines {
/// \brief ceres Namespace for ceres-related functionality implemented in okvis.
namespace ceres {

// Constructor.
Map::Map(::ceres::EvaluationCallback* evaluation_callback)
    : residualCounter_(0) {
  ::ceres::Problem::Options problemOptions;
  problemOptions.evaluation_callback = evaluation_callback;
  problemOptions.manifold_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.cost_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  //problemOptions.enable_fast_parameter_block_removal = true;
  problem_.reset(new ::ceres::Problem(problemOptions));
  //options.linear_solver_ordering = new ::ceres::ParameterBlockOrdering;
}

Map::~Map() {
  // delete all parameter blocks
  for (auto iter = id2ParameterBlock_Map_.begin();
       iter != id2ParameterBlock_Map_.end(); ++iter) {
    if (iter->second.managed) {
      delete[] iter->second.data;
    }
  }
}

// Check whether a certain parameter block is part of the map.
bool Map::parameterBlockExists(uint64_t parameterBlockId) const {
  if (id2ParameterBlock_Map_.find(parameterBlockId)
      == id2ParameterBlock_Map_.end())
    return false;
  return true;
}

// Log information on a parameter block.
void Map::printParameterBlockInfo(uint64_t parameterBlockId) const {
  ResidualBlockCollection residualCollection = residuals(parameterBlockId);
  LOG(INFO) << "parameter info" << std::endl << "----------------------------"
            << std::endl << " - block Id: " << parameterBlockId
            << "\n - dim: " << problem_->ParameterBlockSize(parameterBlockPtr(parameterBlockId))
            << std::endl << " - #residuals (" << residualCollection.size()
            << "):";
  for (size_t i = 0; i < residualCollection.size(); ++i) {
    auto residualBlockId = residualCollection.at(i).residualBlockId;
    ResidualBlockId2ResidualBlockSpec_Map::const_iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(residualBlockId);
    auto errorPtr = it->second.errorInterfacePtr;
    auto type_info = it->second.typeInfo;
    LOG(INFO) << "   - id: " << residualCollection.at(i).residualBlockId
              << "\n   - type: " << type_info
              << "   - dim: " << errorPtr->num_residuals();
  }
  LOG(INFO) << "============================";
}

// Log information on a residual block.
void Map::printResidualBlockInfo(
    ::ceres::ResidualBlockId residualBlockId) const {
  LOG(INFO) << "   - id: " << residualBlockId << std::endl << "   - num residuals: "
            << errorInterfacePtr(residualBlockId)->num_residuals();
}

// Obtain the Hessian block for a specific parameter block.
void Map::getLhs(uint64_t parameterBlockId, Eigen::MatrixXd& H) {
  ResidualBlockCollection res = residuals(parameterBlockId);
  H.setZero();
  for (size_t i = 0; i < res.size(); ++i) {

    // parameters:
    ParameterBlockCollection pars = parameters(res[i].residualBlockId);

    double** parametersRaw = new double*[pars.size()];
    Eigen::VectorXd residualsEigen(res[i].errorInterfacePtr->num_residuals());
    double* residualsRaw = residualsEigen.data();

    double** jacobiansRaw = new double*[pars.size()];
    std::vector<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
        Eigen::aligned_allocator<
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                Eigen::RowMajor> > > jacobiansEigen(pars.size());

    double** jacobiansMinimalRaw = new double*[pars.size()];
    std::vector<
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
        Eigen::aligned_allocator<
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                Eigen::RowMajor> > > jacobiansMinimalEigen(pars.size());

    int J = -1;
    std::vector<const ::ceres::Manifold *> manifolds;
    manifolds.reserve(pars.size());
    std::vector<int> dims;
    dims.reserve(pars.size());
    std::vector<int> minDims;
    minDims.reserve(pars.size());
    for (size_t j = 0; j < pars.size(); ++j) {
      // determine which is the relevant block
      if (pars[j].first == parameterBlockId)
        J = j;
      parametersRaw[j] = pars[j].second;
      const ::ceres::Manifold *manifold = problem_->GetManifold(pars[j].second);
      int dim = problem_->ParameterBlockSize(pars[j].second);
      int minimalDim = problem_->ParameterBlockTangentSize(pars[j].second);
      manifolds.push_back(manifold);
      dims.push_back(dim);
      minDims.push_back(minimalDim);
      jacobiansEigen[j].resize(res[i].errorInterfacePtr->num_residuals(),
                               dim);
      jacobiansRaw[j] = jacobiansEigen[j].data();
      jacobiansMinimalEigen[j].resize(res[i].errorInterfacePtr->num_residuals(),
                                      minimalDim);
      jacobiansMinimalRaw[j] = jacobiansMinimalEigen[j].data();
    }

    // evaluate residual block
    res[i].errorInterfacePtr->Evaluate(parametersRaw, residualsRaw, jacobiansRaw);
    for (size_t j = 0; j < pars.size(); ++j) {
      if (manifolds[j]) {
        Eigen::Matrix<double, -1, -1, Eigen::RowMajor> Jplus(
            dims[j], minDims[j]);
        manifolds[j]->PlusJacobian(parametersRaw[j], Jplus.data());
        jacobiansMinimalEigen[j] = jacobiansEigen[j] * Jplus;
      } else {
        jacobiansMinimalEigen[j] = jacobiansEigen[j];
      }
    }

    // get block
    H += jacobiansMinimalEigen[J].transpose() * jacobiansMinimalEigen[J];

    // cleanup
    delete[] parametersRaw;
    delete[] jacobiansRaw;
    delete[] jacobiansMinimalRaw;
  }
}

// Check a Jacobian with numeric differences.
bool Map::isJacobianCorrect(::ceres::ResidualBlockId residualBlockId,
                            double relTol) const {
  ResidualBlockId2ResidualBlockSpec_Map::const_iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(residualBlockId);
  std::string type_info = it->second.typeInfo;
  std::shared_ptr<const ::ceres::CostFunction> errorInterface_ptr = it->second.errorInterfacePtr;
  ParameterBlockCollection parametersBlocks = parameters(residualBlockId);

  // set up data structures for storage
  std::vector<
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
      Eigen::aligned_allocator<
          Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > > J(
      parametersBlocks.size());
  std::vector<
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
      Eigen::aligned_allocator<
          Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > > J_min(
      parametersBlocks.size());
  std::vector<
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
      Eigen::aligned_allocator<
          Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > > J_numDiff(
      parametersBlocks.size());
  std::vector<
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>,
      Eigen::aligned_allocator<
          Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> > > J_min_numDiff(
      parametersBlocks.size());
  double **parameters, **jacobians, **jacobiansMinimal;
  parameters = new double*[parametersBlocks.size()];
  jacobians = new double*[parametersBlocks.size()];
  jacobiansMinimal = new double*[parametersBlocks.size()];
  for (size_t i = 0; i < parametersBlocks.size(); ++i) {
    int dim = problem_->ParameterBlockSize(parametersBlocks[i].second);
    int minimalDim = problem_->ParameterBlockTangentSize(parametersBlocks[i].second);
    // set up the analytic Jacobians
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Ji(
        errorInterface_ptr->num_residuals(),
        dim);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Ji_min(
        errorInterface_ptr->num_residuals(),
        minimalDim);

    // set up the numeric ones
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Ji_numDiff(
        errorInterface_ptr->num_residuals(),
        dim);
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> Ji_min_numDiff(
        errorInterface_ptr->num_residuals(),
        minimalDim);

    // fill in
    J[i].resize(errorInterface_ptr->num_residuals(),
                dim);
    J_min[i].resize(errorInterface_ptr->num_residuals(),
                    minimalDim);
    J_numDiff[i].resize(errorInterface_ptr->num_residuals(),
                        dim);
    J_min_numDiff[i].resize(errorInterface_ptr->num_residuals(),
                            minimalDim);
    parameters[i] = parametersBlocks[i].second;
    jacobians[i] = J[i].data();
    jacobiansMinimal[i] = J_min[i].data();
  }

  // calculate num diff Jacobians
  const double delta = 1e-8;
  std::vector<const ::ceres::Manifold *> manifolds;
  manifolds.reserve(parametersBlocks.size());
  std::vector<int> dims;
  dims.reserve(parametersBlocks.size());
  std::vector<int> minDims;
  minDims.reserve(parametersBlocks.size());
  for (size_t i = 0; i < parametersBlocks.size(); ++i) {
    int dim = problem_->ParameterBlockSize(parameters[i]);
    int minimalDim = problem_->ParameterBlockTangentSize(parameters[i]);
    const ::ceres::Manifold *manifold = problem_->GetManifold(parameters[i]);
    manifolds.push_back(manifold);
    std::shared_ptr<::ceres::Manifold> euclideanManifold;
    if (!manifold) {
      euclideanManifold.reset(new ::ceres::EuclideanManifold<::ceres::DYNAMIC>(dim));
      manifold = euclideanManifold.get();
    }
    dims.push_back(dim);
    minDims.push_back(minimalDim);
    for (int j = 0; j < minimalDim; ++j) {
      Eigen::VectorXd residuals_p(errorInterface_ptr->num_residuals());
      Eigen::VectorXd residuals_m(errorInterface_ptr->num_residuals());

      // apply positive delta
      Eigen::VectorXd parameters_p(dim);
      Eigen::VectorXd parameters_m(dim);
      Eigen::VectorXd plus(minimalDim);
      plus.setZero();
      plus[j] = delta;
      manifold->Plus(parameters[i], plus.data(), parameters_p.data());
      parameters[i] = parameters_p.data();
      errorInterface_ptr->Evaluate(parameters, residuals_p.data(), NULL);
      parameters[i] = parametersBlocks[i].second;  // reset
      // apply negative delta
      plus.setZero();
      plus[j] = -delta;
      manifold->Plus(parameters[i], plus.data(), parameters_m.data());
      parameters[i] = parameters_m.data();
      errorInterface_ptr->Evaluate(parameters, residuals_m.data(), NULL);
      parameters[i] = parametersBlocks[i].second;  // reset
      // calculate numeric difference
      J_min_numDiff[i].col(j) = (residuals_p - residuals_m) * 1.0
          / (2.0 * delta);
    }
  }

  // calculate analytic Jacobians and compare
  bool isCorrect = true;
  Eigen::VectorXd residuals(errorInterface_ptr->num_residuals());
  for (size_t i = 0; i < parametersBlocks.size(); ++i) {
    errorInterface_ptr->Evaluate(parameters, residuals.data(), jacobians);
    for (size_t j = 0; j < parametersBlocks.size(); ++j) {
      if (manifolds[j]) {
        Eigen::Matrix<double, -1, -1, Eigen::RowMajor> Jplus(dims[j], minDims[j]);
        manifolds[j]->PlusJacobian(parameters[j], Jplus.data());
        J_min[j] = J[j] * Jplus;
      } else {
        J_min[j] = J[j];
      }
    }

    // check
    double norm = J_min_numDiff[i].norm();
    Eigen::MatrixXd J_diff = J_min_numDiff[i] - J_min[i];
    double maxDiff = std::max(-J_diff.minCoeff(), J_diff.maxCoeff());
    if (maxDiff / norm > relTol) {
      LOG(INFO) << "Jacobian inconsistent: " << type_info;
      LOG(INFO) << "num diff Jacobian[" << i << "]:";
      LOG(INFO) << J_min_numDiff[i];
      LOG(INFO) << "provided Jacobian[" << i << "]:";
      LOG(INFO) << J_min[i];
      LOG(INFO) << "relative error: " << maxDiff / norm
                << ", relative tolerance: " << relTol;
      isCorrect = false;
    }

  }

  delete[] parameters;
  delete[] jacobians;
  delete[] jacobiansMinimal;

  return isCorrect;
}

// Add a parameter block to the map
bool Map::addParameterBlock(double *parameterBlock, int size, ::ceres::Manifold *manifold,
      uint64_t id, bool copy, bool addToCeresProblem, bool isLandmark) {
  if (parameterBlockExists(id)) {
    return false;
  }
  double *data = parameterBlock;
  if (copy) {
      data = new double[size];
      memcpy(data, parameterBlock, size * sizeof(double));
  }

  id2ParameterBlock_Map_.emplace(id, ParameterBlockSpec(id, data, copy, isLandmark));
  if (addToCeresProblem)
    problem_->AddParameterBlock(data, size, manifold);
  return true;
}

// Remove a parameter block from the map.
bool Map::removeParameterBlock(uint64_t parameterBlockId) {
  if (!parameterBlockExists(parameterBlockId))
    return false;

  // remove all connected residuals
  const ResidualBlockCollection res = residuals(parameterBlockId);
  for (size_t i = 0; i < res.size(); ++i) {
    removeResidualBlock(res[i].residualBlockId);  // remove in ceres and book-keeping
  }
  problem_->RemoveParameterBlock(
      parameterBlockPtr(parameterBlockId));  // remove parameter block
  id2ParameterBlock_Map_.erase(parameterBlockId);  // remove book-keeping
  return true;
}

bool Map::removeParameterBlockNotInCeres(uint64_t parameterBlockId) {
  if (!parameterBlockExists(parameterBlockId))
    return false;
  id2ParameterBlock_Map_.erase(parameterBlockId);  // remove book-keeping
  return true;
}

// Adds a residual block.
::ceres::ResidualBlockId Map::addResidualBlock(
    std::shared_ptr< ::ceres::CostFunction> cost_function,
    ::ceres::LossFunction* loss_function,
    const std::vector<double *>& parameterBlockPtrs,
    const std::vector<uint64_t> &ids,
    const std::string &type_info) {

  ::ceres::ResidualBlockId return_id;
  std::vector<double*> parameter_blocks;
  ParameterBlockCollection parameterBlockCollection;
  for (size_t i = 0; i < parameterBlockPtrs.size(); ++i) {
    parameter_blocks.push_back(parameterBlockPtrs.at(i));
    parameterBlockCollection.push_back(
        ParameterBlockData(ids.at(i), parameterBlockPtrs.at(i)));
  }

  // add in ceres
  return_id = problem_->AddResidualBlock(cost_function.get(), loss_function,
                                         parameter_blocks);

  // add in book-keeping
  std::shared_ptr<::ceres::CostFunction> errorInterfacePtr = cost_function;
  residualBlockId2ResidualBlockSpec_Map_.insert(
      std::pair< ::ceres::ResidualBlockId, ResidualBlockSpec>(
          return_id,
          ResidualBlockSpec(return_id, loss_function, errorInterfacePtr, type_info)));

  // update book-keeping
  std::pair<ResidualBlockId2ParameterBlockCollection_Map::iterator, bool> insertion =
      residualBlockId2ParameterBlockCollection_Map_.insert(
          std::pair< ::ceres::ResidualBlockId, ParameterBlockCollection>(
              return_id, parameterBlockCollection));
  if (insertion.second == false)
    return ::ceres::ResidualBlockId(0);

  // update ResidualBlock pointers on involved ParameterBlocks
  for (uint64_t parameter_id = 0;
      parameter_id < parameterBlockCollection.size(); ++parameter_id) {
    id2ResidualBlock_Multimap_.insert(
        std::pair<uint64_t, ResidualBlockSpec>(
            parameterBlockCollection[parameter_id].first,
            ResidualBlockSpec(return_id, loss_function, errorInterfacePtr, type_info)));
  }

  return return_id;
}

::ceres::ResidualBlockId Map::addResidualBlock(
    std::shared_ptr< ::ceres::CostFunction> cost_function,
    ::ceres::LossFunction* loss_function,
    double * parameterBlockPtr, uint64_t id,
    const std::string &type_info) {
  return addResidualBlock(cost_function, loss_function, 
      std::vector<double*>(1, parameterBlockPtr), std::vector<uint64_t>(1, id), type_info);
}

// Replace the parameters connected to a residual block ID.
void Map::resetResidualBlock(
    ::ceres::ResidualBlockId residualBlockId,
    const std::vector<double *>& parameterBlockPtrs,
    const std::vector<uint64_t> &ids) {

  // remember the residual block spec:
  ResidualBlockSpec spec =
      residualBlockId2ResidualBlockSpec_Map_[residualBlockId];
  // remove residual from old parameter set
  ResidualBlockId2ParameterBlockCollection_Map::iterator it =
      residualBlockId2ParameterBlockCollection_Map_.find(residualBlockId);
  for (ParameterBlockCollection::iterator parameter_it = it->second.begin();
      parameter_it != it->second.end(); ++parameter_it) {
    uint64_t parameterId = parameter_it->first;
    std::pair<Id2ResidualBlock_Multimap::iterator,
        Id2ResidualBlock_Multimap::iterator> range = id2ResidualBlock_Multimap_
        .equal_range(parameterId);
    for (Id2ResidualBlock_Multimap::iterator it2 = range.first;
        it2 != range.second;) {
      if (residualBlockId == it2->second.residualBlockId) {
        it2 = id2ResidualBlock_Multimap_.erase(it2);  // remove book-keeping
      } else {
        it2++;
      }
    }
  }

  ParameterBlockCollection parameterBlockCollection;
  for (size_t i = 0; i < parameterBlockPtrs.size(); ++i) {
    parameterBlockCollection.push_back(
        ParameterBlockData(ids.at(i),
                           parameterBlockPtrs.at(i)));
  }

  // update book-keeping
  it->second = parameterBlockCollection;

  // update ResidualBlock pointers on involved ParameterBlocks
  for (uint64_t parameter_id = 0;
      parameter_id < parameterBlockCollection.size(); ++parameter_id) {
    id2ResidualBlock_Multimap_.insert(
        std::pair<uint64_t, ResidualBlockSpec>(
            parameterBlockCollection[parameter_id].first, spec));
  }
}

// Remove a residual block.
bool Map::removeResidualBlock(::ceres::ResidualBlockId residualBlockId) {
  problem_->RemoveResidualBlock(residualBlockId);  // remove in ceres

  ResidualBlockId2ParameterBlockCollection_Map::iterator it =
      residualBlockId2ParameterBlockCollection_Map_.find(residualBlockId);
  if (it == residualBlockId2ParameterBlockCollection_Map_.end())
    return false;

  for (ParameterBlockCollection::iterator parameter_it = it->second.begin();
      parameter_it != it->second.end(); ++parameter_it) {
    uint64_t parameterId = parameter_it->first;
    std::pair<Id2ResidualBlock_Multimap::iterator,
        Id2ResidualBlock_Multimap::iterator> range = id2ResidualBlock_Multimap_
        .equal_range(parameterId);

    for (Id2ResidualBlock_Multimap::iterator it2 = range.first;
        it2 != range.second;) {
      if (residualBlockId == it2->second.residualBlockId) {
        it2 = id2ResidualBlock_Multimap_.erase(it2);  // remove book-keeping
      } else {
        it2++;
      }
    }
  }
  residualBlockId2ParameterBlockCollection_Map_.erase(it);  // remove book-keeping
  residualBlockId2ResidualBlockSpec_Map_.erase(residualBlockId);  // remove book-keeping
  return true;
}

size_t Map::removeAllResidualBlocks() {
  size_t numResiduals = 0u;
  while (1) {
    const ceres::Map::ResidualBlockId2ResidualBlockSpec_Map
        &residualMap = residualBlockId2ResidualBlockSpecMap();
    if (residualMap.size()) {
      auto iter = residualMap.begin();
      removeResidualBlock(iter->first);
    } else {
      break;
    }
  }
  return numResiduals;
}

size_t Map::numReprojectionErrors() const {
  size_t numErrors = 0u;
  for (const auto &residual : residualBlockId2ResidualBlockSpecMap()) {
    if (residual.second.typeInfo == "ReprojectionError") {
      ++numErrors;
    }
  }
  return numErrors;
}

// Do not optimise a certain parameter block.
bool Map::setParameterBlockConstant(uint64_t parameterBlockId) {
  if (!parameterBlockExists(parameterBlockId))
    return false;
  double *parameterBlock = id2ParameterBlock_Map_.find(
      parameterBlockId)->second.data;
  problem_->SetParameterBlockConstant(parameterBlock);
  return true;
}

// Optimise a certain parameter block (this is the default).
bool Map::setParameterBlockVariable(uint64_t parameterBlockId) {
  if (!parameterBlockExists(parameterBlockId))
    return false;
  double *parameterBlock = id2ParameterBlock_Map_.find(
      parameterBlockId)->second.data;
  problem_->SetParameterBlockVariable(parameterBlock);
  return true;
}

// Set the (local) parameterisation of a parameter block.
bool Map::setParameterization(
    uint64_t parameterBlockId,
    ::ceres::Manifold* local_parameterization) {
  if (!parameterBlockExists(parameterBlockId))
    return false;
  problem_->SetManifold(
      id2ParameterBlock_Map_.find(parameterBlockId)->second.data,
      local_parameterization);
  return true;
}

// getters
// Get a shared pointer to a parameter block.
double *Map::parameterBlockPtr(
    uint64_t parameterBlockId) {
  // get a parameterBlock
  if (parameterBlockExists(parameterBlockId)) {
    return id2ParameterBlock_Map_.find(parameterBlockId)->second.data;
  }
  return nullptr;
}

// Get a shared pointer to a parameter block.
const double *Map::parameterBlockPtr(
    uint64_t parameterBlockId) const {
  // get a parameterBlock
  if (parameterBlockExists(parameterBlockId)) {
    return id2ParameterBlock_Map_.find(parameterBlockId)->second.data;
  }
  return nullptr;
}

void Map::getParameterBlockData(uint64_t parameterBlockId, double** parameterBlockPtr,
                                int* size) const {
  auto it = id2ParameterBlock_Map_.find(parameterBlockId);
  if (it != id2ParameterBlock_Map_.end()) {  
    *parameterBlockPtr = it->second.data;
    *size = problem_->ParameterBlockSize(it->second.data);
  } else {
    *parameterBlockPtr = nullptr;
    *size = 0;
  }
}

// Get the residual blocks of a parameter block.
Map::ResidualBlockCollection Map::residuals(uint64_t parameterBlockId) const {
  // get the residual blocks of a parameter block
  Id2ResidualBlock_Multimap::const_iterator it1 = id2ResidualBlock_Multimap_
      .find(parameterBlockId);
  if (it1 == id2ResidualBlock_Multimap_.end())
    return Map::ResidualBlockCollection();  // empty
  ResidualBlockCollection returnResiduals;
  std::pair<Id2ResidualBlock_Multimap::const_iterator,
      Id2ResidualBlock_Multimap::const_iterator> range =
      id2ResidualBlock_Multimap_.equal_range(parameterBlockId);
  for (Id2ResidualBlock_Multimap::const_iterator it = range.first;
      it != range.second; ++it) {
    returnResiduals.push_back(it->second);
  }
  return returnResiduals;
}

// Get a shared pointer to an error term.
std::shared_ptr<::ceres::CostFunction> Map::errorInterfacePtr(
    ::ceres::ResidualBlockId residualBlockId) {  // get a vertex
  ResidualBlockId2ResidualBlockSpec_Map::iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(residualBlockId);
  if (it == residualBlockId2ResidualBlockSpec_Map_.end()) {
    return std::shared_ptr<::ceres::CostFunction>();  // NULL
  }
  return it->second.errorInterfacePtr;
}

// Get a shared pointer to an error term.
std::shared_ptr<const ::ceres::CostFunction> Map::errorInterfacePtr(
    ::ceres::ResidualBlockId residualBlockId) const {  // get a vertex
  ResidualBlockId2ResidualBlockSpec_Map::const_iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(residualBlockId);
  if (it == residualBlockId2ResidualBlockSpec_Map_.end()) {
    return std::shared_ptr<::ceres::CostFunction>();  // NULL
  }
  return it->second.errorInterfacePtr;
}

// Get the parameters of a residual block.
Map::ParameterBlockCollection Map::parameters(
    ::ceres::ResidualBlockId residualBlockId) const {  // get the parameter blocks connected
  ResidualBlockId2ParameterBlockCollection_Map::const_iterator it =
      residualBlockId2ParameterBlockCollection_Map_.find(residualBlockId);
  if (it == residualBlockId2ParameterBlockCollection_Map_.end()) {
    ParameterBlockCollection empty;
    return empty;  // empty vector
  }
  return it->second;
}

void Map::parameterBlockMetas(::ceres::ResidualBlockId residualBlockId, 
    std::shared_ptr<::ceres::CostFunction> *costFunction,
    std::vector<ParameterBlockMeta> *metas, 
    ::ceres::LossFunction **lossFunction) const {
  ResidualBlockId2ParameterBlockCollection_Map::const_iterator it =
      residualBlockId2ParameterBlockCollection_Map_.find(residualBlockId);
  ParameterBlockCollection blocks;
  if (it != residualBlockId2ParameterBlockCollection_Map_.end()) {
    blocks = it->second;
  }
  metas->clear();
  metas->reserve(blocks.size());
  for (const auto & parameter : blocks) {
    metas->emplace_back(parameter.second, parameter.first, 
                       problem_->GetManifold(parameter.second),
                       problem_->IsParameterBlockConstant(parameter.second),
                       problem_->ParameterBlockSize(parameter.second),
                       problem_->ParameterBlockTangentSize(parameter.second),
                       this->isLandmark(parameter.first));
  }

  ResidualBlockId2ResidualBlockSpec_Map::const_iterator itr =
      residualBlockId2ResidualBlockSpec_Map_.find(residualBlockId);
  if (itr != residualBlockId2ResidualBlockSpec_Map_.end()) {
      *costFunction = itr->second.errorInterfacePtr;
      *lossFunction = itr->second.lossFunctionPtr;
  }
}

void Map::printMapInfo() const {
  std::stringstream ss;
  ss << "Overall parameter global dim " << problem_->NumParameters()
     << ", overall residual dim " << problem_->NumResiduals();

  std::vector<size_t> numberVariables(10, 0u);
  std::vector<size_t> numberConstants(10, 0u);
  for (auto iter = id2ParameterBlock_Map_.begin(); iter != id2ParameterBlock_Map_.end(); ++iter) {
    size_t minDim = problem_->ParameterBlockTangentSize(iter->second.data);
    bool fixed = problem_->IsParameterBlockConstant(iter->second.data);
    if (fixed) {
      numberConstants[minDim - 1]++;
    } else {
      numberVariables[minDim - 1]++;
    }
  }

  std::vector<size_t> numberResiduals(20, 0u);
  for (auto iter = residualBlockId2ResidualBlockSpec_Map_.begin();
       iter != residualBlockId2ResidualBlockSpec_Map_.end(); ++iter) {
    size_t resDim = iter->second.errorInterfacePtr->num_residuals();
    resDim = resDim + 1 > numberResiduals.size() ? numberResiduals.size() - 1
                                                 : resDim;
    numberResiduals[resDim - 1]++;
  }
  ss << "\n#Constant parameter at each minimal dimension:";
  int index = 1;
  for (auto val : numberConstants) {
    if (val) ss << " (" << index << ":" << val << ")";
    ++index;
  }

  ss << "\n#Variable parameter at each minimal dimension:";
  index = 1;
  for (auto val : numberVariables) {
    if (val) ss << " (" << index << ":" << val << ")";
    ++index;
  }

  ss << "\n#Residual at each residual dimension:";
  index = 1;
  for (auto val : numberResiduals) {
    if (val) ss << " (" << index << ":" << val << ")";
    ++index;
  }
  LOG(INFO) << ss.str();
}

bool Map::getParameterBlockMinimalCovariance(
    uint64_t parameterBlockId, ::ceres::Problem* problem,
    Eigen::Matrix<double, -1, -1, Eigen::RowMajor>* param_covariance,
    ::ceres::CovarianceAlgorithmType covAlgorithm) const {
  if (!parameterBlockExists(parameterBlockId)) return false;
  double *parameterBlock =
      id2ParameterBlock_Map_.find(parameterBlockId)->second.data;
  ::ceres::Covariance::Options covariance_options;
  //  covariance_options.sparse_linear_algebra_library_type = ::ceres::EIGEN_SPARSE;
  covariance_options.algorithm_type = covAlgorithm;
  covariance_options.num_threads = 1;  // common::getNumHardwareThreads();
  covariance_options.min_reciprocal_condition_number = 1e-32;
  covariance_options.apply_loss_function = true;
  ::ceres::Covariance covariance(covariance_options);
  std::vector<std::pair<const double*, const double*> > covariance_blocks;
  covariance_blocks.push_back(std::make_pair(parameterBlock,
                                             parameterBlock));
  if (!covariance.Compute(covariance_blocks, problem)) {
      return false;
  }

  size_t rows = problem_->ParameterBlockTangentSize(parameterBlock);
  param_covariance->resize(rows, rows);
  covariance.GetCovarianceBlockInTangentSpace(parameterBlock,
                                parameterBlock,
                                param_covariance->data());
  return true;
}

bool Map::getParameterBlockMinimalCovariance(
    const std::vector<uint64_t>& parameterBlockIdList,
    ::ceres::Problem* problem,
    std::vector<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>>*
        covarianceBlockList,
    ::ceres::CovarianceAlgorithmType covAlgorithm) const {
  for (uint64_t blockId : parameterBlockIdList) {
    if (!parameterBlockExists(blockId)) {
      return false;
    }
  }

  ::ceres::Covariance::Options covariance_options;
  covariance_options.algorithm_type = covAlgorithm;
  covariance_options.null_space_rank = -1;
  covariance_options.num_threads = 1;
  covariance_options.min_reciprocal_condition_number = 1e-32;
  covariance_options.apply_loss_function = true;
  ::ceres::Covariance covariance(covariance_options);
  std::vector<std::pair<const double*, const double*>> covariance_blocks;

  for (std::vector<uint64_t>::const_iterator cit = parameterBlockIdList.begin();
       cit != parameterBlockIdList.end(); ++cit) {
    double *blocki =
        id2ParameterBlock_Map_.find(*cit)->second.data;
    for (std::vector<uint64_t>::const_iterator icit = cit;
         icit != parameterBlockIdList.end(); ++icit) {
      double *blockj =
          id2ParameterBlock_Map_.find(*icit)->second.data;
      covariance_blocks.push_back(
          std::make_pair(blocki, blockj));
    }
  }
  if (!covariance.Compute(covariance_blocks, problem)) {
    printMapInfo();
    return false;
  }
  covarianceBlockList->resize(parameterBlockIdList.size() *
                              (parameterBlockIdList.size() + 1) / 2);
  size_t covBlockIndex = 0u;
  for (std::vector<uint64_t>::const_iterator cit = parameterBlockIdList.begin();
       cit != parameterBlockIdList.end(); ++cit) {
    double *blocki =
        id2ParameterBlock_Map_.find(*cit)->second.data;
    size_t rows = problem_->ParameterBlockTangentSize(blocki);
    for (std::vector<uint64_t>::const_iterator icit = cit;
         icit != parameterBlockIdList.end(); ++icit, ++covBlockIndex) {
      double *blockj =
          id2ParameterBlock_Map_.find(*icit)->second.data;
      size_t cols = problem_->ParameterBlockTangentSize(blockj);
      Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
          param_covariance(rows, cols);
      covariance.GetCovarianceBlockInTangentSpace(
          blocki, blockj, param_covariance.data());
      covarianceBlockList->at(covBlockIndex) = param_covariance;
    }
  }
  return true;
}

bool Map::computeNavStateCovariance(uint64_t poseId, const std::vector<uint64_t> &speedAndBiasIdList,
                                    ::ceres::ResidualBlockId marginalResidualId,
                                    Eigen::MatrixXd* cov) {
  ceres::MarginalizationInfo marginalizer;
  if (marginalResidualId) {
    // Add the marginalization residual first so that variables have proper first estimates.
    ResidualBlockId2ResidualBlockSpec_Map::iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(marginalResidualId);
    std::shared_ptr<::ceres::CostFunction> errorInterfacePtr = it->second.errorInterfacePtr;
    Map::ParameterBlockCollection rawparams = parameters(marginalResidualId);
    std::vector<ParameterBlockMeta> margparameters;
    margparameters.reserve(rawparams.size());
    for (const auto & param : rawparams) {
      margparameters.push_back(ParameterBlockMeta(param.second, param.first, problem_->GetManifold(param.second),
                                                  problem_->IsParameterBlockConstant(param.second),
                                                  problem_->ParameterBlockSize(param.second),
                                                  problem_->ParameterBlockTangentSize(param.second),
                                                  isLandmark(param.first)));
    }
    ::ceres::LossFunction* lossFunction = it->second.lossFunctionPtr;

    marginalizer.addResidualBlock(errorInterfacePtr, margparameters, lossFunction);
  }
  Map::ResidualBlockCollection poseResiduals = residuals(poseId);
  // Add a residual for the pose first to ensure that the pose precedes
  // speed and biases in the covariance matrix.
  // No, The block ordering in covariance is still not fixed to [pose, velocity, bias].
  // TODO(jhuai): make the order of marginal covariance blocks deterministic.
  const ::ceres::ResidualBlockId& priorityResidualId = poseResiduals.begin()->residualBlockId;
  {
    ResidualBlockId2ResidualBlockSpec_Map::iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(priorityResidualId);
    std::shared_ptr<::ceres::CostFunction> errorInterfacePtr = it->second.errorInterfacePtr;
    Map::ParameterBlockCollection rawparams = parameters(priorityResidualId);
    std::vector<ParameterBlockMeta> margparameters;
    margparameters.reserve(rawparams.size());
    for (const auto & param : rawparams) {
      margparameters.push_back(ParameterBlockMeta(param.second, param.first, problem_->GetManifold(param.second),
                                                  problem_->IsParameterBlockConstant(param.second),
                                                  problem_->ParameterBlockSize(param.second),
                                                  problem_->ParameterBlockTangentSize(param.second),
                                                  isLandmark(param.first)));
    }
    ::ceres::LossFunction* lossFunction = it->second.lossFunctionPtr;
    marginalizer.addResidualBlock(errorInterfacePtr, margparameters, lossFunction);
  }
  for (auto residualIdToSpec : residualBlockId2ResidualBlockSpec_Map_) {
    const ::ceres::ResidualBlockId& residualId = residualIdToSpec.first;
    if (residualId == priorityResidualId || residualId == marginalResidualId) {
      continue;
    }

    ResidualBlockId2ResidualBlockSpec_Map::iterator it =
      residualBlockId2ResidualBlockSpec_Map_.find(residualId);
    std::shared_ptr<::ceres::CostFunction> errorInterfacePtr = it->second.errorInterfacePtr;
    Map::ParameterBlockCollection rawparams = parameters(residualId);
    std::vector<ParameterBlockMeta> margparameters;
    margparameters.reserve(rawparams.size());
    for (const auto & param : rawparams) {
      margparameters.push_back(ParameterBlockMeta(param.second, param.first, problem_->GetManifold(param.second),
                                                  problem_->IsParameterBlockConstant(param.second),
                                                  problem_->ParameterBlockSize(param.second),
                                                  problem_->ParameterBlockTangentSize(param.second),
                                                  isLandmark(param.first)));
    }
    ::ceres::LossFunction* lossFunction = it->second.lossFunctionPtr;
    marginalizer.addResidualBlock(errorInterfacePtr, margparameters, lossFunction);
  }

  std::set<uint64_t> paramBlockIdSet;
  for (auto parameterBlockIdToPointer : id2ParameterBlock_Map_) {
    if (problem_->IsParameterBlockConstant(parameterBlockIdToPointer.second.data)) {
      continue;
    }
    // only use parameters that have at least one residual block.
    if (id2ResidualBlock_Multimap_.count(parameterBlockIdToPointer.first))
      paramBlockIdSet.insert(parameterBlockIdToPointer.first);
  }
  size_t foundPose = paramBlockIdSet.erase(poseId);
  size_t foundSpeedAndBias = 0;
  for (auto id : speedAndBiasIdList) {
    foundSpeedAndBias += paramBlockIdSet.erase(id);
  }
  if (foundPose + foundSpeedAndBias != 1 + speedAndBiasIdList.size())
    throw std::runtime_error("Pose, speed or bias not found in parameter block list!");

  std::vector<uint64_t> allParamBlockIds(paramBlockIdSet.begin(),
                                         paramBlockIdSet.end());
  std::vector<bool> keepBlocks(allParamBlockIds.size(), true);
  marginalizer.marginalizeOut(allParamBlockIds, keepBlocks);
  if(marginalizer.H().rows() != 15)
    throw std::runtime_error("The only block left in H should have 15 rows!");
  MatrixPseudoInverse::pseudoInverseSymm(marginalizer.H(), *cov);
  return true;
}

}  //namespace ceres
}  //namespace bsplines

