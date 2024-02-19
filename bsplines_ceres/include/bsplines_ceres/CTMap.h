#ifndef BSPLINES_CERES_CT_MAP_H
#define BSPLINES_CERES_CT_MAP_H

#include <unordered_map>

#include <ceres/problem.h>
#include <ceres/solver.h>

#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SO3BSpline.hpp>

#include <bsplines_ceres/ReprojectionFactors.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <bsplines_ceres/PriorFactors.h>

namespace bsplines {
namespace ceres {
struct ParameterBlockMetadata {
  double *data;
  bool managed; // is the data managed by this struct?
  uint64_t id;
  int size;  // global size of the parameter block.

  ParameterBlockMetadata(double *_data, bool _managed, uint64_t _id, int _size)
                         : data(_data), managed(_managed),
                         id(_id), size(_size) {}
  ~ParameterBlockMetadata() {
    if (managed) {
      delete[] data;
    }
  }
};

class CTMap {
public:
  static constexpr int MySplineOrder = 5;
  typedef bsplines::EuclideanBSpline<MySplineOrder, 3, bsplines::NsecTimePolicy>::TYPE R3Spline;
  typedef bsplines::SO3BSpline<MySplineOrder, bsplines::NsecTimePolicy>::TYPE SO3Spline;
  typedef bsplines::NsecTimePolicy::time_t time_t;
  typedef bsplines::NsecTimePolicy::duration_t duration_t;

  using ReprojectionT = ReprojectionFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using HPReprojectionT = HPReprojectionFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using AccelConstBiasT = AccelConstBiasFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using GyroConstBiasT = GyroConstBiasFactor<
      MySplineOrder, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using R3PriorT = RnSplinePrior<MySplineOrder, 3, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
  using SO3PriorT = SO3SplinePrior<MySplineOrder, bsplines::NsecTimePolicy>;

  CTMap(::ceres::EvaluationCallback* evaluation_callback = nullptr) {
    problemOptions.evaluation_callback = evaluation_callback;
    problemOptions.local_parameterization_ownership =
        ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    problemOptions.loss_function_ownership =
        ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    problemOptions.cost_function_ownership =
        ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
    problemOptions.enable_fast_removal = false;
  }

  ~CTMap() {
  }

  ::ceres::ResidualBlockId addResidualBlock(
    std::shared_ptr<::ceres::CostFunction> cost_function,
    ::ceres::LossFunction* loss_function,
    const std::vector<double *>& parameter_blocks) {
    return problem_->AddResidualBlock(cost_function.get(), loss_function,
                                      parameter_blocks);
  }

  ::ceres::ResidualBlockId addResidualBlock(
    std::shared_ptr<::ceres::CostFunction> cost_function,
    ::ceres::LossFunction* loss_function,
    double *parameter_block) {
    return problem_->AddResidualBlock(cost_function.get(), loss_function,
                                      parameter_block);
  }

  // for common parameter blocks, involves copying the data.
  bool addParameterBlockToRecordCopy(double *parameterBlock, int size, uint64_t blockid) {
    if (parameterBlockExists(blockid)) {
      return false;
    }
    double *pbcopy = new double[size];
    std::copy(parameterBlock, parameterBlock + size, pbcopy);
    ParameterBlockMetadata pbmetadata(pbcopy, true, blockid, size);
    id2ParameterBlock_Map_.insert(std::pair<uint64_t, ParameterBlockMetadata>(blockid, pbmetadata));
    return true;
  }

  // for bspline parameter blocks, does not copy the data.
  bool addParameterBlockToRecord(double *parameterBlock, int size, uint64_t blockid) {
    ParameterBlockMetadata pbmetadata(parameterBlock, false, blockid, size);
    id2ParameterBlock_Map_.insert(std::pair<uint64_t, ParameterBlockMetadata>(blockid, pbmetadata));
    return true;
  }

  // for parameter blocks that has been added to record before.
  bool addParameterBlockToProblem(uint64_t blockid, ::ceres::Manifold *manifold) {
    if (!parameterBlockExists(blockid)) {
      return false;
    }
    ParameterBlockMetadata &pbmetadata = id2ParameterBlock_Map_.find(blockid)->second;
    problem_->AddParameterBlock(pbmetadata.data, pbmetadata.size, manifold);
    return true;
  }

  std::vector<double *> parameters(::ceres::ResidualBlockId residualBlockId) const { 
    // get the parameter blocks connected
    std::vector<double *> parameterBlocks;
    problem_->GetParameterBlocksForResidualBlock(residualBlockId, &parameterBlocks);
    return parameterBlocks;
  }

  double *parameterBlockPtr(uint64_t parameterBlockId) {
    if (id2ParameterBlock_Map_.find(parameterBlockId) == id2ParameterBlock_Map_.end())
        return nullptr;
    else
        return id2ParameterBlock_Map_.find(parameterBlockId)->second.data;
  }

  const double *parameterBlockPtr(uint64_t parameterBlockId) const {
    if (id2ParameterBlock_Map_.find(parameterBlockId) == id2ParameterBlock_Map_.end())
        return nullptr;
    else
        return id2ParameterBlock_Map_.find(parameterBlockId)->second.data;
  }

  bool parameterBlockExists(uint64_t parameterBlockId) const {
    if (id2ParameterBlock_Map_.find(parameterBlockId)
        == id2ParameterBlock_Map_.end())
      return false;
    return true;
  }

  const ::ceres::Problem* problemUnsafe() const {
    return problem_.get();
  }

  void resetProblem() {
    problem_.reset(new ::ceres::Problem(problemOptions));
  }

  /**
   * @brief Remove a parameter block from the problem.
   * @warning Removing a residual or parameter block will destroy the implicit ordering, 
   * rendering the jacobian or residuals returned from the solver uninterpretable.
   */
  bool removeParameterBlock(uint64_t parameterBlockId) {
    if (!parameterBlockExists(parameterBlockId))
      return false;
    // remove all connected residuals
    double *pbptr = parameterBlockPtr(parameterBlockId);
    std::vector<::ceres::ResidualBlockId> residual_blocks;
    problem_->GetResidualBlocksForParameterBlock(pbptr,&residual_blocks);
    for (size_t i = 0; i < residual_blocks.size(); ++i) {
      problem_->RemoveResidualBlock(residual_blocks[i]); 
    }
    problem_->RemoveParameterBlock(pbptr);
    id2ParameterBlock_Map_.erase(parameterBlockId);
    return true;
  }

  /**
   * @brief Remove a residual block from the problem.
   * @warning Removing a residual or parameter block will destroy the implicit ordering, 
   * rendering the jacobian or residuals returned from the solver uninterpretable.
   */
  bool removeResidualBlock(::ceres::ResidualBlockId residualBlockId) {
    problem_->RemoveResidualBlock(residualBlockId);
    return true;
  }

  // Get the residual blocks of a parameter block.
  std::vector<::ceres::ResidualBlockId> residuals(uint64_t parameterBlockId) const {
    if (!parameterBlockExists(parameterBlockId))
      return std::vector<::ceres::ResidualBlockId>();
    std::vector<::ceres::ResidualBlockId> returnResiduals;
    problem_->GetResidualBlocksForParameterBlock(parameterBlockPtr(parameterBlockId), &returnResiduals);
    return returnResiduals;
  }

  bool setParameterBlockConstant(uint64_t parameterBlockId) {
    if (!parameterBlockExists(parameterBlockId))
      return false;
    double *parameterBlock = id2ParameterBlock_Map_.find(
        parameterBlockId)->second.data;
    problem_->SetParameterBlockConstant(parameterBlock);
    return true;
  }

  bool setParameterBlockVariable(uint64_t parameterBlockId) {
    if (!parameterBlockExists(parameterBlockId))
      return false;
    double *parameterBlock = id2ParameterBlock_Map_.find(
        parameterBlockId)->second.data;
    problem_->SetParameterBlockVariable(parameterBlock);
    return true;
  }

  void solve() {
    ::ceres::Solve(options, problem_.get(), &summary);
  }

  typedef std::unordered_map<uint64_t, ParameterBlockMetadata> Id2ParameterBlock_Map;
public:
  ::ceres::Problem::Options problemOptions;
  ::ceres::Solver::Options options;
  ::ceres::Solver::Summary summary;
  std::shared_ptr<::ceres::Problem> problem_;  // may reset once in a while

  // The trajectory with its underlying parameter blocks and associated knot matrices.
  R3Spline r3Spline_;  // The spline for the position p_WB
  SO3Spline so3Spline_;  // The spline for the orientation q_WB

  // The parameter blocks other than the pose spline blocks. 
  // It records the parameter blocks as double pointers. 
  // It will not clear until the program end.
  Id2ParameterBlock_Map id2ParameterBlock_Map_;
};
}  // namespace ceres
}  // namespace bsplines

#endif