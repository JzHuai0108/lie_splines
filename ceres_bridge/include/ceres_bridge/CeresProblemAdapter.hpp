#ifndef ASLAM_BACKEND_CERES_PROBLEM_ADAPTER_HPP
#define ASLAM_BACKEND_CERES_PROBLEM_ADAPTER_HPP

#include <aslam/calibration/core/OptimizationProblem.h>
#include <ceres_bridge/CeresDesignVariableAdapter.hpp>
#include <ceres_bridge/CeresErrorTermAdapter.hpp>

#include <ceres/problem.h>

#include <typeinfo>

namespace aslam {
  namespace backend {
    class CeresProblemAdapter : public aslam::calibration::OptimizationProblem {
        // given a ceres problem, convert its parameter block by adapters,
        // convert its cost functions by adapters, 
        // and build a problem usable by aslam::backend::Optimizer2
    public:
        CeresProblemAdapter(::ceres::Problem &problem, const std::vector<double *> &calib_params) : 
                problem_(problem) {
            adaptParameterBlocks(calib_params);
            adaptCostFunctions();
        }

        virtual ~CeresProblemAdapter() {
            for (auto &m : added_manifolds_) {
                delete m;
            }
        }

        void adaptParameterBlocks(const std::vector<double *> &calib_params) {
            std::vector<double *> parameter_blocks;
            problem_.GetParameterBlocks(&parameter_blocks);
            int blockBase = 0;
            for (size_t i = 0; i < parameter_blocks.size(); ++i) {
                double *block = parameter_blocks[i];
                int dim = problem_.ParameterBlockSize(block);
                int min_dim = problem_.ParameterBlockTangentSize(block);
                const ::ceres::Manifold *manifold = problem_.GetManifold(block);
                bool fixed = problem_.IsParameterBlockConstant(block);
                ::ceres::Manifold *proxy_manifold = nullptr;
                if (manifold == nullptr) {
                    proxy_manifold = new ::ceres::EuclideanManifold<ceres::DYNAMIC>(dim);
                    added_manifolds_.push_back(proxy_manifold);
                }
                boost::shared_ptr<aslam::backend::CeresDesignVariableAdapter> dv(new aslam::backend::CeresDesignVariableAdapter(block, dim, min_dim, 
                        manifold == nullptr ? proxy_manifold : manifold));
                if (fixed) {
                    dv->setActive(false);
                } else {
                    dv->setActive(true);
                }
                dv->setBlockIndex(i);
                dv->setColumnBase(blockBase);
                blockBase += dv->minimalDimensions();
                design_vars_.insert(std::make_pair(block, dv.get()));
                int groupid = 1;
                if (std::find(calib_params.begin(), calib_params.end(), block) != calib_params.end()) {
                    groupid = 0;
                }
                addDesignVariable(dv, groupid);
            }
        }

        void adaptCostFunctions() {
            std::vector<::ceres::ResidualBlockId> residual_blocks;
            problem_.GetResidualBlocks(&residual_blocks);
            int rows = 0;
            for (size_t i = 0; i < residual_blocks.size(); ++i) {
                ::ceres::ResidualBlockId residual_block = residual_blocks[i];
                const ceres::CostFunction *cost_function = problem_.GetCostFunctionForResidualBlock(residual_block);
                std::vector<double *> parameter_blocks;
                problem_.GetParameterBlocksForResidualBlock(residual_block, &parameter_blocks);

                boost::shared_ptr<CeresErrorTermAdapter> et(new CeresErrorTermAdapter(cost_function));
                std::vector<aslam::backend::CeresDesignVariableAdapter *> design_vars;
                design_vars.reserve(parameter_blocks.size());
                for (size_t j = 0; j < parameter_blocks.size(); ++j) {
                    auto it = design_vars_.find(parameter_blocks[j]);
                    if (it == design_vars_.end()) {
                        throw std::runtime_error("Design variable not found");
                    }
                    design_vars.push_back(it->second);
                }
                et->setCustomDesignVariables(design_vars);

                const ::ceres::LossFunction *loss_function = problem_.GetLossFunctionForResidualBlock(residual_block);
                if (loss_function != nullptr) {
                    const ::ceres::HuberLoss* l = dynamic_cast<const ::ceres::HuberLoss*>(loss_function);
                    if (l != nullptr) {
                        boost::shared_ptr<aslam::backend::HuberMEstimator> m_estimator(new aslam::backend::HuberMEstimator(1.0));
                        et->setMEstimatorPolicy(m_estimator);
                    } else {
                        const ::ceres::CauchyLoss* c = dynamic_cast<const ::ceres::CauchyLoss*>(loss_function);
                        if (c != nullptr) {
                            boost::shared_ptr<aslam::backend::CauchyMEstimator> m_estimator(new aslam::backend::CauchyMEstimator(1.0));
                            et->setMEstimatorPolicy(m_estimator);
                        } else {
                            std::string s = typeid(*loss_function).name();
                            throw std::runtime_error("Unable to convert loss function " + s + " to MEstimatorPolicy");
                        }
                    }
                }
                et->setRowBase(rows);
                rows += et->dimension();
                addErrorTerm(et);
            }
        }

        void checkError() const {
            ::ceres::Problem::EvaluateOptions options;
            options.apply_loss_function = false;
            double ce2 = 0.0;
            problem_.Evaluate(options, &ce2, nullptr, nullptr, nullptr);
            options.apply_loss_function = true;
            double cwe2 = 0.0;
            problem_.Evaluate(options, &cwe2, nullptr, nullptr, nullptr);
            std::cout << "ceres problem raw cost " << ce2 << ", cost with loss " << cwe2 << std::endl;
        }

        ceres::Problem& problem() {
            return problem_;
        }

        const ceres::Problem& problem() const {
            return problem_;
        }

    private:
        ::ceres::Problem &problem_;
        std::unordered_map<double *, aslam::backend::CeresDesignVariableAdapter*> design_vars_;
        std::vector<::ceres::Manifold *> added_manifolds_;
    }; // class CeresProblemAdapter
  } // namespace backend
} // namespace aslam
#endif /* ASLAM_BACKEND_CERES_PROBLEM_ADAPTER_HPP */
