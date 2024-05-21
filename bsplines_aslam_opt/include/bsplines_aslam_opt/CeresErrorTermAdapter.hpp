
// inherit public ErrorTermFs
// given a ceres CostFunction, adapt it as an aslam::backend::ErrorTermFs.

#ifndef ASLAM_BACKEND_CERES_ET_ADAPTER_HPP
#define ASLAM_BACKEND_CERES_ET_ADAPTER_HPP

#include <aslam/backend/ErrorTermDs.hpp>
#include <bsplines_aslam_opt/CeresDesignVariableAdapter.hpp>

#include <ceres/cost_function.h>

namespace aslam {
  namespace backend {
    class CeresErrorTermAdapter : public aslam::backend::ErrorTermDs {
    public:
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW

      typedef aslam::backend::ErrorTermDs parent_t;

      explicit CeresErrorTermAdapter(const ceres::CostFunction* cost_function) : parent_t(cost_function->num_residuals()),
          cost_function_(cost_function) {
          int ERR_DIM = cost_function->num_residuals();
          this->setInvR(Eigen::MatrixXd::Identity(ERR_DIM, ERR_DIM));
      }

      virtual ~CeresErrorTermAdapter() {
      }

      void setCustomDesignVariables(const std::vector<aslam::backend::CeresDesignVariableAdapter *>& designVariables) {
        parameter_blocks_.clear();
        parameter_blocks_.reserve(designVariables.size());
        for (size_t i = 0; i < designVariables.size(); ++i) {
          parameter_blocks_.push_back(designVariables[i]->valuePtr());
        }
        design_vars_ = designVariables;
        std::vector<aslam::backend::DesignVariable *> designVariablesPtrs(designVariables.begin(), designVariables.end());
        this->setDesignVariables(designVariablesPtrs);
      }

      /// \brief evaluate the error term
      double evaluateErrorImplementation() override {
        int ERR_DIM = cost_function_->num_residuals();
        Eigen::VectorXd error(ERR_DIM);
        cost_function_->Evaluate(parameter_blocks_.data(), error.data(), nullptr);
        this->setError(error);
        return this->evaluateChiSquaredError();
      }

      /// \brief evaluate the jacobian
      void evaluateJacobiansImplementation(aslam::backend::JacobianContainer & outJ) override {
        std::vector<double*> jacobians;
        int ERR_DIM = cost_function_->num_residuals();
        std::vector<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>> jacobian_mats;
        jacobians.resize(parameter_blocks_.size());
        jacobian_mats.resize(parameter_blocks_.size());
        for (size_t i = 0; i < parameter_blocks_.size(); ++i) {
          jacobian_mats[i].resize(ERR_DIM, design_vars_[i]->minimalDimensions());
          jacobians[i] = jacobian_mats[i].data();
        }
        Eigen::VectorXd error(ERR_DIM);
        cost_function_->Evaluate(parameter_blocks_.data(), &error[0], jacobians.data());
        for (size_t i = 0; i < parameter_blocks_.size(); ++i) {
          const ::ceres::Manifold *m = design_vars_[i]->manifold();
          Eigen::Matrix<double, -1, -1, Eigen::RowMajor> minusJac(design_vars_[i]->dimensions(), design_vars_[i]->minimalDimensions());
          m->MinusJacobian(design_vars_[i]->valuePtr(), minusJac.data());
          outJ.add(design_vars_[i], jacobian_mats[i] * minusJac);
        }
      }

    private:
      const ::ceres::CostFunction *cost_function_;
      std::vector<double*> parameter_blocks_;
      std::vector<aslam::backend::CeresDesignVariableAdapter *> design_vars_;
    };
  } // backend
} // aslam
#endif /* ASLAM_BACKEND_CERES_ET_ADAPTER_HPP */
