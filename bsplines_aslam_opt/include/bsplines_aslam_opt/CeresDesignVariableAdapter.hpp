// given a parameter block as a double pointer, and its ceres Manifold,
// adapt it as an aslam::backend::DesignVariable

#ifndef ASLAM_BACKEND_CERES_DV_ADAPTER_HPP
#define ASLAM_BACKEND_CERES_DV_ADAPTER_HPP

#include <aslam/backend/DesignVariable.hpp>
#include <boost/shared_ptr.hpp>

#include <ceres/manifold.h>

#include <sm/boost/null_deleter.hpp>

namespace aslam {
  namespace backend {
    class CeresDesignVariableAdapter : public DesignVariable {
    public:
      EIGEN_MAKE_ALIGNED_OPERATOR_NEW
      // a variable wrapped with the CeresDesignVariableAdapter has to define the
      // DesignVariableDimension enum (requirement of apriori error terms)
      //enum {
      //  DesignVariableDimension = T::DesignVariableDimension
      //};

      /// \brief The dv pointer must remain valid for the life of the optimization problem.
      CeresDesignVariableAdapter(double* dv, int dim, int min_dim, const ::ceres::Manifold *manifold);

      virtual ~CeresDesignVariableAdapter();

      Eigen::VectorXd getParameters();

      double* valuePtr();

      const double* constValuePtr() const;

      int dimensions() const {
        return _dim;
      }

      const ::ceres::Manifold *manifold() const {
        return _manifold;
      }

    private:
      /// \brief what is the number of dimensions of the perturbation variable.
      virtual int minimalDimensionsImplementation() const;

      /// \brief Update the design variable.
      virtual void updateImplementation(const double* dp, int size);

      /// \brief Revert the last state update.
      virtual void revertUpdateImplementation();

      /// Returns the content of the design variable
      virtual void getParametersImplementation(Eigen::MatrixXd& value) const;

      /// Sets the content of the design variable
      virtual void setParametersImplementation(const Eigen::MatrixXd& value);

      virtual void minimalDifferenceImplementation(const Eigen::MatrixXd& xHat, Eigen::MatrixXd& outDifference) const;

      virtual void minimalDifferenceAndJacobianImplementation(const Eigen::MatrixXd& xHat, Eigen::MatrixXd& outDifference, Eigen::MatrixXd& outJacobian) const;

      /// \brief the design variable being wrapped.
      double *_dv;
      int _dim;
      int _min_dim;
      const ::ceres::Manifold *_manifold;

      /// \brief a backup for reverting the state.
      Eigen::VectorXd _backup;
    };

  } // namespace backend
} // namespace aslam

#include "impl/CeresDesignVariableAdapter.hpp"

#endif /* ASLAM_BACKEND_CERES_DV_ADAPTER_HPP */
