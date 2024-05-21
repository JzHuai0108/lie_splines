namespace aslam {
  namespace backend {
    CeresDesignVariableAdapter::CeresDesignVariableAdapter(double* dv, int dim, int min_dim, const ::ceres::Manifold *manifold)
    {
      _dv = dv;
      _dim = dim;
      _min_dim = min_dim;
      _manifold = manifold;
    }

    CeresDesignVariableAdapter::~CeresDesignVariableAdapter()
    {
    }

    /// \brief what is the number of dimensions of the perturbation variable.
    int CeresDesignVariableAdapter::minimalDimensionsImplementation() const
    {
      return _min_dim;
    }

    Eigen::VectorXd CeresDesignVariableAdapter::getParameters()
    {
      Eigen::VectorXd p;
      p.resize(_dim);
      memcpy(p.data(), _dv, _dim * sizeof(double));
      return p;
    }

    /// \brief Update the design variable.
    void CeresDesignVariableAdapter::updateImplementation(const double* dp, int /* size */)
    {
      _backup.resize(_dim);
      memcpy(_backup.data(), _dv, _dim * sizeof(double));
      _manifold->Plus(_dv, dp, _dv);
    }

    /// \brief Revert the last state update.
    void CeresDesignVariableAdapter::revertUpdateImplementation()
    {
      memcpy(_dv, _backup.data(), _dim * sizeof(double));
    }

    double *CeresDesignVariableAdapter::valuePtr()
    {
      return _dv;
    }

    const double *CeresDesignVariableAdapter::constValuePtr() const
    {
      return _dv;
    }

    void CeresDesignVariableAdapter::getParametersImplementation(
        Eigen::MatrixXd& value) const {
      value.resize(_dim, 1);
      memcpy(value.data(), _dv, _dim * sizeof(double));
    }

    void CeresDesignVariableAdapter::setParametersImplementation(
        const Eigen::MatrixXd& value) {
      _backup.resize(_dim, 1);
      memcpy(_backup.data(), _dv, _dim * sizeof(double));
      memcpy(_dv, value.data(), _dim * sizeof(double));
    }

    void CeresDesignVariableAdapter::minimalDifferenceImplementation(const Eigen::MatrixXd& /* xHat */, Eigen::MatrixXd& /* outDifference */) const
    {
    	// TODO: implement
    }

    void CeresDesignVariableAdapter::minimalDifferenceAndJacobianImplementation(const Eigen::MatrixXd& /* xHat */, Eigen::MatrixXd& /* outDifference */, Eigen::MatrixXd& /* outJacobian */) const
    {
    	// TODO: implement
    }


  } // namespace backend
} // namespace aslam
