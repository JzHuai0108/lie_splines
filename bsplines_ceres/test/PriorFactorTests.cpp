#include <gtest/gtest.h>
#include <Eigen/Geometry>
#include <bsplines_ceres/PriorFactors.h>
#include <bsplines_ceres/RotationManifold.h>
#include <bsplines_ceres/RelativeError.h>

TEST(PriorFactorTest, SO3Prior) {
    Eigen::Quaterniond q = Eigen::Quaterniond::UnitRandom();
    Eigen::Matrix<double, 3, 1> sigma = Eigen::Matrix<double, 3, 1>::Random();
    bsplines::ceres::RotationManifold manifold = bsplines::ceres::RotationManifold();
    bsplines::ceres::SO3Prior f(q, sigma, &manifold);
    Eigen::Quaterniond q2(Eigen::AngleAxisd(0.1, Eigen::Vector3d::Random().normalized()));
    q2 = q2 * q;
    Eigen::Vector3d res;
    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> ja, jn;
    std::vector<double *> params{q2.coeffs().data()};
    std::vector<double *> jac{ja.data()};
    std::vector<double *> jacn{jn.data()};
    f.Evaluate(params.data(), res.data(), jac.data());
    f.EvaluateNumeric(params.data(), res.data(), jacn.data());
    EXPECT_TRUE(ja.isApprox(jn, 1e-6)) << "ja\n" << ja << "\njn\n" << jn;
}

TEST(PriorFactorTest, EuclideanError) {
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Random();
    Eigen::Matrix<double, 6, 1> sigma = Eigen::Matrix<double, 6, 1>::Random();
    bsplines::ceres::EuclideanPrior<6> f(b, sigma);
    Eigen::Matrix<double, 6, 1> r;
    Eigen::Matrix<double, 6, 1> p = Eigen::Matrix<double, 6, 1>::Random();
    std::vector<double *> params{p.data()};
    Eigen::Matrix<double, 6, 6, Eigen::RowMajor> j1;
    std::vector<double *> jacs{j1.data()};
    f.Evaluate(params.data(), r.data(), jacs.data());
    Eigen::Matrix<double, 6, 6, Eigen::RowMajor> ej1;
    std::vector<double *> jacsn{ej1.data()};
    f.EvaluateNumeric(params.data(), r.data(), jacsn.data());
    EXPECT_TRUE(j1.isApprox(ej1, 1e-6)) << "j1\n" << j1 << "\nej1\n" << ej1;
    Eigen::Matrix<double, 6, 1> r2;
    r2 = (p - b).cwiseProduct(sigma.cwiseInverse());
    EXPECT_TRUE(r.isApprox(r2, 1e-6)) << "r\n" << r << "\nr2\n" << r2;
}

TEST(RelativeErrorTest, EuclideanRelativeError) {
    Eigen::Matrix<double, 6, 1> b = Eigen::Matrix<double, 6, 1>::Random();
    Eigen::Matrix<double, 6, 1> sigma = Eigen::Matrix<double, 6, 1>::Random();
    bsplines::ceres::EuclideanRelativeError<6> f(b, sigma);
    Eigen::Matrix<double, 6, 1> r;
    Eigen::Matrix<double, 6, 1> p = Eigen::Matrix<double, 6, 1>::Random();
    Eigen::Matrix<double, 6, 1> q = Eigen::Matrix<double, 6, 1>::Random();
    std::vector<double *> params{p.data(), q.data()};
    Eigen::Matrix<double, 6, 6, Eigen::RowMajor> j1, j2;
    std::vector<double *> jacs{j1.data(), j2.data()};
    f.Evaluate(params.data(), r.data(), jacs.data());
    Eigen::Matrix<double, 6, 6, Eigen::RowMajor> ej1, ej2;
    std::vector<double *> jacsn{ej1.data(), ej2.data()};
    f.EvaluateNumeric(params.data(), r.data(), jacsn.data());
    EXPECT_TRUE(j1.isApprox(ej1, 1e-6)) << "j1\n" << j1 << "\nej1\n" << ej1;
    EXPECT_TRUE(j2.isApprox(ej2, 1e-6)) << "j2\n" << j2 << "\nej2\n" << ej2;
    Eigen::Matrix<double, 6, 1> r2;
    r2 = (p - q - b).cwiseProduct(sigma.cwiseInverse());
    EXPECT_TRUE(r.isApprox(r2, 1e-6)) << "r\n" << r << "\nr2\n" << r2;
}
