
#include <gtest/gtest.h>
#include <sm/kinematics/quaternion_algebra.hpp>

TEST(QuaternionAlgebra, qslerp) {
    Eigen::Vector4d q1 = Eigen::Vector4d::Random();
    Eigen::Vector4d q2 = Eigen::Vector4d::Random();
    q1 << -0.7991361254739773,	0.5802445217658124,	-0.15691870985238374,	0.00861779678729416;
    q2 << 0.7920316065106556,	-0.5867820597392847,	0.16831483713023818,	0.006547080119731704;

    double r = 0.5;
    Eigen::Vector4d q = sm::kinematics::qslerp(q1, q2, r);

    Eigen::Quaterniond eq1(q1);
    Eigen::Quaterniond eq2(q2);
    Eigen::Quaterniond eq = eq1.slerp(r, eq2);
    EXPECT_LT((eq.coeffs() - q).squaredNorm(), 1e-6)
              << "q: " << q.transpose() << "\neq: " << eq.coeffs().transpose();
}