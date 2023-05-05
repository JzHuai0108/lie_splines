#include <vector>
#include <Eigen/Core>
#include <gtest/gtest.h>

TEST(EigenTestSuite, reinterpretCast) {
  constexpr int D = 20;
  Eigen::Matrix<double, D, 1> v;
  for (int i = 0; i < D; ++i) {
    v[i] = i + 1;
  }
  std::vector<double> a(D);
  for (int i = 0; i < D; ++i) {
    a[i] = D + i + 1;
  }

  double *p = v.data();
  Eigen::Matrix<double, D, 1> *vp1 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(p);
  Eigen::Matrix<double, D, 1> *vp2 =
      reinterpret_cast<Eigen::Matrix<double, D, 1> *>(a.data());
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp1)[i], p[i]);
    EXPECT_EQ((*vp2)[i], a[i]);
  }

  (*vp2)[0] = 10;
  (*vp2)[1] = 20;
  (*vp2)[2] = 30;
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp2)[i], a[i]);
  }

  Eigen::Matrix<double, D, 1> c = *vp2;
  for (int i = 0; i < D; ++i) {
    EXPECT_EQ((*vp2)[i], c[i]);
  }
}
