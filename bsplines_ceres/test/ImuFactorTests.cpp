#include <gtest/gtest.h>
#include <bsplines_ceres/ImuFactors.hpp>

TEST(ImuFactorTestSuite, AccelFactorEvaluate) {
  // create an random Euclidean B spline, search for "getEvaluatorAt)" and refer to the implementation.
  // choose some control points e.g., from index 8 to 12
  // copy out these control points as parameters
  // create an accelFactor
  // evaluate value and analytic Jacobian using these parameters
  // compute numerical Jacobian with evaluate(), refer to "TEST(RelMotionTestSuite, SO3Evaluate)"
  // check that the analytic Jacobian is the same as numerical Jacobian.
  EXPECT_EQ(1, 1);
}
