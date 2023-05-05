#include <bsplines/NsecTimePolicy.hpp>
#include <sm/timing/NsecTimeUtilities.hpp>

#include <gtest/gtest.h>

TEST(TimePolicy, double) {
  bsplines::NsecTimePolicy tp;
  sm::timing::NsecTime t1 = tp.getOne() * 2.5;
  double t2 = bsplines::NsecTimePolicy::getTimeAsDouble(t1);
  EXPECT_LT(fabs(t2 - 2.5), 1e-7);

  bsplines::SimpleTypeTimePolicy<double> td;
  double d1 = td.getOne() * 2.5;
  double d2 = bsplines::SimpleTypeTimePolicy<double>::getTimeAsDouble(d1);
  EXPECT_LT(fabs(d2 - 2.5), 1e-7);
}
