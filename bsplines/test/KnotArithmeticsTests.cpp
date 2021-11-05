
#include <bsplines/KnotArithmetics.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <gtest/gtest.h>

using namespace bsplines;
// check that the DeltaFree is the same as Uniform by default.
TEST(KnotArithmeticTestSuite, testDeltaFree) {
  typedef typename bsplines::NsecTimePolicy::time_t time_t;
  typedef typename bsplines::NsecTimePolicy::duration_t duration_t;
  time_t tMin(0);
  time_t tMax(10e9);
  int numSegments = 20;
  int splineOrder = 5;

  IntervalUniformKnotGenerator<bsplines::NsecTimePolicy> knotGenerator(
      splineOrder, tMin, tMax, numSegments);
  std::vector<time_t> uniformTimes;

  while (knotGenerator.hasNextKnot()) {
    uniformTimes.push_back(knotGenerator.getNextKnot());
  }

  DeltaFreeKnotGenerator<bsplines::NsecTimePolicy> knotGeneratorFree(
      splineOrder, tMin, tMax, numSegments, duration_t(0));
  std::vector<time_t> times;

  while (knotGeneratorFree.hasNextKnot()) {
    times.push_back(knotGeneratorFree.getNextKnot());
  }

  EXPECT_EQ(uniformTimes.size(), times.size());
  for (size_t i = 0; i < uniformTimes.size(); ++i) {
    EXPECT_EQ(uniformTimes[i], times[i]);
  }
}

TEST(KnotArithmeticTestSuite, testDeltaFree2) {
  typedef typename bsplines::NsecTimePolicy::time_t time_t;
  typedef typename bsplines::NsecTimePolicy::duration_t duration_t;
  time_t tMin(0);
  time_t tMax(10e9);
  int numSegments = 20;
  int splineOrder = 5;
  DeltaFreeKnotGenerator<bsplines::NsecTimePolicy> knotGeneratorFree(
      splineOrder, tMin, tMax, numSegments, duration_t(0));
  std::vector<time_t> times;

  while (knotGeneratorFree.hasNextKnot()) {
    times.push_back(knotGeneratorFree.getNextKnot());
  }

  std::vector<time_t> validKnots;
  time_t time = tMin;
  duration_t delta = (tMax - tMin) / numSegments;
  for (int i = 0; time <= tMax; ++i) {
    validKnots.push_back(time);
    time += delta;
  }
  DeltaFreeKnotGenerator<bsplines::NsecTimePolicy> knotGeneratorFree2(
      splineOrder, validKnots);

  std::vector<time_t> times2;
  while (knotGeneratorFree2.hasNextKnot()) {
    times2.push_back(knotGeneratorFree2.getNextKnot());
  }

  EXPECT_EQ(times.size(), times2.size());
  for (size_t i = 0; i < times.size(); ++i) {
    EXPECT_EQ(times[i], times2[i]);
  }
}
