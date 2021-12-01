/**
 * @file   SO3BSplineTests.cpp
 * @author
 * @date
 *
 * @brief  Tests of the cumulative uniform B splines on Euclidean space and
 * SO(3) whose derivatives are computed with the naive recursive approach.
 *
 */

#include "DiffManifoldBSplineTests.hpp"
#include <algorithm>

namespace bsplines {

TEST(SO3BSplineTestSuite, testSO3BSplineCompilation) {
  SO3BSpline<splineOrder>::TYPE rbspline;
  const SO3BSpline<splineOrder>::TYPE::point_t p =
      SO3BSpline<splineOrder>::TYPE::point_t(1, 0, 0, 0);
  rbspline.initConstantUniformSpline(minTime, maxTime, numberOfSegments, p);
  sm::eigen::assertEqual(rbspline.getEvaluatorAt<0>(minTime).eval(), p,
                         SM_SOURCE_FILE_POS);
}

TEST(SO3BSplineTestSuite, differentEvalMethodsEvalTheSame) {
  SO3TestSpline spline;
  SO3TestSplineD splineD(splineOrder);

  initMinimalSpline(spline);
  initMinimalSpline(splineD);
  spline.print();
  SO3TestSpline::point_t p;
  for (int i = 0,
           n = knot_arithmetics::getNumControlVerticesRequired(2, splineOrder);
       i < n; i++) {
    spline.getManifold().randomizePoint(p);
    spline.addControlVertex(i, p);
    splineD.addControlVertex(i, p);
  }
  spline.print();
  SO3TestSpline::full_jacobian_t jac1, jac2;
  SO3TestSplineD::full_jacobian_t jac3;

  for (int i = 0, n = 10; i < n; i++) {
    double t = (spline.getMaxTime() - spline.getMinTime()) / (n - 1) * i +
               spline.getMinTime();
    SO3TestSpline::Evaluator<splineOrder + 1> eval =
        spline.getEvaluatorAt<splineOrder + 1>(t);
    SO3TestSplineD::Evaluator<splineOrder + 1> eval2 =
        splineD.getEvaluatorAt<splineOrder + 1>(t);

    //		std::cout << std::endl << "t = "<< t << std::endl;
    sm::eigen::assertNear(eval.evalDRecursive(0), eval.evalGeneric(), 1E-9,
                          SM_SOURCE_FILE_POS);
    sm::eigen::assertNear(eval.evalDRecursive(1), eval.evalD1Special(), 1E-9,
                          SM_SOURCE_FILE_POS);

    for (unsigned i = 0; i < std::min(splineOrder + 1, unsigned(4)); i++) {
      sm::eigen::assertNear(eval.evalDRecursive(i), eval2.evalDRecursive(i), 0,
                            SM_SOURCE_FILE_POS);
    }
    for (unsigned i = 0; i < std::min(splineOrder + 1, unsigned(3)); i++) {
      // compare generic recursive computation of Jacobian with the optimized
      // one.s
      eval.evalJacobianDRecursive(i, jac1);
      eval.evalJacobian(i, jac2);
      eval2.evalJacobian(i, jac3);
      sm::eigen::assertNear(jac1, jac2, std::numeric_limits<double>::epsilon(),
                            SM_SOURCE_FILE_POS);
      sm::eigen::assertNear(jac2, jac3, std::numeric_limits<double>::epsilon(),
                            SM_SOURCE_FILE_POS);
    }
  }
}

TEST(SO3BSplineTestSuite, testDExp) {
  DExpTester<SO3ManifoldConf<>::Manifold>::testFunc(100, 10);
}

TEST(SO3BSplineTestSuite, evalRiD1) {
  SplineEvalRiDTester<SO3TestSpline, 1>::testFunc(10, 10);
}
TEST(SO3BSplineTestSuite, evalRiD2) {
  SplineEvalRiDTester<SO3TestSpline, 2>::testFunc(10, 10);
}
TEST(SO3BSplineTestSuite, evalRiD3) {
  SplineEvalRiDTester<SO3TestSpline, 3>::testFunc(10, 10);
}

TEST(SO3BSplineTestSuite, evalD1) {
  SplineEvalDTester<SO3TestSpline, 1>::testFunc(10, 10);
}

TEST(SO3BSplineTestSuite, evalD2) {
  SplineEvalDTester<SO3TestSpline, 2>::testFunc(10, 10);
}

TEST(SO3BSplineTestSuite, evalD3) {
  SplineEvalDTester<SO3TestSpline, 3>::testFunc(10, 10);
}

// TODO implement generic angular velocity tests
TEST(SO3BSplineTestSuite, evalAngularVelocityAndAcceleration) {
  SO3TestSpline spline;
  Eigen::Vector3d direction(asin(1) / 2, 0, 0);

  const int numPoints = 4 + splineOrder - 1;

  Eigen::MatrixXd interpolationPointsE = Eigen::MatrixXd::Zero(4, numPoints);
  Eigen::VectorXd timesE = Eigen::VectorXd::Zero(numPoints);

  for (int i = -splineOrder + 1; i < numPoints; i++) {
    SO3TestSpline::point_t p =
        spline.getManifold().expAtId(direction * (i + splineOrder - 1));
    spline.addControlVertex(i, p);
  }

  spline.init();
  assert(spline.getMinTime() == 0.0);

  Eigen::VectorXd accel = Eigen::VectorXd::Zero(3);

  const int numTimes = numPoints * 5;
  for (int i = 0; i < numTimes; i++) {
    double t =
        spline.getMinTime() + (spline.getMaxTime() - spline.getMinTime()) *
                                  (double)i / (numTimes - 1);
    SO3TestSpline::Evaluator<2> eval = spline.getEvaluatorAt<2>(t);

    if (splineOrder == 2) {
      sm::eigen::assertNear(eval.eval(),
                            spline.getManifold().expAtId(direction * t), 1E-9,
                            SM_SOURCE_FILE_POS);
      sm::eigen::assertNear(spline.getEvaluatorAt<0>(t).eval(),
                            spline.getManifold().expAtId(direction * t), 1E-9,
                            SM_SOURCE_FILE_POS);
    }

    sm::eigen::assertNear(eval.evalAngularVelocity(), direction, 1E-9,
                          SM_SOURCE_FILE_POS);
    sm::eigen::assertNear(eval.evalAngularAcceleration(), accel, 1E-9,
                          SM_SOURCE_FILE_POS);
  }
}

TEST(SO3BSplineTestSuite, SplineEvalRiDJacobianTesterD0) {
  SplineEvalRiDJacobianTester<SO3TestSpline, 0>::testFunc(10, 1);
}
TEST(SO3BSplineTestSuite, SplineEvalRiDJacobianTesterD1) {
  SplineEvalRiDJacobianTester<SO3TestSpline, 1>::testFunc(10, 1);
}
TEST(SO3BSplineTestSuite, SplineEvalRiDJacobianTesterD2) {
  SplineEvalRiDJacobianTester<SO3TestSpline, 2>::testFunc(10, 1);
}

// Check the Jacobian calculation.
TEST(SO3BSplineTestSuite, testBSplineJacobianD0) {
  BSplineJacobianTester<SO3TestSpline, 0>::testFunc(10, 1);
}
TEST(SO3BSplineTestSuite, testBSplineJacobianD1) {
  BSplineJacobianTester<SO3TestSpline, 1>::testFunc(10, 1);
}
TEST(SO3BSplineTestSuite, testBSplineJacobianD2) {
  BSplineJacobianTester<SO3TestSpline, 2>::testFunc(10, 1);
}

TEST(SO3BSplineTestSuite, testAngularVelocitiyJacobian) {
  AngularDerivativeJacobianTestser<SO3TestSpline, 1>::testFunc(10, 1);
}
TEST(SO3BSplineTestSuite, testAngularAccelerationJacobian) {
  AngularDerivativeJacobianTestser<SO3TestSpline, 2>::testFunc(10, 1);
}

TEST(SO3BSplineTestSuite, testDiffManifoldBSplineFitting) {
  double tolerance =
      0.3; // TODO improve : the unit quaternion fitting is quite bad. this huge
           // tolerance actually checks almost nothing apart from compilation
           // and running without exceptions.
  testDiffManifoldBSplineFitting<SO3TestSpline>(numberOfSegments, tolerance);
  testDiffManifoldBSplineFitting<SO3TestSpline>(numberOfSegments * 2,
                                                tolerance);
}

} // namespace bsplines
