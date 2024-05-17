#include <iostream>
#include <iomanip>

#include <bsplines/hamilton_quaternion.h>
#include <bsplines_ceres/PriorFactors.h>
#include <bsplines_ceres/RotationManifold.h>

#include <ceres/dynamic_autodiff_cost_function.h>

#include <ceres/manifold.h>
#include <ceres/problem.h>
#include <ceres/solver.h>


ceres::Solver::Summary optimize(ceres::Problem &problem) {
    ceres::Solver::Options options;
    options.gradient_tolerance = 0.01 * Sophus::Constants<double>::epsilon();
    options.function_tolerance = 0.01 * Sophus::Constants<double>::epsilon();
    options.linear_solver_type = ::ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = 200;
    options.num_threads = 1;

    // Solve
    ceres::Solver::Summary summary;
    Solve(options, &problem, &summary);
    std::cout << summary.FullReport() << std::endl;

    return summary;
}


template <int N>
void test_optimization_so3(
    const std::string& group_name, bool use_accel,
    std::map<std::string, std::pair<double, double>>& res_map, int validSegments) {
  using SO3SplinePriorT = bsplines::ceres::SO3SplinePrior<N, bsplines::NsecTimePolicy>;
  using SO3SplineLocalVelPriorT = bsplines::ceres::SO3SplineLocalVelocityPrior<N, bsplines::NsecTimePolicy>;
  using SO3SplineLocalAccelPriorT = bsplines::ceres::SO3SplineLocalAccelerationPrior<N, bsplines::NsecTimePolicy>;
  using SO3Spline = bsplines::SO3BSpline<N, bsplines::NsecTimePolicy>;
  using tangent_vector_t = typename SO3Spline::tangent_vector_t;

  int64_t dt = 2e9;

  int64_t pose_meas_t_ns = 8e9;
  int64_t deriv_meas_t_ns = 1e8;

  int num_pose_meas = 0;
  int num_deriv_meas = 0;

  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> gt_spline;
  int64_t minTime = validSegments * 1e9;
  int64_t maxTime = minTime + dt * validSegments;
  gt_spline.initRandomSpline(minTime, maxTime, validSegments, false, true);

  bsplines::SO3BSpline<N, bsplines::NsecTimePolicy> spline_new = gt_spline;

  int count = 0;
  for (auto iter = spline_new.getControlVertexBegin(); iter != spline_new.getControlVertexEnd();
        iter++, count++) {
    Eigen::Vector3d delta = Eigen::Vector3d::Random() / 3.1;
    Eigen::Matrix<double, 4, 1> dq = hamilton::axisAngle2quat(delta);
    Eigen::Matrix<double, 4, 1> noisy_q = hamilton::qplus(iter->getControlVertex(), dq);
    iter->setControlVertex(noisy_q);
  }

  ::ceres::Problem problem;
  ::ceres::Manifold *manifold = new bsplines::ceres::RotationManifold();
  // add state variables for the problem
  int blockcount = 0;
  for (auto iter = spline_new.getControlVertexBegin(); iter != spline_new.getControlVertexEnd();
        iter++) {
    problem.AddParameterBlock(iter->getControlData(), 4, manifold);
    blockcount++;
  }

  for (int64_t t_ns = minTime + pose_meas_t_ns / 2; t_ns < gt_spline.getMaxTime();
       t_ns += pose_meas_t_ns) {
    num_pose_meas++;
    // add value measurements for the spline.
    auto eval = gt_spline.template getEvaluatorAt<0>(t_ns);
    Eigen::Matrix<double, 4, 1> q = eval.eval();
    Eigen::Vector3d ori_sigmas = Eigen::Vector3d::Ones();
    SO3SplinePriorT *priorR = new SO3SplinePriorT(t_ns, q, ori_sigmas, spline_new);
    std::vector<double *> paramlist;
    std::pair<typename SO3Spline::SegmentConstIterator, typename SO3Spline::SegmentConstIterator> rangeR =
        spline_new.getRelevantControlVertexPointers(t_ns, paramlist);
    priorR->setControlVertexRange(rangeR);
    ceres::DynamicAutoDiffCostFunction<SO3SplinePriorT>* cost_function =
        new ceres::DynamicAutoDiffCostFunction<SO3SplinePriorT>(priorR);
    for (auto it = rangeR.first; it != rangeR.second; ++it) {
        cost_function->AddParameterBlock(SO3Spline::PointSize);
    }
    cost_function->SetNumResiduals(3);
    problem.AddResidualBlock(cost_function, NULL, paramlist);
  }

  for (int64_t t_ns = minTime + deriv_meas_t_ns / 2; t_ns < gt_spline.getMaxTime();
       t_ns += deriv_meas_t_ns) {
    num_deriv_meas++;
    if (use_accel) {
        // add accel measurements for the spline.
        auto eval = gt_spline.template getEvaluatorAt<2>(t_ns);
        tangent_vector_t meas = eval.evalAngularAccelerationLocal();
        tangent_vector_t sigmas = tangent_vector_t::Ones();
        SO3SplineLocalAccelPriorT *priorR = new SO3SplineLocalAccelPriorT(t_ns, meas, sigmas, spline_new);
        std::vector<double *> paramlist;
        std::pair<typename SO3Spline::SegmentConstIterator, typename SO3Spline::SegmentConstIterator> rangeR =
            spline_new.getRelevantControlVertexPointers(t_ns, paramlist);
        priorR->setControlVertexRange(rangeR);
        ceres::DynamicAutoDiffCostFunction<SO3SplineLocalAccelPriorT>* cost_function =
            new ceres::DynamicAutoDiffCostFunction<SO3SplineLocalAccelPriorT>(priorR);
        for (auto it = rangeR.first; it != rangeR.second; ++it) {
            cost_function->AddParameterBlock(SO3Spline::PointSize);
        }
        cost_function->SetNumResiduals(3);
        problem.AddResidualBlock(cost_function, NULL, paramlist);
    } else {
      // add velocity measurements for the spline.
      auto eval = gt_spline.template getEvaluatorAt<1>(t_ns);
        tangent_vector_t meas = eval.evalAngularVelocityLocal();
        tangent_vector_t sigmas = tangent_vector_t::Ones();
        SO3SplineLocalVelPriorT *priorR = new SO3SplineLocalVelPriorT(t_ns, meas, sigmas, spline_new);
        std::vector<double *> paramlist;
        std::pair<typename SO3Spline::SegmentConstIterator, typename SO3Spline::SegmentConstIterator> rangeR =
            spline_new.getRelevantControlVertexPointers(t_ns, paramlist);
        priorR->setControlVertexRange(rangeR);
        ceres::DynamicAutoDiffCostFunction<SO3SplineLocalVelPriorT>* cost_function =
            new ceres::DynamicAutoDiffCostFunction<SO3SplineLocalVelPriorT>(priorR);
        for (auto it = rangeR.first; it != rangeR.second; ++it) {
            cost_function->AddParameterBlock(SO3Spline::PointSize);
        }
        cost_function->SetNumResiduals(3);
        problem.AddResidualBlock(cost_function, NULL, paramlist);
    }
  }

  std::cout << "===============================================" << std::endl;
  std::cout << "Optimizing " << group_name << " splines of order " << N << " of blocks " << blockcount
            << " with " << num_pose_meas << " value measurements and "
            << num_deriv_meas << " "
            << (use_accel ? "acceleration" : "velocity") << " measurements"
            << std::endl;

  auto summary_new = optimize(problem);

  res_map[group_name + " order " + std::to_string(N) +
          (use_accel ? " acc" : " vel")] =
      std::make_pair(summary_new.total_time_in_seconds,
                     0);

  std::cout << "===============================================" << std::endl;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <num_segments>" << std::endl;
    return 1;
  }
  int num_segments = std::stoi(argv[1]);
  std::map<std::string, std::pair<double, double>> results;
  test_optimization_so3<4>("SO3", false, results, num_segments);
  test_optimization_so3<4>("SO3", true, results, num_segments);

  test_optimization_so3<5>("SO3", false, results, num_segments);
  test_optimization_so3<5>("SO3", true, results, num_segments);

  test_optimization_so3<6>("SO3", false, results, num_segments);
  test_optimization_so3<6>("SO3", true, results, num_segments);

  std::cout << "Overall Summary" << std::endl;

  for (auto kv : results) {
    std::cout << kv.first << ": " << std::fixed << std::setprecision(3)
              << kv.second.first << "s. " << kv.second.second << "s. "
              << kv.second.second / kv.second.first << "x" << std::endl;
  }

  return 0;
}

