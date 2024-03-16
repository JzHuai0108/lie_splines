#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SO3BSpline.hpp>

#include <bsplines/BSplineFitter.hpp>
#include <bsplines_vio/CsvReader.h>
#include <bsplines_vio/derivedLinePatterns.h>


typedef bsplines::NsecTimePolicy::duration_t spline_duration_t;
constexpr int MySplineOrder = 6;
typedef bsplines::EuclideanBSpline<MySplineOrder, 3, bsplines::NsecTimePolicy>::TYPE
    TestSpline;
typedef bsplines::SO3BSpline<MySplineOrder, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
typedef TestSpline::TimePolicy::time_t spline_time_t;

void saveResults(TestSplineSO3 &splineR, TestSpline &splineT, std::string save_name){
    std::ofstream outcsv1;
    outcsv1.open(save_name, std::ios::out);
    if (!outcsv1) {
      std::cout << "Failed to open: " << save_name << std::endl;
    }
    outcsv1 << std::fixed;
    int64_t ns = 1000000000;
    int64_t dt = ns * 0.01;
    time_t s = splineR.getMinTime();
    time_t e = splineR.getMaxTime();
    Eigen::Vector3d gW(0, 0, -9.81);
    for (; s < e; s += dt) {
      auto evaluatorR = splineR.template getEvaluatorAt<1>(s);
      auto evaluatorT = splineT.template getEvaluatorAt<2>(s);
      TestSplineSO3::point_t R = evaluatorR.eval();
      TestSplineSO3::tangent_vector_t w = evaluatorR.evalAngularVelocityLocal();
      TestSpline::point_t T = evaluatorT.eval();
      TestSpline::point_t aW = evaluatorT.evalD(2);
      Eigen::Map<const Eigen::Quaterniond> q(R.data());
      TestSpline::point_t a = q.conjugate() * (aW - gW);

      outcsv1 << s / ns  << "." << std::setw(9) << std::setfill('0') << s % ns << " ";
      outcsv1 << std::fixed << std::setprecision(8) << T[0] << " " << T[1] << " " << T[2] 
              << " " << std::setprecision(10) << R[0] << " " << R[1]
              << " " << R[2] << " " << R[3] << " " << w[0] << " " << w[1] << " " << w[2]
              << " " << a[0] << " " << a[1] << " " << a[2];
      outcsv1 << std::endl;
    }
    outcsv1.close();
}

void loadTraj(
    const std::string &traj_file,
    std::vector<spline_time_t> &vertextimes, 
    std::vector<TestSplineSO3::point_t, Eigen::aligned_allocator<TestSplineSO3::point_t>> &qlist,
    std::vector<TestSpline::point_t, Eigen::aligned_allocator<TestSpline::point_t>> &rlist) {
    std::ifstream in(traj_file);
    if (!in) {
        std::cout << "Failed to open: " << traj_file << std::endl;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        TestSplineSO3::point_t q;
        TestSpline::point_t r;
        std::string time;
        iss >> time >> r[0] >> r[1] >> r[2] >> q[0] >> q[1] >> q[2] >> q[3];
        std::string sec = time.substr(0, time.find('.'));
        std::string nsec = time.substr(time.find('.') + 1);
        spline_time_t t = std::stoll(sec) * 1000000000 + std::stoll(nsec);
        vertextimes.push_back(t);
        qlist.push_back(q);
        rlist.push_back(r);
    }
    in.close();
    // check by print the first and last row
    std::cout << "First row: " << vertextimes[0] << " " << qlist[0].transpose() << " " << rlist[0].transpose() << std::endl;
    std::cout << "Last row: " << vertextimes[vertextimes.size() - 1] << " " << qlist[qlist.size() - 1].transpose() << " " << rlist[rlist.size() - 1].transpose() << std::endl;
}

std::string dirname(std::string const & path)
{
  return path.substr(0, path.find_last_of("/\\") + 1);
}

void fitSE3Traj(double lambda) {
    std::string vertices_csv = "src/lie_splines/bsplines_ceres/test/data/euroc_calib_stereo/vertices.csv";
    std::vector<vio::MaplabVertexPattern,
                Eigen::aligned_allocator<vio::MaplabVertexPattern>>
        vertices;
    vio::loadCsvData(vertices_csv, vertices);

    std::vector<spline_time_t> vertextimes;
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>> qlist;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>> rlist;
    for (size_t i = 0; i < vertices.size(); i++) {
        vertextimes.push_back(vertices[i].time_ns);
        qlist.push_back(vertices[i].q_WS_.normalized().coeffs());
        rlist.push_back(vertices[i].p_WS_);
    }

    srand(47);
    hamilton::ensureCloseQuaternion(qlist);

    TestSplineSO3 splineR;
    TestSpline splineT;
    int poseKnotFrequency = 100;
    int numberOfSegments = int((vertextimes.back() - vertextimes[0]) * poseKnotFrequency * 1e-9);

    spline_duration_t spline_padding = 0;
    time_t min_time = vertextimes[0] - spline_padding;
    time_t max_time = vertextimes[vertextimes.size() - 1] + spline_padding;
    std::cout << "Initializing uniform B splines..." << std::endl;
    auto tic = std::chrono::high_resolution_clock::now();

    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR, min_time, max_time, vertextimes, qlist, numberOfSegments, lambda);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT, min_time, max_time, vertextimes, rlist, numberOfSegments, lambda);

    auto toc = std::chrono::high_resolution_clock::now();
    std::cout << "B spline initialization took "
                << std::chrono::duration_cast<std::chrono::milliseconds>(toc - tic).count() << " ms." << std::endl;
    std::cout<<"number of uniform segments:"<<numberOfSegments<<std::endl;
    std::string save_name;

    save_name = dirname(vertices_csv) + "traj.txt";
    std::string fn1 = save_name.substr(0, save_name.size() - 4) + "_1.txt";
    saveResults(splineR, splineT, fn1);
    std::cout << "Saved a pose spline to " << fn1 << std::endl;

    std::vector<spline_time_t> vertextimes1;
    std::vector<TestSplineSO3::point_t,
                Eigen::aligned_allocator<TestSplineSO3::point_t>> qlist1;
    std::vector<TestSpline::point_t,
                Eigen::aligned_allocator<TestSpline::point_t>> rlist1;
    loadTraj(fn1, vertextimes1, qlist1, rlist1);

    TestSplineSO3 splineR1;
    TestSpline splineT1;
    time_t min_time1 = vertextimes1[0] - spline_padding;
    time_t max_time1 = vertextimes1[vertextimes1.size() - 1] + spline_padding;
    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR1, min_time1, max_time1, vertextimes1, qlist1, numberOfSegments, lambda);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT1, min_time1, max_time1, vertextimes1, rlist1, numberOfSegments, lambda);

    std::string fn2 = save_name.substr(0, save_name.size() - 4) + "_2.txt";
    saveResults(splineR1, splineT1, fn2);
    std::cout << "Saved a pose spline to " << fn2 << std::endl;

}

int main(int argc, char **argv) {
    double lambda = 1e-5;
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <lambda = 1e-5>" << std::endl;
    } else {
        lambda = std::stod(argv[1]);
    }
    std::cout << "lambda: " << lambda << std::endl;
    fitSE3Traj(lambda);
    return 0;
}