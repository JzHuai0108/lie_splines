#include <bsplines/BSplineFitter.hpp>
#include <bsplines_ceres/ImuFactors.hpp>
#include <gtest/gtest.h>
#include <sm/eigen/NumericalDiff.hpp>
#include <sm/eigen/gtest.hpp>

TEST(SplineTest,IMUAccAndGyro){
    //read data file and initiate  bsplines R and T
    typedef bsplines::EuclideanBSpline<4,3,bsplines::NsecTimePolicy>::TYPE
            TestSpline;
    typedef bsplines::SO3BSpline<4, bsplines::NsecTimePolicy>::TYPE TestSplineSO3;
    typedef TestSpline::TimePolicy::time_t spline_time_t;
    TestSplineSO3 splineR;
    TestSpline splineT;
    std::string datapath = "aslam_splines/bsplines_ceres/test/data/traj_GT_1127.txt";
    std::ifstream infile(datapath);
    if(!infile){
        std::cout<<"there is not a file!"<<std::endl;
    }
    std::string line;
    std::getline(infile,line);
    std::vector<spline_time_t> times;
    std::vector<TestSplineSO3::point_t,
            Eigen::aligned_allocator<TestSplineSO3::point_t>>
            Rdata;
    std::vector<TestSpline::point_t,
            Eigen::aligned_allocator<TestSpline::point_t>>
            Tdata;
    while(std::getline(infile,line)){
        std::stringstream ss(line);
        //stringstream 默认按照空格分割字符串
        TestSplineSO3::point_t tempR;
        TestSpline::point_t tempT;
        double time;
        spline_time_t tempt;
        ss >> time >> tempT[0] >> tempT[1] >> tempT[2] >> tempR[0] >> tempR[1] >> tempR[2] >> tempR[3];
        tempt = time * 1e9;
        times.emplace_back(tempt);
        Rdata.emplace_back(tempR.normalized());
        Tdata.emplace_back(tempT);
    }
    std::cout<<"data load done!"<<std::endl;
    Eigen::Vector3d gw(0, 0, -9.8);
    {
    std::ofstream out;
    std::string pathfile = "IMU_Acc_Gyro_numeric.txt";
    out.open(pathfile, std::ios::out);
    if(!out){
        std::cout<<"file open error!"<<std::endl;
    }
    std::cout<<"Saving results ... "<<std::endl;
    out<< std::fixed;
    out << "#" << "timestamp(ns)"<<" "<<"ax"<<" "<<"ay"<<" "<<"az"<<" "<<"wx"<<" "<<"wy"<<" "<<"wz"<<std::endl;

    int i = 1;
    time_t start = times[0];

    for (; i < Rdata.size() - 1; ++i) {
        time_t t = times[i];
        Eigen::Vector3d g = hamilton::quat2AxisAngle(hamilton::qplus(hamilton::quatInv(Rdata[i-1]), Rdata[i]));
        g /= ((times[i] - times[i-1]) * 1e-9);
        Eigen::Vector3d aw = (Tdata[i + 1] + Tdata[i-1] - 2 * Tdata[i]) / (((times[i] - times[i-1]) * 1e-9) * ((times[i] - times[i-1]) * 1e-9));
        aw -= gw;
        Eigen::Vector3d a = hamilton::quatRotate(hamilton::quatInv(Rdata[i]), aw);

        out << t <<" "<< a[0] << " " << a[1] << " " << a[2] << " ";
        out << g[0] << " " <<g[1] << " " << g[2] << std::endl;
    }
    out.close();
    }

    //Eigen::Vector4d dR = hamilton::qplus(hamilton::quatInv(Rdata[0]),Rdata[1]);
    //dR.normalize();
    //Eigen::Vector3d omega = hamilton::quat2AxisAngle(dR) * 24;
    //std::cout << "omega:" << omega.transpose() << std::endl;
    int KnotFrequency = 10;
    int numberOfSegments = int((times[times.size()-1]-times[0])* KnotFrequency  * 1e-9);
    time_t buffer = 3/10 * 1e9;
    time_t min_time = times[0] - buffer;
    time_t max_time = times[times.size()-1] + buffer;
    // bsplines::BSplineFitter<TestSplineSO3>::initUniformSplineWithInterpolation(
    //     splineR, min_time, max_time, times, Rdata, numberOfSegments);
    // bsplines::BSplineFitter<TestSpline>::initUniformSplineWithInterpolation(
    //     splineT, min_time, max_time, times, Tdata, numberOfSegments);

    bsplines::BSplineFitter<TestSplineSO3>::initUniformSpline(
        splineR, min_time, max_time, times, Rdata, numberOfSegments, 0.1,bsplines::FittingBackend::DENSE);
    bsplines::BSplineFitter<TestSpline>::initUniformSpline(
        splineT, min_time, max_time, times, Tdata, numberOfSegments, 0.1,bsplines::FittingBackend::DENSE);
    //calculate accleration and Angular Velocity
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> accs;
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> gyros;
    time_t start = times[0];
    time_t end = times[times.size()-1];
    int frequency = 100;
    time_t delta_t = 1e9 / frequency;
    time_t cur = start;
    while(cur <= end){
        auto evaluatorR = splineR.template getEvaluatorAt<2>(cur);
        auto evaluatorT = splineT.template getEvaluatorAt<2>(cur);
        TestSpline::point_t a_w = evaluatorT.evalD(2); // a_w = R_wb * a_imu + gw;
        a_w -= gw;
        TestSpline::point_t w = evaluatorR.evalAngularVelocityLocal();
        TestSplineSO3::point_t q_wb = evaluatorR.eval();
        accs.emplace_back(hamilton::quatRotate(hamilton::quatInv(q_wb), a_w));
        gyros.emplace_back(w);
        cur += delta_t;
    }

    //Save the result
    std::ofstream out;
    std::string pathfile = "IMU_Acc_Gyro_fit.txt";
    out.open(pathfile, std::ios::out);
    if(!out){
        std::cout<<"file open error!"<<std::endl;
    }
    std::cout<<"Saving results ... "<<std::endl;
    out<< std::fixed;
    out << "#" << "timestamp(ns)"<<" "<<"ax"<<" "<<"ay"<<" "<<"az"<<" "<<"wx"<<" "<<"wy"<<" "<<"wz"<<std::endl;
    cur = start;
    int index = 0;
    while(cur <= end){
        time_t t = cur;
        out << t <<" "<< accs[index][0] << " " << accs[index][1] << " " << accs[index][2] << " ";
        out << gyros[index][0] << " " <<gyros[index][1] << " " << gyros[index][2] << std::endl;
        index++;
        cur += delta_t;
    }
    out.close();
}
