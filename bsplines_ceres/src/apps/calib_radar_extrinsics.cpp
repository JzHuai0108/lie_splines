
/**
 * given a pose sequence obtained by e.g. lidar or camera SLAM method, and 
 * an ego velocity sequence obtained by the radar, we can calibrate the 
 * spatiotemporal parameters between the two sensors.
 * In the following, we will use B to denote the lidar frame, R to denote the radar frame,
 * and W to denote the world frame realized by the lidar SLAM method.
 */

#include <fstream>
#include <iomanip>
#include <iostream>

#include <ceres/dynamic_cost_function.h>
#include <ceres/dynamic_autodiff_cost_function.h>
#include <ceres/manifold.h>
#include <ceres/loss_function.h>
#include <ceres/problem.h>
#include <ceres/solver.h>

#include <bsplines/BSplineFitter.hpp>
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#include <bsplines/SO3BSpline.hpp>

#include <bsplines_ceres/PriorFactors.h>
#include <bsplines_ceres/RadarFactors.h>
#include <bsplines_ceres/RotationManifold.h>


Eigen::Vector3d rotm2eul(Eigen::Matrix3d &R)
{ 
    double roll = atan2(R(2,1), R(2,2));
    double pitch = asin(-R(2,0));
    double yaw = atan2(R(1,0), R(0,0));
    return Eigen::Vector3d(roll, pitch, yaw);
}

Eigen::Matrix3d eul2rotm(const Eigen::Vector3d &eul) {
    double cr, sr, cp, sp, ch, sh;
    cr = cos(eul(0)); sr = sin(eul(0)); // roll
    cp = cos(eul(1)); sp = sin(eul(1)); // pitch
    ch = cos(eul(2)); sh = sin(eul(2)); // yaw
    Eigen::Matrix3d R;
    R << cp*ch, (sp*sr*ch)-(cr*sh), (cr*sp*ch)+(sh*sr),
         cp*sh, (sr*sp*sh)+(cr*ch), (cr*sp*sh)-(sr*ch),
         -sp, sr*cp, cr*cp;
    return R;
}

void testRotm2Eul() {
    Eigen::Matrix3d R;
    R << 0.994829447880333,       0.0523359562429438,       -0.0870362988312832,
       -0.0521368021287822,         0.998629534754574,       0.00456137913876271,
        0.0871557427476582,                         0,         0.996194698091746;
    Eigen::Vector3d eul = rotm2eul(R);
    Eigen::Matrix3d R2 = eul2rotm(eul);
    std::cout << "rpy: " << eul.transpose() * 180 / M_PI << std::endl;
    std::cout << "R2: " << R2 << std::endl;
    assert((R - R2).norm() < 1e-8);
}

static constexpr int MySplineOrder = 5;
typedef bsplines::SO3BSpline<MySplineOrder, bsplines::NsecTimePolicy>::TYPE SO3Spline;
typedef bsplines::EuclideanBSpline<MySplineOrder, 3, bsplines::NsecTimePolicy>::TYPE R3Spline;
typedef SO3Spline::TimePolicy::time_t time_t;
typedef SO3Spline::TimePolicy::duration_t duration_t;
using EgoVelocityT = bsplines::ceres::EgoVelocityFactor<SO3Spline::SplineOrder, SO3Spline::TimePolicy>;
using R3SplinePriorT = bsplines::ceres::RnSplinePrior<MySplineOrder, 3, bsplines::NsecTimePolicy, R3Spline::scalar_t>;
using SO3SplinePriorT = bsplines::ceres::SO3SplinePrior<MySplineOrder, bsplines::NsecTimePolicy>;
using SO3PriorT = bsplines::ceres::SO3Prior;
using R3PriorT = bsplines::ceres::EuclideanPrior<3, R3Spline::scalar_t>;

typedef std::map<time_t, Eigen::Matrix<double, 7, 1>, std::less<time_t>, 
    Eigen::aligned_allocator<std::pair<const time_t, Eigen::Matrix<double, 7, 1>>>> PoseDataMap;

typedef std::map<time_t, Eigen::Matrix<double, 6, 1>, std::less<time_t>, 
    Eigen::aligned_allocator<std::pair<const time_t, Eigen::Matrix<double, 6, 1>>>> VelocityDataMap;
static constexpr int64_t kSecToNanosec = bsplines::NsecTimePolicy::getOne();

struct PoseData {
    PoseData() {}

    PoseData(const time_t& time, const Eigen::Matrix<double, 7, 1>& pose)
        : time_(time), pose_(pose) {}

    std::ostream &operator<<(std::ostream &os) const {
        os << time_ << " " << pose_.transpose();
        return os;
    }

    time_t time_;
    Eigen::Matrix<double, 7, 1> pose_;
};

void parsePoseLine(const std::string &s, PoseData &data) {
    std::istringstream iss(s);
    std::string t;
    double x, y, z, qx, qy, qz, qw;
    iss >> t >> x >> y >> z >> qx >> qy >> qz >> qw;
    // parse the time string from a double of 9 digits to two uint32_t
    std::string::size_type pos = t.find_first_of('.');
    uint32_t sec = std::stoul(t.substr(0, pos));
    std::string decimal = t.substr(pos + 1);
    if (decimal.size() < 9) {
        decimal.append(9 - decimal.size(), '0');
    } else if (decimal.size() > 9) {
        decimal = decimal.substr(0, 9);
    }
    uint32_t nsec = std::stoul(decimal);
    time_t time = time_t(sec) * kSecToNanosec + nsec;
    data.time_ = time;
    data.pose_ << x, y, z, qx, qy, qz, qw;
}

size_t loadPoseData(const std::string& poseFile, PoseDataMap& poses) {
    std::ifstream ifs(poseFile);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open file: " << poseFile << std::endl;
        return 0;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line[0] == '#') {
            continue;
        }
        PoseData data;
        parsePoseLine(line, data);
        poses.emplace(data.time_, data.pose_);
    }
    return poses.size();
}

size_t cullEndFunc(PoseDataMap& poses, double cullEndSecs) {
    if (cullEndSecs <= 0) {
        return poses.size();
    }
    time_t cullEnd = poses.rbegin()->first - cullEndSecs * kSecToNanosec;
    auto it = poses.lower_bound(cullEnd);
    if (it != poses.end()) {
        std::cout << "Culling " << std::distance(it, poses.end()) << " poses after " 
                  << cullEnd / kSecToNanosec << "." << std::setw(9) << std::setfill('0')
                  << cullEnd % kSecToNanosec << " out of " << poses.size() << std::endl;
        poses.erase(it, poses.end());
    }

    return poses.size();
}

struct EgoVelocityData
{
    EgoVelocityData() {}

    EgoVelocityData(const time_t& time, const Eigen::Matrix<double, 3, 1>& velocity,
                    const Eigen::Matrix<double, 3, 1>& sigmas)
        : time_(time), velocity_(velocity), sigmas_(sigmas) {}

    std::ostream &operator<<(std::ostream &os) const {
        os << time_ << " " << velocity_.transpose() << " " << sigmas_.transpose();
        return os;
    }

    time_t time_;
    Eigen::Matrix<double, 3, 1> velocity_;
    Eigen::Matrix<double, 3, 1> sigmas_;
};


void parseVelocityLine(const std::string &s, EgoVelocityData &data) {
    std::istringstream iss(s);
    std::string t;
    double vx, vy, vz, sigma_vx, sigma_vy, sigma_vz;
    iss >> t >> vx >> vy >> vz >> sigma_vx >> sigma_vy >> sigma_vz;
    // parse the time string from a double of 9 digits to two uint32_t
    std::string::size_type pos = t.find_first_of('.');
    uint32_t sec = std::stoul(t.substr(0, pos));
    std::string decimal = t.substr(pos + 1);
    if (decimal.size() < 9) {
        decimal.append(9 - decimal.size(), '0');
    } else if (decimal.size() > 9) {
        decimal = decimal.substr(0, 9);
    }
    uint32_t nsec = std::stoul(decimal);
    time_t time = time_t(sec) * kSecToNanosec + nsec;
    data.time_ = time;
    data.velocity_ = Eigen::Matrix<double, 3, 1>(vx, vy, vz);
    data.sigmas_ = Eigen::Matrix<double, 3, 1>(sigma_vx, sigma_vy, sigma_vz);
}

size_t loadEgoVelocityData(const std::string& velocityFile, VelocityDataMap& velocities) {
    std::ifstream ifs(velocityFile);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open file: " << velocityFile << std::endl;
        return 0;
    }

    std::string line;
    while (std::getline(ifs, line)) {
        if (line[0] == '#') {
            continue;
        }
        EgoVelocityData data;
        parseVelocityLine(line, data);
        Eigen::Matrix<double, 6, 1> v;
        v << data.velocity_, data.sigmas_;
        velocities.emplace(data.time_, v);
    }
    return velocities.size();
}

size_t removeStaticStart(VelocityDataMap& velocities, int check_winsize) {
    // we will decide the platform moved when the check_winsize consecutive velocities are not zero.
    auto it = velocities.begin();
    std::vector<bool> status_window(check_winsize, false); // false for static, true for moving.
    while (it != velocities.end()) {
        auto it2 = it;
        for (int i = 0; i < check_winsize; ++i) {
            if (it2 == velocities.end()) {
                break;
            }
            Eigen::Matrix<double, 3, 1> v = it2->second.head<3>();
            if (v.norm() == 0.0) {
                status_window[i] = false;
            } else {
                status_window[i] = true;
            }
            ++it2;
        }
        if (std::all_of(status_window.begin(), status_window.end(), [](bool b) { return b; })) {
            break;
        }
        ++it;
    }
    if (it != velocities.begin()) {
        std::cout << "Removing " << std::distance(velocities.begin(), it) 
                << " static velocity data out of " << velocities.size() << std::endl;
        velocities.erase(velocities.begin(), it);
    }
    return velocities.size();
}

bool loadInitialCalibParams(const std::string& iniCalibFile, Eigen::Quaterniond& q_BR_ini,
                            Eigen::Matrix<double, 3, 1>& p_BR_ini, double& sensorDelayIni) {
    std::ifstream ifs(iniCalibFile);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open file: " << iniCalibFile << std::endl;
        return false;
    }

    double x, y, z, qx, qy, qz, qw, sensor_delay;
    ifs >> x >> y >> z >> qx >> qy >> qz >> qw >> sensor_delay;
    q_BR_ini = Eigen::Quaterniond(qw, qx, qy, qz);
    p_BR_ini = Eigen::Matrix<double, 3, 1>(x, y, z);
    sensorDelayIni = sensor_delay;
    return true;
}

void ensureCloseQuaternion(PoseDataMap& poses) {
    for (auto prev = poses.begin(), it = std::next(poses.begin()); it != poses.end(); ++it, ++prev) {
        Eigen::Quaterniond q(it->second(6), it->second(3), it->second(4), it->second(5));
        Eigen::Quaterniond qprev(prev->second(6), prev->second(3), prev->second(4), prev->second(5));
        if ((q.coeffs() - qprev.coeffs()).squaredNorm() > (q.coeffs() + qprev.coeffs()).squaredNorm()) {
            it->second(3) = -it->second(3);
            it->second(4) = -it->second(4);
            it->second(5) = -it->second(5);
            it->second(6) = -it->second(6);
        }
    }
}

void filter1DSignal(const std::vector<std::pair<time_t, double>>& timedpoints, 
        std::vector<time_t> &toremove, 
        duration_t window, double sigmaratio) {
    // compute the median and std in sliding windows of duration window.
    std::vector<double> pointsinwin;
    pointsinwin.reserve(30);
    toremove.clear();
    toremove.reserve(timedpoints.size()/2);
    for (size_t i = 0; i < timedpoints.size(); ++i) {
        pointsinwin.clear();
        for (size_t j = i; j < timedpoints.size() && timedpoints[j].first - timedpoints[i].first < window; ++j) {
            pointsinwin.push_back(timedpoints[j].second);
        }
        if (pointsinwin.size() < 3) {
            continue;
        }
        double centerval = pointsinwin[pointsinwin.size() / 2];

        std::nth_element(pointsinwin.begin(), pointsinwin.begin() + pointsinwin.size() / 2, pointsinwin.end());
        double median = pointsinwin[pointsinwin.size() / 2];
        double std = 0;
        for (auto p : pointsinwin) {
            std += (p - median) * (p - median);
        }
        std = std::sqrt(std / pointsinwin.size());
        if (std::fabs(centerval - median) > sigmaratio * std) {
            size_t idx = i + pointsinwin.size() / 2;
            toremove.push_back(timedpoints[idx].first);
        }
    }
}

void filterVelocityOutliers(VelocityDataMap &data, duration_t window, double sigmaratio) {
    std::vector<std::pair<time_t, double>> timedpoints;
    timedpoints.reserve(data.size());
    for (auto it = data.begin(); it != data.end(); ++it) {
        timedpoints.emplace_back(it->first, it->second.head<3>().norm());
    }
    std::vector<time_t> toremove;
    filter1DSignal(timedpoints, toremove, window, sigmaratio);
    std::cout << "Removing " << toremove.size() << " velocity outliers." << std::endl;
    int i = 0;
    for (auto t : toremove) {
        uint32_t sec = t / kSecToNanosec;
        uint32_t nsec = t % kSecToNanosec;
        std::cout << i << ": " << sec << "." << std::setw(9) << std::setfill('0') << nsec << std::endl;
        data.erase(t);
        ++i;
    }
}

void filterPoseOutliers(PoseDataMap &poses, duration_t window, double sigmaratio) {
    std::vector<std::pair<time_t, double>> timedpoints;
    timedpoints.reserve(poses.size());
    for (auto it = poses.begin(); it != poses.end(); ++it) {
        timedpoints.emplace_back(it->first, it->second.head<3>().norm());
    }
    std::vector<time_t> toremove;
    filter1DSignal(timedpoints, toremove, window, sigmaratio);
    std::cout << "Removing " << toremove.size() << " position outliers." << std::endl;
    int i = 0;
    for (auto t : toremove) {
        uint32_t sec = t / kSecToNanosec;
        uint32_t nsec = t % kSecToNanosec;
        std::cout << i << ": " << sec << "." << std::setw(9) << std::setfill('0') << nsec << std::endl;
        poses.erase(t);
        ++i;
    }

    // orientation
    timedpoints.clear();
    toremove.clear();
    for (auto it = poses.begin(); it != poses.end(); ++it) {
        Eigen::Quaterniond q(it->second(6), it->second(3), it->second(4), it->second(5));
        timedpoints.emplace_back(it->first, q.angularDistance(Eigen::Quaterniond::Identity()));
    }
    filter1DSignal(timedpoints, toremove, window, sigmaratio);
    std::cout << "Removing " << toremove.size() << " orientation outliers." << std::endl;
    i = 0;
    for (auto t : toremove) {
        uint32_t sec = t / kSecToNanosec;
        uint32_t nsec = t % kSecToNanosec;
        std::cout << i << ": " << sec << "." << std::setw(9) << std::setfill('0') << nsec << std::endl;
        poses.erase(t);
        ++i;
    }
}

class RadarExtrinsicOptimizer {
public:
    RadarExtrinsicOptimizer() {}

    bool initialize(const std::string& poseFile, const std::string& velocityFile, 
            const std::string& iniCalibFile, double startTime, double duration, double cullEndSecs) {
        size_t numPoses = loadPoseData(poseFile, poses_);
        if (numPoses == 0) {
            return false;
        }
        ensureCloseQuaternion(poses_);
        cullEndFunc(poses_, cullEndSecs);

        size_t numVels = loadEgoVelocityData(velocityFile, egoVelocities_);
        if (numVels == 0) {
            return false;
        }
        int check_winsize = 10;
        removeStaticStart(egoVelocities_, check_winsize);

        clampPoseAndVelocity(startTime, duration);
        bool calibOk = loadInitialCalibParams(iniCalibFile, q_BR_ini_, p_BR_ini_, sensorDelayIni_);
        rotationManifold_ = new bsplines::ceres::RotationManifold();
        velocityLoss_ = new ::ceres::HuberLoss(1.0);
        ori_sigmas_ = Eigen::Vector3d::Ones() * 3 * M_PI / 180;
        pos_sigmas_ = Eigen::Vector3d::Ones() * 0.05;

        prior_ori_sigmas_ = Eigen::Vector3d::Ones() * 10 * M_PI / 180;
        prior_pos_sigmas_ = Eigen::Vector3d::Ones() * 0.1;
        return calibOk;
    }

    ~RadarExtrinsicOptimizer() {
    }

    void filterOutliers() {
        filterVelocityOutliers(egoVelocities_, 1.0, 3.0);
        filterPoseOutliers(poses_, 1.0, 3.0);
    }

    void buildProblem() {
        initializeSplines(poses_, so3spline_, r3spline_);

        addSplineVariables(problem_, so3spline_, rotationManifold_, r3spline_, false);

        addBodyPoseContraints();

        addPriorRelativePoseFactor();

        addEgoVelocityConstraints();
    }

    void solveProblem() {
        std::cout << "Solving the bspline opt problem..." << std::endl;
        ceres::Solver::Options options;
        options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
        options.max_num_iterations = 50;
        options.num_threads = 2;
        ceres::Solver::Summary summary;
        Solve(options, &problem_, &summary);
        std::cout << summary.FullReport() << std::endl;
    }

    void saveResults(const std::string &calibfile, const std::string &trajfile) const {
        std::ofstream ofs(calibfile);
        if (!ofs.is_open()) {
            std::cerr << "Failed to open calib file: " << calibfile << std::endl;
            return;
        }

        ofs << "q_BR_est: " << std::fixed << std::setprecision(9) << q_BR_est_.transpose() << std::endl;
        Eigen::Map<const Eigen::Quaterniond> q(q_BR_est_.data());
        Eigen::Matrix3d R = q.toRotationMatrix();
        ofs << "eulRPY(deg): " << rotm2eul(R).transpose() * 180 / M_PI << std::endl;
        ofs << "p_BR_est: " << std::setprecision(6) << p_BR_est_.transpose() << std::endl;
        ofs << "radar sensor_delay_est: " << sensorDelayEst_ << std::endl;

        ofs << "q_BR_ini: " << q_BR_ini_.coeffs().transpose() << std::endl;
        Eigen::Matrix3d Rini = q_BR_ini_.toRotationMatrix();
        ofs << "eulRPY_ini(deg): " << rotm2eul(Rini).transpose() * 180 / M_PI << std::endl;
        ofs << "p_BR_ini: " << std::setprecision(6) << p_BR_ini_.transpose() << std::endl;
        ofs << "radar sensor_delay_ini: " << sensorDelayIni_ << std::endl;

        ofs << "ori_sigmas: " << std::setprecision(6) << ori_sigmas_.transpose() << std::endl;
        ofs << "pos_sigmas: " << pos_sigmas_.transpose() << std::endl;
        ofs << "prior_ori_sigmas: " << prior_ori_sigmas_.transpose() << std::endl;
        ofs << "prior_pos_sigmas: " << prior_pos_sigmas_.transpose() << std::endl;
        ofs.close();

        ofs.open(trajfile);
        if (!ofs.is_open()) {
            std::cerr << "Failed to open traj file: " << trajfile << std::endl;
            return;
        }
        auto itT = r3spline_.getControlVertexBegin();
        for (auto itR = so3spline_.getControlVertexBegin();
            itR != so3spline_.getControlVertexEnd();
            ++itR, ++itT) {
            ofs << std::fixed << std::setprecision(9);
            uint32_t sec = itR->getTime() / kSecToNanosec;
            uint32_t nsec = itR->getTime() % kSecToNanosec;

            ofs << sec << "." << std::setw(9) << std::setfill('0') << nsec
                << " " << std::fixed << std::setprecision(6) << itT->getControlVertex().transpose()
                << " " << std::setprecision(9) << itR->getControlVertex().transpose() << std::endl;
        }
        ofs.close();
    }

private:
    void clampPoseAndVelocity(double startTime, double duration) {
        time_t min_time = std::max(poses_.begin()->first, egoVelocities_.begin()->first);
        time_t max_time = std::min(poses_.rbegin()->first, egoVelocities_.rbegin()->first);
        if (startTime > 0) {
            min_time = std::max(min_time, time_t(startTime * kSecToNanosec));
        }
        if (duration > 0) {
            max_time = std::min(max_time, min_time + duration_t(duration * kSecToNanosec));
        }
        minvalidtime_ = min_time;
        maxvalidtime_ = max_time;
        std::cout << "Min valid time " << minvalidtime_ / kSecToNanosec << "." 
                  << std::setw(9) << std::setfill('0') << minvalidtime_ % kSecToNanosec << ", ";
        std::cout << "Max valid time " << maxvalidtime_ / kSecToNanosec << "."
                  << std::setw(9) << std::setfill('0') << maxvalidtime_ % kSecToNanosec << std::endl;
        for (auto it = poses_.begin(); it != poses_.end();) {
            if (it->first < min_time || it->first >= max_time) {
                it = poses_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = egoVelocities_.begin(); it != egoVelocities_.end();) {
            if (it->first < min_time || it->first >= max_time) {
                it = egoVelocities_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void initializeSplines(const PoseDataMap &poses,
                           SO3Spline& splineR, R3Spline& splineT) const {
        std::cout << "Initializing uniform B splines..." << std::endl;
        const double lambda = 0.01;
        int numberOfSegments = knotFrequency_ * (maxvalidtime_ - minvalidtime_) / SO3Spline::TimePolicy::getOne();
        std::vector<time_t> times;
        std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>> rlist;
        std::vector<Eigen::Matrix<double, 4, 1>, Eigen::aligned_allocator<Eigen::Matrix<double, 4, 1>>> qlist;
        times.reserve(poses.size());
        rlist.reserve(poses.size());
        qlist.reserve(poses.size());
        for (auto it = poses.begin(); it != poses.end(); ++it) {
            times.push_back(it->first);
            auto &pose = it->second;
            rlist.emplace_back(pose(0), pose(1), pose(2));
            qlist.emplace_back(pose(3), pose(4), pose(5), pose(6));
        }
        if (0) {
            std::vector<time_t> starttoendValidKnots;
            starttoendValidKnots.reserve(numberOfSegments + 1);
            duration_t dt = SO3Spline::TimePolicy::getOne() / knotFrequency_;
            for (time_t s = minvalidtime_; s <= maxvalidtime_ - dt; s += dt) {
                starttoendValidKnots.push_back(s);
            }
            starttoendValidKnots.push_back(maxvalidtime_);

            bsplines::DeltaFreeKnotGenerator<SO3Spline::TimePolicy> knotGeneratorR(MySplineOrder, starttoendValidKnots);
            bsplines::BSplineFitter<SO3Spline>::initSplineWithInterpolation(
                splineR, knotGeneratorR, times, qlist);
            bsplines::DeltaFreeKnotGenerator<R3Spline::TimePolicy> knotGeneratorT(MySplineOrder, starttoendValidKnots);
            bsplines::BSplineFitter<R3Spline>::initSplineWithInterpolation(
                splineT, knotGeneratorT, times, rlist);
        } else {
            bsplines::BSplineFitter<SO3Spline>::initUniformSpline(
                splineR, minvalidtime_, maxvalidtime_, times, qlist, numberOfSegments, lambda);
            bsplines::BSplineFitter<R3Spline>::initUniformSpline(
                splineT, minvalidtime_, maxvalidtime_, times, rlist, numberOfSegments, lambda);
        }
    }

    void addSplineVariables(ceres::Problem &problem, SO3Spline &splineR, ceres::Manifold *rotmanifold,
                            R3Spline &splineT, bool fixed) {
        int count = 0;
        for (auto iter = splineR.getControlVertexBegin(); iter != splineR.getControlVertexEnd();
            iter++, count++) {
            problem.AddParameterBlock(iter->getControlData(), 4, rotmanifold);
            if (fixed)
                problem.SetParameterBlockConstant(iter->getControlData());
        }
        for (auto iter = splineT.getControlVertexBegin(); iter != splineT.getControlVertexEnd();
            iter++, count++) {
            problem.AddParameterBlock(iter->getControlData(), 3);
            if (fixed)
                problem.SetParameterBlockConstant(iter->getControlData());
        }

        q_BR_est_ = q_BR_ini_.coeffs();
        p_BR_est_ = p_BR_ini_;
        sensorDelayEst_ = sensorDelayIni_;
        problem_.AddParameterBlock(q_BR_est_.data(), 4);
        problem_.AddParameterBlock(p_BR_est_.data(), 3);
        problem_.AddParameterBlock(&sensorDelayEst_, 1);
    }

    void addBodyPoseContraints() {
        for (auto it = poses_.begin(); it != poses_.end(); ++it) {
            auto time = it->first;
            auto pose = it->second;

            SO3SplinePriorT *priorR = new SO3SplinePriorT(time, pose.tail<4>(), ori_sigmas_, so3spline_);
            std::vector<double *> paramlist;
            std::pair<SO3Spline::SegmentConstIterator, SO3Spline::SegmentConstIterator> rangeR =
                so3spline_.getRelevantControlVertexPointers(time, paramlist);
            priorR->setControlVertexRange(rangeR);
            ceres::DynamicAutoDiffCostFunction<SO3SplinePriorT>* cost_function =
                new ceres::DynamicAutoDiffCostFunction<SO3SplinePriorT>(priorR);
            for (auto it = rangeR.first; it != rangeR.second; ++it) {
                cost_function->AddParameterBlock(SO3Spline::PointSize);
            }
            cost_function->SetNumResiduals(3);
            problem_.AddResidualBlock(cost_function, NULL, paramlist);
    
            R3SplinePriorT *priorT = new R3SplinePriorT(time, pose.head<3>(), pos_sigmas_, r3spline_);
            std::vector<double *> posparamlist;
            std::pair<R3Spline::SegmentConstIterator, R3Spline::SegmentConstIterator> rangeT =
                r3spline_.getRelevantControlVertexPointers(time, posparamlist);
            priorT->setControlVertexRange(rangeT);
            ceres::DynamicAutoDiffCostFunction<R3SplinePriorT>* poscost_function =
                new ceres::DynamicAutoDiffCostFunction<R3SplinePriorT>(priorT);
            for (auto it = rangeT.first; it != rangeT.second; ++it) {
                poscost_function->AddParameterBlock(R3Spline::PointSize);
            }
            poscost_function->SetNumResiduals(3);
            problem_.AddResidualBlock(poscost_function, NULL, posparamlist);
        }
    }

    void addPriorRelativePoseFactor() {
        SO3PriorT *priorR = new SO3PriorT(q_BR_ini_, prior_ori_sigmas_, rotationManifold_);
        problem_.AddResidualBlock(priorR, NULL, q_BR_est_.data());

        R3PriorT *priorT = new R3PriorT(p_BR_ini_, prior_pos_sigmas_);
        problem_.AddResidualBlock(priorT, NULL, p_BR_est_.data());
    }

    void addEgoVelocityConstraints() {
        for (auto it = egoVelocities_.begin(); it != egoVelocities_.end(); ++it) {
            const auto& velandsigma = it->second;
            auto time = it->first;
            auto velocity = velandsigma.head<3>();
            auto sigmas = velandsigma.tail<3>();
            EgoVelocityT *vf = new EgoVelocityT(time, velocity, sigmas, so3spline_, r3spline_);

            duration_t buffer = SO3Spline::TimePolicy::getOne() / 20;
            auto resb = so3spline_.clampTime(time - buffer);
            time_t beginTime = resb.first;
            auto rese = so3spline_.clampTime(time + buffer);
            time_t endTime = rese.first;

            std::vector<double *> paramlist;
            std::pair<SO3Spline::SegmentConstIterator, SO3Spline::SegmentConstIterator> rangeR =
                so3spline_.getRelevantControlVertexPointers(beginTime, endTime, paramlist);
            std::pair<R3Spline::SegmentConstIterator, R3Spline::SegmentConstIterator> rangeT =
                r3spline_.getRelevantControlVertexPointers(beginTime, endTime, paramlist);
            vf->setControlVertexRange(rangeR, rangeT, paramlist.size() + 3);

            ceres::DynamicAutoDiffCostFunction<EgoVelocityT>* cost_function =
                new ceres::DynamicAutoDiffCostFunction<EgoVelocityT>(vf);
            for (auto it = rangeR.first; it != rangeR.second; ++it) {
                cost_function->AddParameterBlock(SO3Spline::PointSize);
            }
            for (auto it = rangeT.first; it != rangeT.second; ++it) {
                cost_function->AddParameterBlock(R3Spline::PointSize);
            }

            paramlist.emplace_back(q_BR_est_.data());
            cost_function->AddParameterBlock(4);
            paramlist.emplace_back(p_BR_est_.data());
            cost_function->AddParameterBlock(3);
            paramlist.emplace_back(&sensorDelayEst_);
            cost_function->AddParameterBlock(1);
            cost_function->SetNumResiduals(3);
            problem_.AddResidualBlock(cost_function, velocityLoss_, paramlist);
        }
    }

private:
    time_t minvalidtime_;
    time_t maxvalidtime_;
    int knotFrequency_ = 20;
    SO3Spline so3spline_;
    R3Spline r3spline_;
    bool remove_static_start_ = true;

    /// @measurements
    // each row time, vx, vy, vz, sigma_vx, sigma_vy, sigma_vz
    VelocityDataMap egoVelocities_;
    // each row time, x, y, z, qx, qy, qz, qw
    PoseDataMap poses_;
    Eigen::Quaterniond q_BR_ini_;
    Eigen::Matrix<double, 3, 1> p_BR_ini_;
    double sensorDelayIni_;
    Eigen::Vector3d ori_sigmas_;
    Eigen::Vector3d pos_sigmas_;
    Eigen::Vector3d prior_ori_sigmas_;
    Eigen::Vector3d prior_pos_sigmas_;

    /// @state variables
    Eigen::Matrix<double, 4, 1> q_BR_est_;
    Eigen::Matrix<double, 3, 1> p_BR_est_;
    double sensorDelayEst_;

    /// @huberloss
    ::ceres::LossFunction *velocityLoss_;
    ::ceres::Manifold *rotationManifold_;
    ::ceres::Problem problem_;
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <pose_file> <velocity_file> <ini_calib_file>\n"
                  << "[outputfile=""] [start_time=0] [duration=-1] [cull_end_secs=0]" << std::endl;
        std::cout << "pose file contains the body pose relative to the world frame.\n"
                  << "Each line contains a pose in the format of t x y z qx qy qz qw." << std::endl;
        std::cout << "velocity file contains the estimated radar ego velocity R_v_{WR}.\n"
                  << "Each line contains a velocity in the format of t vx vy vz sigma_vx sigma_vy sigma_vz." << std::endl;
        std::cout << "ini_calib_file contains the initial calibration parameters of body_T_radar in format:\n"
                  << "x(m) y(m) z(m) qx qy qz qw sensor_delay(sec)" << std::endl;
        std::cout << "outputfile default to a file in the folder of pose_file if not specified." << std::endl;
        std::cout << "start_time is the start unix time in seconds.\n";
        std::cout << "duration is the calib data length in seconds." << std::endl;
        std::cout << "cull_end_secs: remove the end of pose data by cull_end_secs." << std::endl;
        return -1;
    }

    std::string posefile = argv[1];
    std::string velocityfile = argv[2];
    std::string inicalibfile = argv[3];
    std::string outputfile = "";
    if (argc > 4) {
        outputfile = argv[4];
    }
    double start_time = 0;
    if (argc > 5) {
        start_time = std::stod(argv[5]);
    }
    double duration = -1;
    if (argc > 6) {
        duration = std::stod(argv[6]);
    }
    double cull_end_secs = 0;
    if (argc > 7) {
        cull_end_secs = std::stod(argv[7]);
    }
    if (outputfile.empty()) {
        size_t n = posefile.find_last_of("/\\");
        outputfile = posefile.substr(0, n) + "/radar_extrinsics.txt";
    }

    RadarExtrinsicOptimizer optimizer;
    std::cout << "Estimate radar extrinsics with posefile " << posefile << ",\n"
         << "and velocityfile " << velocityfile << ",\n" << "and inicalibfile " << inicalibfile << ",\n"
         << "outputfile " << outputfile << ",\n"
         << "start_time " << start_time << ", duration " << duration << ", cull_end_secs " << cull_end_secs << std::endl;
    if (!optimizer.initialize(posefile, velocityfile, inicalibfile, start_time, duration, cull_end_secs)) {
        return -1;
    }
    optimizer.filterOutliers();
    optimizer.buildProblem();
    optimizer.solveProblem();

    std::string calibresult = outputfile;
    std::string outputdir = calibresult.substr(0, calibresult.find_last_of("/\\"));
    std::string trajresult = outputdir + "/est_traj_control_points.txt";
    optimizer.saveResults(calibresult, trajresult);
    return 0;
}
