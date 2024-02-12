
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/SO3BSpline.hpp>

#include <okvis/MarginalizationError.hpp>

#include <ceres/problem.h>
#include <ceres/cost_function.h>

#include <vio/VimapContainer.h>

namespace bsplines {
/**
 * @brief The Visual inertial sliding window smoother class
 */
class VisualInertialSmoother {
public:
    void addImu() {

    }
    void addFeatureAssociations() {

    }
    void initializeAtStationary() {
        // initialize the pose with the first few IMU measurements with stationary assumption
        // initialize the pose spline
        // initialize the bias spline
        initialized_ = true;
    }

    void propagateWithImu() {
        // propagate the state with the IMU measurements
    }
    
    void trackByPnP() {
        // estimate the new frame pose by tracking relative to the map of landmarks
    }

    void triangulateLandmarks() {
        // triangulate new landmarks

    }
    bool decideKeyframe() {
        // determine this is a keyframe or not
        return true;
    }

    void buildOptimizationProblem() {
        // build a ceres problem
        // add the prior / marginal factor
        // add the imu measurements as factors
        // add the camera observations as factors
        ::ceres::Problem problem;
        ::ceres::CostFunction *marg_error =
            new ceres::MarginalizationError(marg_info_);

    }

    void solve() {
        // optimize the pose spline and bias spline, and landmark positions
    }

    void marginalize() {
        // marginalize the oldest keyframe
        // if marg the oldest keyframe, only marg its observations in the spatial window
        // There should be little change to the MarginalizationError and the MarginalizationInfo
        // class as they are mostly parameter-agnostic.
        // We only need to design the marginalization strategy.
        if (!marg_info_) {
            marg_info_.reset(new ceres::MarginalizationInfo());
        }
    }

    void trackFrame() {
        if (!initialized_)
            initializeAtStationary();
        propagateWithImu();
        trackByPnP();
        bool isKeyframe = decideKeyframe();
        if (isKeyframe) {
            triangulateLandmarks();
            buildOptimizationProblem();
            solve();
            marginalize();
        }
    }

    void publishResults() {

    }

private:
    bool initialized_ = false;
    std::shared_ptr<ceres::MarginalizationInfo> marg_info_;

};
}  // namespace bsplines

int main(int argc, const char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <path_to_maplab_dataset> <output_dir>" << std::endl;
        std::cout << "The directory should contain the following files:" << std::endl;
        std::cout << "    - tracks.csv" << std::endl;
        std::cout << "    - imu.csv" << std::endl;
        std::cout << "    - camera_config.yaml" << std::endl;
        std::cout << "    - imu_config.yaml" << std::endl;
        return 1;
    }

    std::string dataset_path = argv[1];
    std::string output_dir = argv[2];
    // load the maplab visual inertial data: feature tracks and IMU measurements
    bsplines::VisualInertialSmoother smoother;
    vio::VimapContainer vimap;
    for (int i = 0; i < 100; ++i) { // for every frame, 
        // get the IMU measurements until this frame
        // get the camera observations and associations to feature tracks for this frame
        smoother.addImu();
        smoother.addFeatureAssociations();
        smoother.trackFrame();
        smoother.publishResults();
    }
    std::cout << "Done processing the sequence at " << dataset_path << "." << std::endl;
    return 0;
}
