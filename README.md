aslam_splines
==============================

This repo extends the aslam_splines to work with the optimizer based on ceres solver.

[![Build Status](http://129.132.38.183:8080/buildStatus/icon?job=aslam_splines)](http://129.132.38.183:8080/job/aslam_splines/)

The original aslam_splines implements bsplines usable as design variables and expression sources for aslam_optimizer (https://github.com/ethz-asl/aslam_optimizer).
But it has severe drawbacks which obscures its value. 
1. By using many layers of templates, it is hard to understand and maintain. 
Its application is limited to small problems, e.g., [handeye calibration](https://github.com/ethz-asl/hand_eye_calibration).
2. It requires a user to implement the analytic Jacobians.
3. Its UnitQuaternionBSpline is based on the JPL quaternion convention which is rarely used in the robotics community.
We address the above issues in the following ways.
1. We use ceres solver as the backend optimizer, discard the template layers that convert the bspline control points to design variables which are adopted in aslam_optimizer.
2. We use the DynamicAutoDiffCostFunction in ceres solver to bypass analytic Jacobians for cost functions that may involve a time offset.
3. We implement a SO3BSpline based on the popular Hamilton quaternion convention.

As an aside regarding the Jacobian computation, the B spline implementation has provided sufficient analytic functions for both uniform and non-uniform B splines
 to compute the derivatives of the variable represented by the B splines relative to the control points of the B splines and relative to the time or time offset.

So it is fairly easy to derive the analytic Jacobians for a cost function even with a time offset variable, except for the integrals along the B spline trajectory.

For such cases, we may use a DynamicAutoDiffCostFunction. But it needs to make the time offset a template argument, in order to compute the Jets for the time variable.

## Build from source
### Dependencies

```
sudo apt-get install libgoogle-glog-dev
```

### Workspace - OSX / Ubuntu 16.04 / Ubuntu 14.04
```bash
# Create catkin workspace.
export CATKIN_WS=~/catkin_ws
mkdir -p $CATKIN_WS/src
cd $CATKIN_WS
catkin init
catkin config --merge-devel
catkin config --extend /opt/ros/<YOUR_ROS_DISTRO>
catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release

# Clone the repositories and its dependencies.
cd src
git clone --recursive https://bitbucket.org/JzHuai0108/aslam_splines.git

wstool init
wstool merge aslam_splines/dependencies.rosinstall
wstool update -j 8

cd ..
catkin build bsplines bsplines_ceres

# Test following instructions [here](https://personalrobotics.cs.washington.edu/software/unit-testing/).
catkin build --make-args tests -- bsplines bsplines_ceres -DUSE_SANITIZER=Address # bsplines_python # Build tests
catkin build --make-args test -- bsplines # bsplines_python # Run tests

### run one gtest.
source devel/setup.bash
rosrun bsplines bsplines_tests --gtest_filter="*EuclideanBSplineTestSuite.testDiffManifoldBSplineFitting*"

```

## Debug in QtCreator
```
source $CATKIN_WS/devel/setup.bash
./qtcreator

```
Open the CMakeLists.txt in bsplines/,
Set the build directory to $CATKIN_WS/build/bsplines for Debug, Release, RelWithDebInfo settings,
Then QtCreator will find the necessary cmake components for the project.
If some packages are missing or not found, e.g., catkin_simple, clean the workspace via
```
catkin clean -y
```
and rebuild the bsplines package again.
After QtCreator successfully opens and configures the CMake project, we can 
build and debug the package bsplines in QtCreator as usual.

If a dialog warning "the CMakeCache.txt file or the project configuration has changed",
comes up with two buttons, "Overwrite Changes in CMake" and 
"Apply Changes to Project" with the former being the default one. 
To avoid adding CMAKE_PREFIX_PATH in future builds with catkin in a terminal,
the "Apply Changes to Project" option is recommended.

### Prepare QtCreator
To format the code properly, it is strongly recommended to use the Beautifier plugin, following
[instructions here](https://github.com/VladyslavUsenko/basalt-mirror/blob/master/doc/DevSetup.md).
The current codebase is formatted by clang-format-11 with predefined style option FILE.

## License
3-Clause BSD; see LICENSE

## References
The algorithms are based on the following papers. Please cite the appropriate papers when using parts of it in an academic publication.

1. Paul Furgale, Joern Rehder, Roland Siegwart (2013). Unified Temporal and Spatial Calibration for Multi-Sensor Systems. In Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), Tokyo, Japan.
1. Paul Furgale, T D Barfoot, G Sibley (2012). Continuous-Time Batch Estimation Using Temporal Basis Functions. In Proceedings of the IEEE International Conference on Robotics and Automation (ICRA), pp. 2088–2095, St. Paul, MN.
1. Hannes Sommer, James R. Forbes, Roland Siegwart, and Paul Furgale. Continuous-Time Estimation of Attitude Using B-Splines on Lie Groups. Journal of Guidance, Control, and Dynamics, 39(2):242–261, February 2016.

## Acknowledgments
This work is supported in part by the European Union's Seventh Framework Programme (FP7/2007-2013) under grants #269916 (V-Charge), and #610603 (EUROPA2).
