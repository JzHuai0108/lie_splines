aslam_splines
==============================

[![Build Status](http://129.132.38.183:8080/buildStatus/icon?job=aslam_splines)](http://129.132.38.183:8080/job/aslam_splines/)

B-spline implementations usable as design variables and expression sources for aslam_optimizer (https://github.com/ethz-asl/aslam_optimizer)

## Build from source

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
git clone https://jhuai-whu@bitbucket.org/jhuai-whu/aslam_splines.git
wstool init
wstool merge aslam_splines/dependencies.rosinstall
wstool update -j 8

cd ..
catkin build bsplines bsplines_python

# Test following instructions [here](https://personalrobotics.cs.washington.edu/software/unit-testing/).
catkin build --make-args tests -- bsplines bsplines_python # Build tests
catkin build --make-args test -- bsplines bsplines_python # Run tests

### run one gtest.
source devel/setup.bash
rosrun bsplines bsplines_tests --gtest_filter="*EuclideanBSplineTestSuite.testDiffManifoldBSplineFitting*"

```

## Debug in QtCreator
```
source $CATKIN_WS/devel/setup.bash
./qtcreator

```
Open the CMakeLists.txt, and set the build directory to $CATKIN_WS/build/bsplines
Then build and debug the program bsplines in QtCreator as usual.

After opening the project in QtCreator, sometimes, the workspace will give errors in subsequent builds.
To solve these errors, try
```
catkin clean -y
# Then repeat the above build steps.
```

If a dialog warning "the CMakeCache.txt file or the project configuration has changed",
comes up with two buttons, "Overwrite Changes in CMake" and 
"Apply Changes to Project" with the former being the default one. 
To avoid adding CMAKE_PREFIX_PATH in future builds with catkin in a terminal,
the "Apply Changes to Project" option is recommended.

## License
3-Clause BSD; see LICENSE

## References
The algorithms are based on the following papers. Please cite the appropriate papers when using parts of it in an academic publication.

1. Paul Furgale, Joern Rehder, Roland Siegwart (2013). Unified Temporal and Spatial Calibration for Multi-Sensor Systems. In Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), Tokyo, Japan.
1. Paul Furgale, T D Barfoot, G Sibley (2012). Continuous-Time Batch Estimation Using Temporal Basis Functions. In Proceedings of the IEEE International Conference on Robotics and Automation (ICRA), pp. 2088–2095, St. Paul, MN.
1. Hannes Sommer, James R. Forbes, Roland Siegwart, and Paul Furgale. Continuous-Time Estimation of Attitude Using B-Splines on Lie Groups. Journal of Guidance, Control, and Dynamics, 39(2):242–261, February 2016.

## Acknowledgments
This work is supported in part by the European Union's Seventh Framework Programme (FP7/2007-2013) under grants #269916 (V-Charge), and #610603 (EUROPA2).
