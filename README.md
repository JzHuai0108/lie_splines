lie_splines - A lightweight and easy-to-use B-spline library for common Lie groups
==============================

This repo extends and simplifies the dormant [aslam_splines](https://github.com/ethz-asl/aslam_splines.git) to make it lightweight and easy-to-use in a least squares solver.

## Motivation
The original aslam_splines implements bsplines usable as design variables and expressions by the aslam_optimizer (https://github.com/ethz-asl/aslam_optimizer).
But it has severe drawbacks which obscures its value.
1. By using many layers of templates, it is hard to understand and maintain. 
Its application is limited to small problems, e.g., [handeye calibration](https://github.com/ethz-asl/hand_eye_calibration). It is very intricate to use the bsplines in a generic least squares method.
Although it is equipped with a python interface, its complexity makes the python interface powerless.
2. It requires a user to implement the analytic Jacobians, and its Jacobian computations are inefficient.
3. Its UnitQuaternionBSpline is based on the JPL quaternion convention which is rarely used in the robotics community.

We address the above issues in the following ways.

## Features

1. **Ceres solver support**: We adapt the code base such that the bsplines can be used in a generic least squares solver, specifically, the ceres solver.
This is achieved by discarding the template layers that convert the bspline control points to design variables which were adopted in the aslam_optimizer.
1. **Autodiff**: To remove the pain of writing analytic Jacobians in solving a least squares problem, we write necessary functions to allow easy autodiff based on the ceres solver.
2. **Efficient Jacobian computation**: For fans of analytic Jacobians, we upgrade the Jacobian computations to the efficient algorithm proposed in Sommer, Usenko et al.
3. **SO3 B-Spline**: We implement a SO3BSpline based on the popular Hamilton quaternion convention.

4. **Time offset estimation**: The original aslam_splines and the related [calibration solver](https://github.com/ethz-asl/oomact) hardly support estimating the time offset between different sensors. We develop examples, e.g., [SO3BSplineCeresTests](./bsplines_ceres/test/SO3BSplineCeresTests.cpp), to show that with a generic least squares solver, time offset can be easily estimated.

5. **Non-uniform B-Splines**: Inheriting from the original aslam_bsplines, this implementation also support non-uniform B-Splines. We added tests to validate that the efficient derivative computation [Sommer2020] also work with non-uniform B-splines.

## Limitations
1. **No SE3 B-Spline**: This implementation only supports Rd Euclidean splines and SO3 splines, because, a) a simplified SE3 spline is usually a simple wrap of R3 + SO3 splines, see [basalt-headers](https://github.com/VladyslavUsenko/basalt-headers-mirror/blob/master/include/basalt/spline/se3_spline.h) for instance; b) the exact SE3 spline couples rotation and translation resulting in less accuracy but more complexity as described in [Ovren2019].

2. **Right-invariant error**: This implementation uses the right invariant errors for SO3 elements, i.e., $R_{WB} = \exp (\epsilon) \hat{R}_{WB}$ where $p^W = R_{WB} p^B$. This type of error is used in [Sommer2020,Huai2022].


## Related work

| Libraries      | Brief description | Our unique features |
| -------------- | ----------------- | ------------------- |
| [basalt-headers](https://github.com/VladyslavUsenko/basalt-headers-mirror.git)     |  Efficient derivative computation, autodiff  |  Nonuniform B-splines on Lie groups |
| [HyperState](https://github.com/VIS4ROB-lab/HyperState.git) | Uniform ordinary B-splines | Nonuniform cumulative B-splines, efficient derivative computation, autodiff |
| [aslam_splines](https://github.com/ethz-asl/aslam_splines.git) | heavy templates | autodiff, efficient derivative computation, ceres solver |
| [fast-planner](https://github.com/HKUST-Aerial-Robotics/Fast-Planner.git) | Uniform fourth order B-splines | Nonuniform arbitrary order >3 B-splines|

## More on Jacobians
Regarding the Jacobian computation, this implementation has provided sufficient analytic functions for both uniform and non-uniform B splines
to compute the derivatives of the variable represented by the B splines relative to the control points of the B splines and relative to the time or time offset.

So it is fairly easy to derive the analytic Jacobians for a cost function even with a time offset variable, except for the integrals along the B spline trajectory.
For such cases, we may use a DynamicAutoDiffCostFunction.

## Build from source
### Dependencies

```
sudo apt-get install libgoogle-glog-dev libgflags-dev libeigen3-dev libsuitesparse-dev

```
if glog cannot be installed due to libunwind version issues,
follow instructions [here](https://google.github.io/glog/stable/build/#cmake) to install it from source.

```
cd $HOME/Documents/slam_src
git clone https://github.com/google/glog.git
cd glog
git checkout v0.6.0 # to avoid [deprecated method problem](https://github.com/ceres-solver/ceres-solver/issues/1055)
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_INSTALL_PREFIX=$HOME/Documents/slam_devel
cmake --build build
cmake --build build --target install

```

### ceres solver
```
cd $HOME/Documents/slam_src
git clone --recursive https://github.com/ceres-solver/ceres-solver.git
cd ceres-solver
git checkout 2.1.0
mkdir -p build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=$HOME/Documents/slam_devel -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_TYPE:STRING=Release -DBUILD_EXAMPLES:BOOL=OFF -DBUILD_TESTING:BOOL=OFF

make install
```

### Workspace - OSX / Ubuntu 18.04 / Ubuntu 20.04
```bash
# Create catkin workspace.
export CATKIN_WS=~/catkin_ws
mkdir -p $CATKIN_WS/src
cd $CATKIN_WS
catkin init
catkin config --merge-devel
catkin config --extend /opt/ros/$ROS_DISTRO
catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release

# Clone the repositories and its dependencies.
cd src
git clone --recursive https://bitbucket.org/JzHuai0108/lie_splines.git

wstool init
wstool merge lie_splines/dependencies.rosinstall
wstool update -j 8

cd ..

catkin build bsplines bsplines_ceres \
  -DCeres_DIR=$HOME/Documents/slam_devel/lib/cmake/Ceres \
  # -DPYTHON_EXECUTABLE=/usr/bin/python3 # if you are in a conda env, this variable may have to be specified.
  # -Dglog_DIR=$HOME/Documents/slam_devel/lib/cmake/glog # if you don't have systemwide libgoogle-glog-dev and have to install glog locally from source, e.g. on Ubuntu 22.

# Test following instructions [here](https://personalrobotics.cs.washington.edu/software/unit-testing/).
catkin build --make-args tests -- bsplines bsplines_ceres -DCMAKE_BUILD_TYPE=Release # -DUSE_SANITIZER=Address

### run some gtests.
source devel/setup.bash
rosrun bsplines_ceres bsplines_ceres_tests --gtest_filter="*EuclideanBSplineCeresTestSuite*:*SO3BSplineCeresTestSuite*"
rosrun bsplines_ceres bsplines_ceres_tests --gtest_filter="*TumviCalibStereo*:*KalibrStereoRadtan*"

```

If "caktin build" is called without specifying the package names, all packages will be built.
Some errors will occur because two unnecessary dependencies are not put in the [dependencies.rosinstall](./dependencies.rosinstall).
For the perfectionists, uncomment the lines for numpy_eigen and catkin_boost_python_buildtool.

## Optimization of B splines examples

The example [Euclidean B-Splines](./bsplines_ceres/test/EuclideanBSplineCeresTests.cpp) shows estimating the time offset with Euclidean B-splines and autodiff.

The example [SO3 B-Splines](./bsplines_ceres/test/SO3BSplineCeresTests.cpp) shows estimating the time offset with SO3 B-splines and autodiff.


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

## Roadmap
- [x] Remove the sparse_block_matrix module which is outdated and largely unused.
- [x] Remove the massive schweizer_messer module of which only several core files are used.

## References
The algorithms are based on the following papers. Please cite the appropriate papers when using parts of it in an academic publication.

1. Hannes Sommer, James R. Forbes, Roland Siegwart, and Paul Furgale. Continuous-Time Estimation of Attitude Using B-Splines on Lie Groups. Journal of Guidance, Control, and Dynamics, 39(2):242–261, February 2016.

2. Huai, J., Zhuang, Y., Lin, Y., Jozkow, G., Yuan, Q., & Chen, D. (2022). Continuous-time spatiotemporal calibration of a rolling shutter camera-imu system. IEEE Sensors Journal , 22 (8), 7920-7930.

3. Ovrén, H., & Forssen, PE (2019). Trajectory representation and landmark projection for continuous-time structure from motion. The International Journal of Robotics Research , 38 (6), 686-701.

4. Sommer, C., Usenko, V., Schubert, D., Demmel, N., & Cremers, D. (2020). Efficient derivative computation for cumulative b-splines on lie groups. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 11148-11156).
