# Command to generate the simulated monocular inertial data from euroc calib sequence.
source devel/setup.bash
src/kalibr/aslam_offline_calibration/kalibr/python/kalibr_simulate_imu_camera /rolling_shutter_calibration/results/simulation/euroc_calibration/cam_imu_calib/bspline_pose.txt --cam $configdir/camchain-imucam.yaml --imu $configdir/imu.yaml --target $configdir/april_6x6.yaml --output_dir /docker/bsplines_ws/src/lie_splines/bsplines_ceres/test/data/euroc_calib_stereo

