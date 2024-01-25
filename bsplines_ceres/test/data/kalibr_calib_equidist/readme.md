# Command to generate the simulated monocular inertial data from kalibr sample calib sequence.
configdir=/docker/bsplines_ws/src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist
source devel/setup.bash
python3 src/kalibr/aslam_offline_calibration/kalibr/python/kalibr_simulate_imu_camera /rolling_shutter_calibration/results/simulation/kalibr_dynamic/cam_imu_calib/bspline_pose.txt --cam $configdir/camchain_imucam.yaml --imu $configdir/imu.yaml --target $configdir/april_6x6.yaml --output_dir /docker/bsplines_ws/src/lie_splines/bsplines_ceres/test/data/kalibr_calib_equidist






