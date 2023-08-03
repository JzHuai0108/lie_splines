# Command to generate the simulated monocular inertial data
source devel/setup.bash
kalibr_melodic_ws/src/kalibr/aslam_offline_calibration/kalibr/python/kalibr_simulate_imu_camera kalibr_dynamic/cam_imu_calib/bspline_pose.txt --cam camchain_imucam.yaml --imu imu.yaml --target april_6x6.yaml --output_dir gscam_imu_stereo
