# Command to generate the simulated monocular inertial data from euroc calib sequence.
source devel/setup.bash
kalibr_ws=/media/jhuai/Seagate2TB/jhuai/tools/continuous-time/kalibr_melodic_ws
simdatadir=/media/jhuai/OldWin8OS/jhuai/rolling_shutter_calibration/results/simulation
configdir=/media/jhuai/docker/bsplines_ws/src/lie_splines/bsplines_ceres/test/data/kalibr_calib_radtan
python3 $kalibr_ws/src/kalibr/aslam_offline_calibration/kalibr/python/kalibr_simulate_imu_camera $simdatadir/euroc_calibration/cam_imu_calib/bspline_pose.txt --cam $configdir/camchain-imucam.yaml --imu $configdir/imu.yaml --target $configdir/april_6x6.yaml --output_dir $configdir

