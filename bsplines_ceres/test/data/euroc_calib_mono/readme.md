
configdir=/media/jhuai/docker/bsplines_ws_rel/src/lie_splines/bsplines_ceres/test/data/euroc_calib_mono
python3 $kalibr_ws/src/kalibr/aslam_offline_calibration/kalibr/python/kalibr_simulate_imu_camera $simdatadir/euroc_calibration/cam_imu_calib/bspline_pose.txt --cam $configdir/camchain-imucam.yaml --imu $configdir/imu.yaml --target $configdir/april_6x6.yaml --output_dir $configdir
