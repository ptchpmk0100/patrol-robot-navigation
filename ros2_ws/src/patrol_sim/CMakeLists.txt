cmake_minimum_required(VERSION 3.8)
project(patrol_sim)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch worlds models config maps missions DESTINATION share/${PROJECT_NAME})
install(DIRECTORY models_fuel DESTINATION share/${PROJECT_NAME} OPTIONAL)      # third-party meshes of the showcase, fetched by tools/fetch_showcase_assets.py
install(PROGRAMS scripts/recorder.py scripts/odom_tf.py scripts/mission.py scripts/estimate_logger.py scripts/pose_logger.py scripts/fault_proxy.py scripts/scenario_driver.py scripts/video_recorder.py scripts/overlay_logger.py scripts/sensor_logger.py scripts/localization_monitor.py scripts/safety_watchdog.py scripts/fault_kill.py scripts/gnss_dropout.py scripts/ramp_scan.py scripts/pose_requester.py DESTINATION lib/${PROJECT_NAME})
ament_package()
