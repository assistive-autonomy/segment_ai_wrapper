cmake_minimum_required(VERSION 3.8)
project(segment_ai_wrapper)

find_package(ament_cmake REQUIRED)

install(
  PROGRAMS
    upload_segments_ros2_mcap.py
    delete_segments_dataset.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY
    config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
