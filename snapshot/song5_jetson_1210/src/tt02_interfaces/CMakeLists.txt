cmake_minimum_required(VERSION 3.8)
project(tt02_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/LaneInfo.msg"
  "msg/Obstacle.msg"
  "msg/Walls.msg"
  "msg/SceneInfo.msg"
  "msg/MissionCmd.msg"
  DEPENDENCIES std_msgs
)
ament_package()
