#!/bin/bash
# 차선 인식 디버그 영상(읽기 전용). 사용: ~/tt02_claude/tools/view_camera.sh [lidar]
source /opt/ros/jazzy/setup.bash
source ~/tt02_ws/install/setup.bash
export ROS_DOMAIN_ID=42
if [ "$1" = "lidar" ]; then
  echo "rviz2: 왼쪽 Fixed Frame을 라이다 frame(보통 laser)으로, Add > LaserScan > Topic /scan"
  exec rviz2
fi
exec ros2 run rqt_image_view rqt_image_view /perception/lane_debug
