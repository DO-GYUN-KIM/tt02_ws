#!/bin/bash
# 사용: ~/tt02_claude/tools/monitor.sh [--line] [--csv 파일]   (읽기 전용 모니터)
source /opt/ros/jazzy/setup.bash
source ~/tt02_ws/install/setup.bash
export ROS_DOMAIN_ID=42
exec python3 "$(dirname "$0")/car_monitor.py" "$@"
