#!/bin/bash
# bag 재생 + 모니터. 사용: ~/tt02_claude/tools/replay_bag.sh <bag폴더> [재생속도 기본 1.0]
# 안전: 'drive' 'drive_auto' 'estop' 토픽은 재생하지 않는다(차가 켜져 있어도 PWM 안 나감).
source /opt/ros/jazzy/setup.bash
source ~/tt02_ws/install/setup.bash
export ROS_DOMAIN_ID=42
[ -z "$1" ] && { echo "bag 폴더를 지정하세요"; exit 1; }
ros2 bag info "$1" | grep -E "Duration|Topic:" 
ros2 bag play "$1" --rate "${2:-1.0}" --clock \
  --topics /scan /lidar/obstacle /lidar/walls /perception/lane /perception/lane_debug \
           /mission/cmd /mission/target_line /drive/output_us /camera/image_raw &
PLAY=$!
sleep 2
"$(dirname "$0")/monitor.sh" --line
kill $PLAY 2>/dev/null
