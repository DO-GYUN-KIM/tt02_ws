#!/bin/bash
# bag 재생 + 모니터. 사용: ~/tt02_claude/tools/replay_bag.sh <bag폴더> [재생속도 기본 1.0]
# 안전: 'drive' 'drive_auto' 'estop' 토픽은 재생하지 않는다.
# 실차(도메인 42)와 섞이지 않게 별도 도메인(기본 77)에서 재생한다. 실차 노드가 켜져 있어도
# 재생 메시지가 obstacle_node/controller 등에 들어가지 않는다.
source /opt/ros/jazzy/setup.bash
source ~/tt02_ws/install/setup.bash
export ROS_DOMAIN_ID=${REPLAY_DOMAIN:-77}
[ "$ROS_DOMAIN_ID" = "42" ] && { echo "REPLAY_DOMAIN=42(실차)는 금지"; exit 1; }
[ -z "$1" ] && { echo "bag 폴더를 지정하세요"; exit 1; }
BAG="${1%/}"
CFG="$BAG.yaml"; [ -f "$CFG" ] || CFG=~/tt02_ws/src/tt02_bringup/config/tt02.yaml
ros2 bag info "$BAG" | grep -E "Duration|Topic:"
echo "도메인 $ROS_DOMAIN_ID 에서 재생, lidar yaw 설정: $CFG"
ros2 bag play "$BAG" --rate "${2:-1.0}" \
  --topics /scan /lidar/obstacle /lidar/walls /perception/lane /perception/lane_debug \
           /mission/cmd /mission/target_line /drive/output_us /camera/image_raw &
PLAY=$!
trap 'kill $PLAY 2>/dev/null' EXIT
sleep 2
ROS_DOMAIN_ID_OVERRIDE=$ROS_DOMAIN_ID "$(dirname "$0")/monitor.sh" --line --config "$CFG" &
MON=$!
trap 'kill $PLAY 2>/dev/null; kill -INT $MON 2>/dev/null' EXIT
wait $PLAY   # 재생이 끝나면 모니터도 종료
sleep 1
