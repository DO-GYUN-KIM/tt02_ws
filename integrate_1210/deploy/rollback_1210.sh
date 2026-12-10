#!/bin/bash
# 사용: rollback_1210.sh <백업 폴더>
set -euo pipefail
BAK=$1; WS=~/tt02_ws_song5
[ -d "$BAK/src" ] || { echo "백업 없음: $BAK"; exit 1; }
rm -rf $WS/src && cp -a $BAK/src $WS/src
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS && colcon build --symlink-install --packages-select tt02_lane_follow tt02_mission_test 2>&1 | tail -3
echo "되돌림 완료"
