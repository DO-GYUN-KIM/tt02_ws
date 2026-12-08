#!/bin/bash
# 되돌리기: 백업 풀고 다시 빌드
set -e
cd ~/tt02_ws_song4/src && tar xzf ~/tt02_claude/backup_song4_pre_encstamp_1208.tgz
cd ~/tt02_ws_song4 && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select tt02_common tt02_drive tt02_lane_follow
echo "되돌림 끝"
