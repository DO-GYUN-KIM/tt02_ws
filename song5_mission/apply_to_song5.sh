#!/bin/bash
# 이미 만들어 둔 ~/tt02_ws_song5 에 갈림길 수정사항을 안전하게 덮어쓰고 빌드합니다.
# (원본은 ~/tt02_ws_song5_bak_forkfix_<시각> 에 자동 백업, song4 는 건드리지 않음)
set -e
DST=~/tt02_ws_song5
HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$DST/src" ] || { echo "!! $DST/src 없음. 먼저 install_song5.sh 를 실행하세요."; exit 1; }
BAK=~/tt02_ws_song5_bak_forkfix_$(date +%m%d_%H%M%S)
mkdir -p "$BAK"
for f in $(cd "$HERE/src" && find . -type f); do
  if [ -f "$DST/src/$f" ]; then
    mkdir -p "$BAK/$(dirname "$f")"
    cp -a "$DST/src/$f" "$BAK/$f"
  fi
done
cp -r "$HERE/src/." "$DST/src/"
cd "$DST" && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select tt02_mission_test tt02_lane_follow
echo "완료! 백업: $BAK"
echo "실행 전: source $DST/install/setup.bash"
