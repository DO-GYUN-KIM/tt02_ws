#!/bin/bash
# song5 만들기 (12-09 미션 상태머신). 도균이 "song5 만들어" 라고 한 뒤에만 실행. 차가 달리지 않을 때.
# song4 는 건드리지 않음: song4 를 song5 로 복사하고 이 폴더 src 를 덮어씀 -> tt02_mission_test 만 빌드.
set -e
SRC4=~/tt02_ws_song4; DST=~/tt02_ws_song5; HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$DST" ] && { echo "$DST 이미 있음 -> 멈춤 (지우지 않음)"; exit 1; }
mkdir -p "$DST"
rsync -a --exclude build --exclude install --exclude log "$SRC4/" "$DST/"
cp -r "$HERE/src/." "$DST/src/"
cd "$DST" && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install
echo "끝. 실행: source $DST/install/setup.bash && ros2 launch tt02_mission_test race.launch.py   (기본 dry run, PWM 없음)"
