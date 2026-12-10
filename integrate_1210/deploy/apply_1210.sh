#!/bin/bash
# 12-10 통합 수정 Jetson 적용 (도균님 "넣어" 뒤에만). 차가 달리는 중이면 멈춤.
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/project-thread-wy2s79
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_integrate_1210_${STAMP}
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단"; exit 1; fi
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/song5_merged | tar -x -C $NEW
# 1) 바뀐 파일 목록 (Jetson 지금 src 와 비교)
CHG=$(cd $NEW/integrate_1210/song5_merged && find . -type f ! -name '*.bak*' ! -name '*.orig' ! -name '*.rej' | while read f; do cmp -s "$f" "$WS/src/$f" || echo "$f"; done)
echo "바뀌는 파일:"; echo "$CHG"
# 2) 기준본 이후 Jetson에서 바뀐 파일이 있으면 멈춤 (덮어쓰기 방지)
BASE=$NEW/base; mkdir -p $BASE; git archive origin/$BR integrate_1210/song5_base | tar -x -C $BASE
for f in $CHG; do
  if [ -f "$BASE/integrate_1210/song5_base/$f" ] && ! cmp -s "$BASE/integrate_1210/song5_base/$f" "$WS/src/$f"; then
    echo "!! $f 가 18:02 기준본 뒤에 Jetson에서 바뀜 -> 중단"; exit 2; fi; done
# 3) 백업 (src 전체)
mkdir -p $BAK && cp -a $WS/src $BAK/ && echo "백업: $BAK"
# 4) 적용
for f in $CHG; do mkdir -p "$(dirname "$WS/src/$f")"; cp "$NEW/integrate_1210/song5_merged/$f" "$WS/src/$f"; done
# 5) 빌드
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS
nice -n 10 colcon build --symlink-install --packages-select tt02_lane_follow tt02_mission_test 2>&1 | tail -5
echo "되돌리기: bash ~/tt02_ws/integrate_1210/deploy/rollback_1210.sh $BAK"
