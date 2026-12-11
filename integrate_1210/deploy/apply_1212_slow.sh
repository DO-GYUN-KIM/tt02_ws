#!/bin/bash
# 12-12 도균 "선 전 1/3, 선 넘고 2/3" + 가속(ki 200, i_max 100) + 감속 때 중립 대신 1700 µs. 차가 달리는 중이면 멈춤.
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/project-thread-h5f1iw   # 12-12 서행 1/3+2/3, 가속 두 줄, 감속 1700 µs
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_slow13_1212_${STAMP}
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단"; exit 1; fi
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/song5_merged | tar -x -C $NEW
# 1) 바뀐 파일 목록 (Jetson 지금 src 와 비교)
BASE_REV=${BASE_REV:-49cfccc}
if [ -n "${BASE_REV:-}" ]; then   # 추가분만: 지난번 넣은 커밋 이후 브랜치에서 바뀐 파일
  CHG=$(git diff --name-only $BASE_REV origin/$BR -- integrate_1210/song5_merged | sed 's|^integrate_1210/song5_merged/|./|')
else
CHG=$(cd $NEW/integrate_1210/song5_merged && find . -type f ! -name '*.bak*' ! -name '*.orig' ! -name '*.rej' | while read f; do cmp -s "$f" "$WS/src/$f" || echo "$f"; done)
fi
echo "바뀌는 파일:"; echo "$CHG"
# 2) 기준본 이후 Jetson에서 바뀐 파일이 있으면 멈춤 (덮어쓰기 방지)
# 비교 기준: BASE_REV 가 있으면 그 커밋의 song5_merged (= 지난번 Jetson 에 넣은 상태), 없으면 18:02 기준본
BASE=$NEW/base; mkdir -p $BASE
if [ -n "${BASE_REV:-}" ]; then git archive $BASE_REV integrate_1210/song5_merged | tar -x -C $BASE; mv $BASE/integrate_1210/song5_merged $BASE/integrate_1210/song5_base
else git archive origin/$BR integrate_1210/song5_base | tar -x -C $BASE; fi
for f in $CHG; do
  if [ -f "$BASE/integrate_1210/song5_base/$f" ] && ! diff -q <(grep -v 'coast_enable' "$BASE/integrate_1210/song5_base/$f") <(grep -v 'coast_enable' "$WS/src/$f") >/dev/null; then   # 12-11 도균이 coast_enable 만 sed 로 바꾼 것은 괜찮음
    echo "!! $f 가 18:02 기준본 뒤에 Jetson에서 바뀜 -> 중단"; exit 2; fi; done
# 3) 백업 (src 전체)
mkdir -p $BAK && cp -a $WS/src $BAK/ && echo "백업: $BAK"
# 4) 적용
for f in $CHG; do mkdir -p "$(dirname "$WS/src/$f")"; cp "$NEW/integrate_1210/song5_merged/$f" "$WS/src/$f"; done
# 5) 빌드
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS
nice -n 10 colcon build --symlink-install --packages-select tt02_lane_follow tt02_mission_test 2>&1 | tail -5
echo "--- 들어간 값 ---"; grep -nE "ki_us|i_max_us|coast_enable|coast_step" $WS/src/tt02_lane_follow/config/lane_test.yaml; grep -nE "^    (v_slow_ratio|pre_slow_s|pre_slow_frac|v_slow_min):" $WS/src/tt02_mission_test/config/mission.yaml
echo "되돌리기: bash <(git -C ~/tt02_ws show origin/$BR:integrate_1210/deploy/rollback_1210.sh) $BAK"
