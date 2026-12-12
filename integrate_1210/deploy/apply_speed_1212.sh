#!/bin/bash
# 12-12 도균 "그거 반영해서 직진 0.8 코너 0.6 회피 0.6(0.45 이상)".
# 지금 Jetson (song5 + GPT 수정 6건, 12-12 20:05) 위에: 서행 진입 '바로 내림'(중립 대신, 서는 것 막음) + 가속 두 줄 + 서행 1/3·2/3
#   + 속도 (lane_test.yaml v_set 0.8 / v_min 0.6 / v_steer 0.6, avoid.yaml v_avoid 0.60 / v_avoid_min 0.45).
# GPT 수정과 겹치는 3개 파일은 합친 판. 파일 통째 복사, Jetson 파일이 기준본과 다르면 멈춤.
# 사용: cd ~/tt02_ws && git fetch -q origin claude/project-thread-l7bk3n && bash <(git show origin/claude/project-thread-l7bk3n:integrate_1210/deploy/apply_speed_1212.sh)
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/project-thread-l7bk3n
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_speed_1212_${STAMP}
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단 (s5stop 뒤 다시)"; exit 1; fi
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/speed_1212 | tar -x -C $NEW; P=$NEW/integrate_1210/speed_1212
FILES=$(cd $P/new && find . -type f | sed 's|^\./||' | sort)
echo "--- 바뀌는 파일 ---"; echo "$FILES"
# 1) Jetson 파일이 기준본(= GPT 수정 6건 들어간 지금 상태)과 같은지. lane_test.yaml 의 coast_enable 줄(12-11 sed)은 봐 줌
st=0
for f in $FILES; do
  if [ ! -f "$P/base/$f" ]; then
    if [ -f "$WS/src/$f" ] && ! cmp -s "$P/new/$f" "$WS/src/$f"; then echo "!! $f 가 Jetson 에 이미 다른 내용으로 있음"; st=2; fi
    continue; fi
  if cmp -s "$P/new/$f" "$WS/src/$f"; then continue; fi
  if ! diff -q <(grep -v 'coast_enable' "$P/base/$f") <(grep -v 'coast_enable' "$WS/src/$f") >/dev/null; then
    echo "!! $f 가 기준본과 다름"; diff "$P/base/$f" "$WS/src/$f" | head -15; st=2; fi
done
[ $st = 0 ] || { echo "-> 아무것도 안 바꾸고 중단. 이 출력 그대로 Claude 에 보내 주세요"; exit 2; }
echo "기준본 확인 OK"
# 2) 백업 (src 전체)
mkdir -p $BAK && cp -a $WS/src $BAK/ && echo "백업: $BAK"
# 3) 적용
for f in $FILES; do mkdir -p "$(dirname "$WS/src/$f")"; cp "$P/new/$f" "$WS/src/$f"; done
# 4) 빌드
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS
nice -n 10 colcon build --symlink-install --packages-select tt02_lane_follow tt02_mission_test 2>&1 | tail -4
echo "--- 들어간 값 ---"
grep -nE "^    (v_set|v_min|v_steer|ki_us|i_max_us|coast_enable|coast_step_k|coast_step_min_us|v_max_cmd):" $WS/src/tt02_lane_follow/config/lane_test.yaml | cut -c1-60
grep -nE "^    (v_avoid|v_avoid_min|v_avoid_mode):" $WS/src/tt02_mission_test/config/avoid.yaml | cut -c1-60
grep -nE "^    (v_slow_ratio|pre_slow_s|pre_slow_frac|v_slow_min|protect_signal_wait):" $WS/src/tt02_mission_test/config/mission.yaml | cut -c1-60
echo "되돌리기: bash <(git -C ~/tt02_ws show origin/$BR:integrate_1210/deploy/rollback_1210.sh) $BAK"
