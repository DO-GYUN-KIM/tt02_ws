#!/bin/bash
# 12-12 밤 도균 "0.75 이상 0.4 미만 0.3": 서행(2)(4) 상한 = 선에서 진입 속도 >= 0.75 이면 0.40, 아니면 0.30. 서행(9) = 0.40 고정. 선 앞 미리 감속 끔.
# apply_speed_1212.sh 가 들어간 Jetson 위에 넣음 (tt02_mission_test 6개 파일). 끄기: mission.yaml v_slow_split 0.0 / v_slow_zone9 -1.0 / pre_slow_s 1.0
# 사용: cd ~/tt02_ws && git fetch -q origin claude/project-thread-l7bk3n && bash <(git show origin/claude/project-thread-l7bk3n:integrate_1210/deploy/apply_slow2_1212.sh)
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/project-thread-l7bk3n
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_slow2_1212_${STAMP}
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단 (s5stop 뒤 다시)"; exit 1; fi
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/slow2_1212 | tar -x -C $NEW; P=$NEW/integrate_1210/slow2_1212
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
nice -n 10 colcon build --symlink-install --packages-select tt02_mission_test 2>&1 | tail -4
echo "--- 들어간 값 ---"
grep -nE "^    (v_slow_split|v_slow_hi|v_slow_lo|v_slow_zone9|pre_slow_s|v_slow_ratio|v_slow_min):" $WS/src/tt02_mission_test/config/mission.yaml | cut -c1-60
grep -n '"cap": "v_slow9"' $WS/src/tt02_mission_test/config/mission.yaml | cut -c1-60
echo "되돌리기: bash <(git -C ~/tt02_ws show origin/$BR:integrate_1210/deploy/rollback_1210.sh) $BAK"
