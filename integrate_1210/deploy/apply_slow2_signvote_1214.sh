#!/bin/bash
# 12-14 두 가지를 한 번에 넣음 (tt02_mission_test 파일만):
#  1) 12-12 밤 도균 서행 규칙: 감속(2)(4) 선 진입 >= 0.75 m/s 면 0.40, 아니면 0.30. 서행(9) 0.40 고정. 선 앞 미리 감속 끔.
#     끄기: mission.yaml v_slow_split 0.0 / v_slow_zone9 -1.0 / pre_slow_s 1.0
#  2) 해제 표지판을 서행으로 잘못 읽는 것 막기 (표지판 한 장 투표). 끄기: mission.yaml sign_vote_classes: ['']
# Jetson 이 apply_speed_1212 상태(서행 규칙 전) 이든 apply_slow2_1212 넣은 뒤든 받음. 그 밖이면 아무것도 안 바꾸고 멈춤.
# 사용: cd ~/tt02_ws && git fetch -q origin claude/project-thread-g49vh6 && bash <(git show origin/claude/project-thread-g49vh6:integrate_1210/deploy/apply_slow2_signvote_1214.sh)
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/project-thread-g49vh6
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_signvote_1214_${STAMP}
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단 (s5stop 뒤 다시)"; exit 1; fi
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/slow2_1212 integrate_1210/signvote_1214 | tar -x -C $NEW
P=$NEW/integrate_1210
FILES=$(cd $P/signvote_1214/new && find . -type f | sed 's|^\./||' | sort)
echo "--- 바뀌는 파일 ---"; echo "$FILES"
st=0
for f in $FILES; do
  J="$WS/src/$f"
  if [ ! -f "$J" ]; then
    [ -f "$P/slow2_1212/base/$f" ] && { echo "!! $f 가 Jetson 에 없음"; st=2; }
    continue; fi
  cmp -s "$P/signvote_1214/new/$f" "$J" && continue
  for B in "$P/slow2_1212/base/$f" "$P/slow2_1212/new/$f"; do
    [ -f "$B" ] && diff -q <(grep -v 'coast_enable' "$B") <(grep -v 'coast_enable' "$J") >/dev/null && continue 2
  done
  echo "!! $f 가 기준본(서행 규칙 전/후)과 다름"; diff "$P/slow2_1212/new/$f" "$J" | head -15; st=2
done
[ $st = 0 ] || { echo "-> 아무것도 안 바꾸고 중단. 이 출력 그대로 Claude 에 보내 주세요"; exit 2; }
echo "기준본 확인 OK"
mkdir -p $BAK && cp -a $WS/src $BAK/ && echo "백업: $BAK"
for f in $FILES; do mkdir -p "$(dirname "$WS/src/$f")"; cp "$P/signvote_1214/new/$f" "$WS/src/$f"; done
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS
nice -n 10 colcon build --symlink-install --packages-select tt02_mission_test 2>&1 | tail -4
echo "--- 들어간 값 ---"
grep -nE "^    (v_slow_split|v_slow_hi|v_slow_lo|v_slow_zone9|pre_slow_s|sign_vote_classes):" $WS/src/tt02_mission_test/config/mission.yaml | cut -c1-70
echo "되돌리기: bash <(git -C ~/tt02_ws show origin/$BR:integrate_1210/deploy/rollback_1210.sh) $BAK"
