#!/bin/bash
# 12-12 도균 "총 여섯 제슨에 넣자": GPT 검수 수정 01·05·06·08·10 (켜짐) + 07 신호대기 보호 (꺼짐 = 예전 동작).
# 바뀌는 파일 7개 (tt02_mission_test 만). Jetson 에 12-12 서행 변경이 들어갔는지 먼저 보고 맞는 판을 넣음.
# 사용: cd ~/tt02_ws && git fetch -q origin claude/gpt6-1212 && bash <(git show origin/claude/gpt6-1212:integrate_1210/deploy/apply_gpt6_1212.sh)
set -euo pipefail
WS=~/tt02_ws_song5
BR=claude/gpt6-1212
STAMP=$(date +%H%M%S)
BAK=~/tt02_ws_song5_bak_gpt6_1212_${STAMP}
FILES="tt02_mission_test/config/avoid.yaml tt02_mission_test/config/mission.yaml tt02_mission_test/tt02_mission_test/avoid_node.py tt02_mission_test/tt02_mission_test/box_det_node.py tt02_mission_test/tt02_mission_test/lane_heading.py tt02_mission_test/tt02_mission_test/mission_sm_node.py tt02_mission_test/tt02_mission_test/sm_core.py"
SHARED="tt02_mission_test/config/mission.yaml tt02_mission_test/tt02_mission_test/mission_sm_node.py tt02_mission_test/tt02_mission_test/sm_core.py"
if ps -ef | grep -Ei 'ros2 bag record|race.launch|drive_node|pwm' | grep -v grep; then
  echo "주행/녹화 중 -> 중단"; exit 1; fi
echo "--- 지금 Jetson 상태 ---"
ls -d ~/tt02_ws_song5_bak_* 2>/dev/null || echo "(백업 폴더 없음)"
cd ~/tt02_ws && git fetch -q origin $BR
NEW=$(mktemp -d); git archive origin/$BR integrate_1210/gpt6_1212 | tar -x -C $NEW; P=$NEW/integrate_1210/gpt6_1212
same() { cmp -s "$1" "$2"; }
# 1) 서행 변경 들어갔는지: sm_core.py 로 판단
SM=tt02_mission_test/tt02_mission_test/sm_core.py
if same $WS/src/$SM $P/gpt_slow/$SM || same $WS/src/$SM $P/gpt_orig/$SM; then
  echo "이미 GPT 수정이 들어가 있음 -> 할 일 없음"; exit 0
elif same $WS/src/$SM $P/base_slow/$SM; then STATE=slow; echo "서행 변경(12-12) 들어가 있음 -> 합친 판 넣음"
elif same $WS/src/$SM $P/base_orig/$SM; then STATE=orig; echo "서행 변경 안 들어가 있음 -> GPT 수정만 넣음 (서행은 그대로)"
else echo "!! sm_core.py 가 아는 판과 다름 -> 중단"; diff $P/base_orig/$SM $WS/src/$SM | head -20; exit 2; fi
# 2) 파일마다 기준본과 같은지 (Jetson 에서 따로 고친 것 덮어쓰기 방지)
for f in $FILES; do
  b=$P/base_orig/$f; case " $SHARED " in *" $f "*) [ $STATE = slow ] && b=$P/base_slow/$f;; esac
  if ! same "$b" "$WS/src/$f"; then echo "!! $f 가 기준본과 다름 -> 중단"; diff "$b" "$WS/src/$f" | head -20; exit 2; fi
done
echo "기준본 확인 OK (7개)"
# 3) 백업 (src 전체)
mkdir -p $BAK && cp -a $WS/src $BAK/ && echo "백업: $BAK"
# 4) 적용
for f in $FILES; do
  s=$P/gpt_orig/$f; case " $SHARED " in *" $f "*) [ $STATE = slow ] && s=$P/gpt_slow/$f;; esac
  cp "$s" "$WS/src/$f"; done
# 5) 빌드
set +u; source /opt/ros/jazzy/setup.bash; set -u; cd $WS
nice -n 10 colcon build --symlink-install --packages-select tt02_mission_test 2>&1 | tail -5
echo "--- 들어간 스위치 ---"
grep -nE "heading_recheck_now|fix_fork_transition|fork_arrival_ratio|merge_speed_signs|speed_sign_iou" $WS/src/tt02_mission_test/config/avoid.yaml
grep -nE "speed_stamp_only|fix_signal_stop|protect_signal_wait" $WS/src/tt02_mission_test/config/mission.yaml
echo "건마다 끄기: yaml 의 해당 스위치 false 후 race.launch 다시 시작"
echo "되돌리기: bash <(git -C ~/tt02_ws show origin/$BR:integrate_1210/deploy/rollback_1210.sh) $BAK"
