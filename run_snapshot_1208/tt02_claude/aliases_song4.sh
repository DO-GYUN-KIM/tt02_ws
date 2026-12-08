# 12-08 song4 워크스페이스용 명령: aliases_song3.sh 를 복사해 song3 -> song4, s3XXX -> s4XXX 로 바꾼 것
#   ~/tt02_ws_song4 = ~/tt02_ws_song3 의 src 복사본 (12-08 도균 "회피까지는 그대로 하고 지금 상황 옮겨서 다른 워크스페이스 파자")
#   예) s4lane, s4PWM_lane_run, s4avoid, s4park, s4env, s4stop ...   (t2XXX = song2, s3XXX = song3 그대로)
# .bashrc 에는 안 넣음. 쓸 때: source ~/tt02_claude/aliases_song4.sh  (aliases.sh, aliases_song3.sh 가 이미 불린 터미널에서)
# 녹화: s4XXX 녹화는 ~/tt02_claude/bags_song4
type t2env >/dev/null 2>&1 || { echo "!! t2 명령이 없습니다. aliases.sh 를 먼저 불러야 합니다"; return 1 2>/dev/null || exit 1; }
T2_WS_SONG4=~/tt02_ws_song4
T2_BAGS_SONG4=~/tt02_claude/bags_song4
mkdir -p $T2_BAGS_SONG4
for _f in $(compgen -A function | grep '^t2'); do
  eval "s4${_f#t2}() { local T2_WS=\$T2_WS_SONG4 T2_BAGS=\$T2_BAGS_SONG4; $_f \"\$@\"; }"
done
unset _f
s4() { s4PWM_lane_run "$@"; }   # s4 = song4 차선 실주행 (PWM, 진행 y 확인은 그대로)
s4view() ( s4env > /dev/null || exit 1; exec python3 ~/tt02_claude/tools/lane_view.py; )   # song4 차선 인식 화면 (읽기 전용)
# ---- s4avoid 는 실주행, 계산만(PWM 없음)은 s4avoid_dry ----
eval "s4avoid_dry() $(declare -f s4avoid | tail -n +2)"
s4avoid()     { s4PWM_avoid_run "$@"; }        # 회피 실주행 (진행 y 확인은 그대로)
# ---- 속도 빠른 판 (12-08 song4 전용): ~/tt02_claude/fast_song4/fast.yaml (lane_follow 만). aliases_song3_fast.sh 필요 없음 ----
#   T2_FAST4_ON 이 켜지면 lane_test / mission_test launch 를 fast_song4/*_fast.launch.py 로 바꿔 켬 (아래 ros2() 에서 _s4fast4_ros2 를 거침)
#   되돌리기: aliases_song4.sh.bak_pre_fast_1208
T2_FAST_DIR_SONG4=~/tt02_claude/fast_song4
s4lane_fast()          { local T2_FAST4_ON=1; s4lane "$@" fast; }
s4avoid_fast()         { local T2_FAST4_ON=1; s4avoid_dry "$@" fast; }   # PWM 없음
s4PWM_lane_run_fast()  { local T2_FAST4_ON=1; s4PWM_lane_run "$@" fast; }
s4PWM_avoid_run_fast() { local T2_FAST4_ON=1; s4PWM_avoid_run "$@" fast; }
s4fast()      { s4PWM_lane_run_fast "$@"; }    # 차선 실주행 빠른 판 (fast_song4/fast.yaml)
s4avoidfast() { s4PWM_avoid_run_fast "$@"; }   # 회피 실주행 빠른 판 (fast_song4/fast.yaml, lane_follow 만)
# ---- 새 주차 코드 song4 사본 ~/tt02_ws_song4/parking_hardcoded — 관찰 모드 ----
#   엔진(models/parking_trial_v1_fp16.engine)은 복사 안 함 (12-08 복사 때 song3 에서 빌드 중이었음). 따로 넣어야 s4park2run 이 돎
S4P2_DIR=~/tt02_ws_song4/parking_hardcoded
S4P2_PY=~/parking_hardcoded_v1/.venv-trial/bin/python3
s4park2() (   # 터미널 2: 인식 + 제어(관찰) + 녹화. Ctrl+C 로 같이 끔. 뒤에 붙인 말은 녹화 이름 태그
  s4env > /dev/null || exit 1
  ps -ef | grep -v grep | grep -q 'parking_perception_node\|parking_controller_node' && { echo "!! 새 주차 노드가 이미 켜져 있음"; exit 1; }
  echo "== 센서 확인 (4초)"; _t2check_sens || { echo "!! 센서가 다 안 나옴. 터미널 1에서 s4sens"; exit 1; }
  cd $S4P2_DIR || exit 1
  tag=""; for a in "$@"; do tag="${tag}_$a"; done
  name=park2_obs_$(date +%m%d_%H%M%S)$tag; mkdir -p $T2_BAGS_SONG4
  cp hardcoded_config.json $T2_BAGS_SONG4/${name}_hardcoded_config.json
  $S4P2_PY parking_perception_node.py --ros-args --params-file parking_trial.yaml > $T2_BAGS_SONG4/${name}_perception.log 2>&1 & ppid=$!
  $S4P2_PY parking_controller_node.py > $T2_BAGS_SONG4/${name}_controller.log 2>&1 & cpid=$!
  ros2 bag record -o $T2_BAGS_SONG4/$name /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz /tf_static \
    /parking_trial/detections /parking_trial/status /parking_trial/control_status /parking_trial/candidate_cmd \
    /parking_trial/overlay/compressed /rosout > $T2_BAGS_SONG4/${name}_rec.log 2>&1 & rpid=$!
  trap ':' INT
  sleep 8
  for x in "$ppid 인식" "$cpid 제어" "$rpid 녹화"; do set -- $x; kill -0 $1 2>/dev/null || echo "!! $2 가 죽음: $T2_BAGS_SONG4/${name}_*.log"; done
  echo "== 새 주차 관찰 모드 켜짐 (차 안 움직임). 녹화 $T2_BAGS_SONG4/$name"
  echo "   다른 터미널: s4park2st (상태)  s4park2view (화면)  s4park2arm  s4park2go (continue)  s4park2reset  s4park2abort"
  echo "   끄기: 여기서 Ctrl+C"
  wait $ppid $cpid
  kill -INT $ppid $cpid 2>/dev/null; kill -TERM $rpid 2>/dev/null; wait 2>/dev/null
  echo; echo "== 저장: $T2_BAGS_SONG4/$name (로그 ${name}_perception.log, ${name}_controller.log)"
)
_s4p2srv() ( s4env > /dev/null && ros2 service call /parking_trial/$1 std_srvs/srv/Trigger '{}' | tail -1; )
s4park2arm()   { _s4p2srv arm; }
s4park2go()    { _s4p2srv continue; }
s4park2reset() { _s4p2srv reset; }
s4park2abort() { _s4p2srv abort; }
s4park2st() (   # 상태 한 줄씩 (state, 이유, 거리, 센서, 흰띠/P/T자)
  s4env > /dev/null || exit 1
  ros2 topic echo --no-daemon /parking_trial/control_status std_msgs/msg/String --field data | python3 -u -c "
import sys,json
for l in sys.stdin:
    l=l.strip()
    if not l.startswith('{'):continue
    try:d=json.loads(l)
    except Exception:continue
    v=d.get('vision') or {}
    print(f\"{d.get('state')} | {d.get('reason','')} | dist {d.get('distance_m',0):.3f} stage {d.get('stage_distance_m',0):.3f} | sens {d.get('sensors_healthy')} enc_err {d.get('encoder_fault')} lidar_blk {d.get('lidar_guard_blocked')} | stripe {v.get('stripe_present')} P {v.get('sign_present')} pair {v.get('pair_valid')} aligned {v.get('aligned')} | {d.get('vision_error') or ''}\")
"
)
s4park2view() ( s4env > /dev/null || exit 1; exec ros2 run rqt_image_view rqt_image_view /parking_trial/overlay/compressed; )
# ---- 새 주차 실주행: s4park2run (y 확인). 센서는 s4sens 로 먼저 ----
#   설정 hardcoded_config.live.json (song3 에서 복사: 검증 7항목 true 는 사용자 요청으로 켠 것, 현장 검증 아님)
#   제어기 /parking_trial/cmd -> /drive_auto -> cmd_mux -> drive (PWM). 비상: s4park2abort. 주차 노드가 죽으면 drive timeout 0.3 s 로 중립.
s4park2run() (
  s4env > /dev/null || exit 1
  p=$(ps -ef | grep -Ei 'drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|avoid_node|park_run_node|parking_perception_node|parking_controller_node' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/주차 노드가 있습니다 (s4stop):"; echo "$p" | awk '{print "   " $2, $NF}'; exit 1; }
  [ -s $S4P2_DIR/models/parking_trial_v1_fp16.engine ] || { echo "!! 엔진 없음: $S4P2_DIR/models/parking_trial_v1_fp16.engine"; exit 1; }
  echo "== 센서 확인 (4초)"; _t2check_sens || { echo "!! 센서가 다 안 나옴. 터미널 1에서 s4sens"; exit 1; }
  echo "!! 실제 PWM: 새 주차 실주행. 바퀴가 돌아 차가 달립니다 (arm 후, 흰 띠+P 가 보이고 s4park2go 할 때)"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  cd $S4P2_DIR || exit 1
  CFG=$S4P2_DIR/hardcoded_config.live.json; BR=$T2_WS_SONG4/install/tt02_bringup/share/tt02_bringup/config
  tag=""; for a in "$@"; do tag="${tag}_$a"; done
  name=park2_run_$(date +%m%d_%H%M%S)$tag; mkdir -p $T2_BAGS_SONG4; L=$T2_BAGS_SONG4/$name
  cp $CFG ${L}_hardcoded_config.live.json
  ros2 run tt02_drive drive_node --ros-args --params-file $BR/tt02.yaml --params-file $BR/vehicle.yaml -p dry_run:=false > ${L}_drive.log 2>&1 & dpid=$!
  ros2 run tt02_drive cmd_mux_node --ros-args --params-file $BR/tt02.yaml > ${L}_mux.log 2>&1 & mpid=$!
  $S4P2_PY parking_perception_node.py --ros-args --params-file parking_trial.yaml -p features_config:=$CFG > ${L}_perception.log 2>&1 & ppid=$!
  $S4P2_PY parking_controller_node.py --ros-args -p config:=$CFG -p enable:=true -r /parking_trial/cmd:=/drive_auto > ${L}_controller.log 2>&1 & cpid=$!
  ros2 bag record -o $L /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz /tf_static \
    /parking_trial/detections /parking_trial/status /parking_trial/control_status /parking_trial/candidate_cmd \
    /parking_trial/overlay/compressed /drive_auto /drive /drive/output_us /estop /rosout > ${L}_rec.log 2>&1 & rpid=$!
  trap ':' INT
  sleep 8
  for x in "$dpid drive" "$mpid mux" "$ppid 인식" "$cpid 제어" "$rpid 녹화"; do set -- $x; kill -0 $1 2>/dev/null || echo "!! $2 가 죽음: ${L}_*.log"; done
  echo "== 새 주차 실주행 대기 (DISARMED). 녹화 $L"
  echo "   순서: 차를 흰 띠+P 앞에 세움 -> s4park2arm -> (PAUSED 되면) s4park2go -> 구간마다 PAUSED 에서 s4park2go"
  echo "   상태 s4park2st / 화면 s4park2view / 멈춤 s4park2abort (다시 하려면 s4park2reset -> s4park2arm)"
  echo "   끄기: 여기서 Ctrl+C"
  wait $cpid
  kill -INT $cpid $ppid 2>/dev/null; sleep 0.5; kill -INT $mpid $dpid 2>/dev/null; kill -TERM $rpid 2>/dev/null; wait 2>/dev/null
  echo; echo "== 저장: $L"
)
# ---- 12-08 갈림길: song4 회피 launch 에 fork:=true 붙이기 (도균 승인) ----
#   s4avoid / s4avoid_dry / s4PWM_avoid_steer / s4PWM_avoid_run / s4*avoid*fast / s4avoidbag 전부.
#   T2_WS 가 song4 이고 mission_test.launch.py mission:=avoid 일 때만 붙임 (t2/s3, 차선·주차는 그대로). fork:= 를 직접 주면 그 값.
#   _t2go 는 안 고침. 앞에 있던 ros2() (fast 판) 는 그대로 이어서 부름. 되돌리기: aliases_song4.sh.bak_pre_fork_1208
if ! declare -f ros2 2>/dev/null | grep -q _s4fork_mark; then
  if declare -f ros2 >/dev/null 2>&1; then eval "_s4fork_prev_ros2() $(declare -f ros2 | tail -n +2)"; else _s4fork_prev_ros2() { command ros2 "$@"; }; fi
fi
_s4fast4_ros2() {   # song4 fast 판: T2_FAST4_ON 일 때만 launch 를 fast_song4 로 바꿈. 아니면 앞의 ros2 그대로
  if [ -n "$T2_FAST4_ON" ] && [ "$1" = launch ]; then
    local k=""
    case "$2 $3" in
      "tt02_lane_follow lane_test.launch.py") k=lane;;
      "tt02_mission_test mission_test.launch.py") k=mission;;
    esac
    if [ -n "$k" ]; then
      shift 3
      echo "== song4 속도 fast 판 (값: $T2_FAST_DIR_SONG4/fast.yaml)"; grep -E '^  [a-z_]+:' $T2_FAST_DIR_SONG4/fast.yaml | sed 's/^/   /'
      [ -n "$name" ] && [ -n "$T2_BAGS" ] && cp $T2_FAST_DIR_SONG4/fast.yaml $T2_BAGS/${name}_fast.yaml
      command ros2 launch $T2_FAST_DIR_SONG4/${k}_fast.launch.py "$@"; return
    fi
  fi
  _s4fork_prev_ros2 "$@"
}
ros2() {
  : _s4fork_mark
  if [ "$1 $2 $3" = "launch tt02_mission_test mission_test.launch.py" ] && [ -n "$T2_WS_SONG4" ] && [ "$T2_WS" = "$T2_WS_SONG4" ] \
     && [[ " $* " == *" mission:=avoid "* ]] && [[ " $* " != *" fork:="* ]]; then
    echo "== song4 갈림길 켬: fork:=true (det:=true 기본, avoid.yaml fork_goal 사용)"
    _s4fast4_ros2 "$@" fork:=true; return
  fi
  _s4fast4_ros2 "$@"
}
# ---- 12-08 엔코더 stamp 수정: song4 녹화에만 /encoder/state 추가 ----
#   공용 rec_topics.txt (t2/s3 도 씀) 는 안 고침. T2_WS 가 song4 일 때만 _t2topics 뒤에 붙임. 되돌리기: aliases_song4.sh.bak_pre_encstamp_1208
if ! declare -f _t2topics 2>/dev/null | grep -q _s4encst_mark; then
  eval "_s4encst_prev_t2topics() $(declare -f _t2topics | tail -n +2)"
  _t2topics() {
    : _s4encst_mark
    local t; t=$(_s4encst_prev_t2topics)
    if [ -n "$T2_WS_SONG4" ] && [ "$T2_WS" = "$T2_WS_SONG4" ] && [[ " $t " != *" /encoder/state "* ]]; then t="$t /encoder/state"; fi
    echo "$t"
  }
fi
