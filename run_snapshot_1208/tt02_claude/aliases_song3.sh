# 12-04 song3 시험 워크스페이스용 명령: t2XXX 와 같은 일을 ~/tt02_ws_song3 에서 하는 s3XXX
#   예) s3lane, s3PWM_lane_run, s3park, s3env, s3stop ...   (t2XXX 는 그대로 song2)
# aliases.sh 를 고치지 않고, 불러올 때 있는 t2 함수마다 s3 함수를 자동으로 만든다.
# local 이라 그 명령이 도는 동안만 T2_WS 가 song3 이고, 끝나면 터미널은 다시 song2.
# (s3env 는 song3 install 을 이 터미널에 source 한다. 그 뒤의 ros2 명령은 song3 환경)
# aliases.sh 다음에 불러야 함 (.bashrc).
# 녹화도 따로: s3XXX 녹화는 ~/tt02_claude/bags_song3 (t2XXX 는 그대로 ~/tt02_claude/bags)
T2_WS_SONG3=~/tt02_ws_song3
T2_BAGS_SONG3=~/tt02_claude/bags_song3
mkdir -p $T2_BAGS_SONG3
for _f in $(compgen -A function | grep '^t2'); do
  eval "s3${_f#t2}() { local T2_WS=\$T2_WS_SONG3 T2_BAGS=\$T2_BAGS_SONG3; $_f \"\$@\"; }"
done
unset _f
s3() { s3PWM_lane_run "$@"; }   # 12-04: s3 = song3 차선 실주행 (PWM, 진행 y 확인은 그대로)
s3view() ( s3env > /dev/null || exit 1; exec python3 ~/tt02_claude/tools/lane_view.py; )   # 12-04: song3 차선 인식 화면 (읽기 전용). s3lane 등을 켠 뒤 다른 터미널에서
# ---- 12-07 도균: 짧은 이름. s3avoid 는 이제 실주행, 예전 계산만(PWM 없음)은 s3avoid_dry ----
eval "s3avoid_dry() $(declare -f s3avoid | tail -n +2)"
s3avoid()     { s3PWM_avoid_run "$@"; }        # 회피 실주행 (진행 y 확인은 그대로)
[ -f ~/tt02_claude/aliases_song3_fast.sh ] && source ~/tt02_claude/aliases_song3_fast.sh   # 속도 빠른 판
s3fast()      { s3PWM_lane_run_fast "$@"; }    # 차선 실주행 빠른 판 (fast.yaml)
s3avoidfast() { s3PWM_avoid_run_fast "$@"; }   # 회피 실주행 빠른 판 (fast.yaml)
# ---- 12-08 새 주차 코드 (parking_hardcoded_v1 의 song3 사본 ~/tt02_ws_song3/parking_hardcoded) — 관찰 모드만 ----
#   enable 을 넘기지 않음 = /parking_trial/candidate_cmd 만 냄. /parking_trial/cmd 도 drive mux 에 연결 안 돼 있음 -> 차 안 움직임.
#   기존 주차(s3park, park_run_node)는 그대로. 센서는 s3sens 로 먼저 켬 (카메라·엔코더·LiDAR).
#   python = 원본 폴더 venv (onnxruntime 는 import 만, 추론은 TensorRT 엔진)
S3P2_DIR=~/tt02_ws_song3/parking_hardcoded
S3P2_PY=~/parking_hardcoded_v1/.venv-trial/bin/python3
s3park2() (   # 터미널 2: 인식 + 제어(관찰) + 녹화. Ctrl+C 로 같이 끔. 뒤에 붙인 말은 녹화 이름 태그
  s3env > /dev/null || exit 1
  ps -ef | grep -v grep | grep -q 'parking_perception_node\|parking_controller_node' && { echo "!! 새 주차 노드가 이미 켜져 있음"; exit 1; }
  echo "== 센서 확인 (4초)"; _t2check_sens || { echo "!! 센서가 다 안 나옴. 터미널 1에서 s3sens"; exit 1; }
  cd $S3P2_DIR || exit 1
  tag=""; for a in "$@"; do tag="${tag}_$a"; done
  name=park2_obs_$(date +%m%d_%H%M%S)$tag; mkdir -p $T2_BAGS_SONG3
  cp hardcoded_config.json $T2_BAGS_SONG3/${name}_hardcoded_config.json
  $S3P2_PY parking_perception_node.py --ros-args --params-file parking_trial.yaml > $T2_BAGS_SONG3/${name}_perception.log 2>&1 & ppid=$!
  $S3P2_PY parking_controller_node.py > $T2_BAGS_SONG3/${name}_controller.log 2>&1 & cpid=$!
  ros2 bag record -o $T2_BAGS_SONG3/$name /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz /tf_static \
    /parking_trial/detections /parking_trial/status /parking_trial/control_status /parking_trial/candidate_cmd \
    /parking_trial/overlay/compressed /rosout > $T2_BAGS_SONG3/${name}_rec.log 2>&1 & rpid=$!
  trap ':' INT
  sleep 8
  for x in "$ppid 인식" "$cpid 제어" "$rpid 녹화"; do set -- $x; kill -0 $1 2>/dev/null || echo "!! $2 가 죽음: $T2_BAGS_SONG3/${name}_*.log"; done
  echo "== 새 주차 관찰 모드 켜짐 (차 안 움직임). 녹화 $T2_BAGS_SONG3/$name"
  echo "   다른 터미널: s3park2st (상태)  s3park2view (화면)  s3park2arm  s3park2go (continue)  s3park2reset  s3park2abort"
  echo "   끄기: 여기서 Ctrl+C"
  wait $ppid $cpid
  kill -INT $ppid $cpid 2>/dev/null; kill -TERM $rpid 2>/dev/null; wait 2>/dev/null
  echo; echo "== 저장: $T2_BAGS_SONG3/$name (로그 ${name}_perception.log, ${name}_controller.log)"
)
_s3p2srv() ( s3env > /dev/null && ros2 service call /parking_trial/$1 std_srvs/srv/Trigger '{}' | tail -1; )
s3park2arm()   { _s3p2srv arm; }
s3park2go()    { _s3p2srv continue; }
s3park2reset() { _s3p2srv reset; }
s3park2abort() { _s3p2srv abort; }
s3park2st() (   # 상태 한 줄씩 (state, 이유, 거리, 센서, 흰띠/P/T자)
  s3env > /dev/null || exit 1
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
s3park2view() ( s3env > /dev/null || exit 1; exec ros2 run rqt_image_view rqt_image_view /parking_trial/overlay/compressed; )
# ---- 12-08 새 주차 실주행: s3park2run (y 확인). 센서는 s3sens 로 먼저 ----
#   설정 hardcoded_config.live.json (사용자 요청으로 검증 7항목 true). 12-08 17시: 열린 루프 0.30(1680 µs)은 출발 못 함
#   -> drive speed_loop:=true (출발 킥) + speed 0.15 이름표 = 목표 60 Hz, 약 0.21 m/s
#   제어기 /parking_trial/cmd -> /drive_auto 로 바꿔 붙임 -> cmd_mux -> drive (PWM). 차선 노드는 안 켬.
#   step_mode: 구간마다 서고 s3park2go 해야 다음 구간. 수동 개입: teleop(drive_teleop)이 우선, 비상: s3park2abort
#   주차 노드가 죽으면 drive timeout 0.3 s 로 중립.
s3park2run() (
  s3env > /dev/null || exit 1
  p=$(ps -ef | grep -Ei 'drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|avoid_node|park_run_node|parking_perception_node|parking_controller_node' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/주차 노드가 있습니다 (s3stop):"; echo "$p" | awk '{print "   " $2, $NF}'; exit 1; }
  [ -s $S3P2_DIR/models/parking_trial_v1_fp16.engine ] || { echo "!! 엔진 없음: $S3P2_DIR/models/parking_trial_v1_fp16.engine"; exit 1; }
  echo "== 센서 확인 (4초)"; _t2check_sens || { echo "!! 센서가 다 안 나옴. 터미널 1에서 s3sens"; exit 1; }
  echo "!! 실제 PWM: 새 주차 실주행. 바퀴가 돌아 차가 달립니다 (arm 후, 흰 띠+P 가 보이고 s3park2go 할 때)"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  cd $S3P2_DIR || exit 1
  CFG=$S3P2_DIR/hardcoded_config.live.json; BR=$T2_WS_SONG3/install/tt02_bringup/share/tt02_bringup/config
  tag=""; for a in "$@"; do tag="${tag}_$a"; done
  name=park2_run_$(date +%m%d_%H%M%S)$tag; mkdir -p $T2_BAGS_SONG3; L=$T2_BAGS_SONG3/$name
  cp $CFG ${L}_hardcoded_config.live.json
  ros2 run tt02_drive drive_node --ros-args --params-file $BR/tt02.yaml --params-file $BR/vehicle.yaml -p dry_run:=false -p speed_loop:=true > ${L}_drive.log 2>&1 & dpid=$!
  ros2 run tt02_drive cmd_mux_node --ros-args --params-file $BR/tt02.yaml > ${L}_mux.log 2>&1 & mpid=$!
  $S3P2_PY parking_perception_node.py --ros-args --params-file parking_trial.yaml -p features_config:=$CFG > ${L}_perception.log 2>&1 & ppid=$!
  $S3P2_PY parking_controller_node.py --ros-args -p config:=$CFG -p enable:=true -r /parking_trial/cmd:=/drive_auto > ${L}_controller.log 2>&1 & cpid=$!
  ros2 bag record -o $L /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz /tf_static \
    /parking_trial/detections /parking_trial/status /parking_trial/control_status /parking_trial/candidate_cmd \
    /parking_trial/overlay/compressed /drive_auto /drive /drive/output_us /drive/speed_loop /estop /rosout > ${L}_rec.log 2>&1 & rpid=$!
  trap ':' INT
  sleep 8
  for x in "$dpid drive" "$mpid mux" "$ppid 인식" "$cpid 제어" "$rpid 녹화"; do set -- $x; kill -0 $1 2>/dev/null || echo "!! $2 가 죽음: ${L}_*.log"; done
  echo "== 새 주차 실주행 대기 (DISARMED). 녹화 $L"
  echo "   순서: 차를 흰 띠+P 앞에 세움 -> s3park2arm -> (PAUSED 되면) s3park2go -> 구간마다 PAUSED 에서 s3park2go"
  echo "   상태 s3park2st / 화면 s3park2view / 멈춤 s3park2abort (다시 하려면 s3park2reset -> s3park2arm)"
  echo "   끄기: 여기서 Ctrl+C"
  wait $cpid
  kill -INT $cpid $ppid 2>/dev/null; sleep 0.5; kill -INT $mpid $dpid 2>/dev/null; kill -TERM $rpid 2>/dev/null; wait 2>/dev/null
  echo; echo "== 저장: $L"
)
