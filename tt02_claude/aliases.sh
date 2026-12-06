# TT-02 짧은 명령 모음 (2026-11-30). ~/.bashrc 에서 source 함.  목록 보기: t2help
# 이름 규칙: t2* = PWM 없음(안전) / t2PWM_* = 실제 PWM 출력(바퀴가 돎, 실행 전 y 확인)
T2_WS=~/tt02_ws_song2
T2_BAGS=~/tt02_claude/bags

t2env() {   # ROS 환경 + 도메인 42
  source /opt/ros/jazzy/setup.bash && source $T2_WS/install/setup.bash && export ROS_DOMAIN_ID=42
}
t2help() {
  cat <<'H'
 t2env        ROS 환경 불러오기 (아래 명령은 알아서 불러옴)
 t2ps         남은 주행/센서/녹화 프로세스 보기
 t2enc        엔코더 (2상)                     [터미널 1]
 t2cam        카메라만                          [터미널 2]
 t2lidar      LiDAR                             [터미널 3]
 t2check      카메라/LiDAR/엔코더 Hz 확인 (각 3초)
 t2rec lo     녹화 시작 (이름 자동: man_MMDD_HHMMSS_lo). Ctrl+C로 저장  [터미널 4]
 t2recinfo    마지막 녹화 정보 (ros2 bag info)
 t2encmeter   엔코더 거리 측정 도구 (PWM 없음)
 t2stop       센서·녹화·주행 노드 정지 (목록 보여 주고 y 확인)
 t2lane       학습 차선(trt_seg)+추종+drive dry_run (PWM 없음)   [터미널 2, t2cam 대신]
 t2lanecheck  학습 차선 Hz·처리 ms·조향 확인
 t2PWM_lane_steer !! 학습 차선 조향만 (속도 0, 바퀴 띄움) — y 확인
 t2PWM_lane_run   !! 학습 차선 자율 주행 (스로틀 포함) — y 확인
 t2PWM_drive  !! drive 실제 출력 (차선 없이, 바퀴 띄우고) — y 확인
 t2PWM_teleop !! 키보드로 스로틀 µs 직접 (t2PWM_drive와 함께) — y 확인
H
}
t2ps() {
  ps -ef | grep -Ei 'drive_node|teleop|lane_|encoder_node|sllidar|usb_cam|ros2 bag|cmd_mux|pololu|pwm' | grep -v grep || echo "(없음)"
}
t2enc()   { t2env && ros2 run tt02_drive encoder_node; }
t2cam()   { t2env && ros2 launch tt02_lane_follow lane_test.launch.py lane:=false; }
t2lidar() { t2env && ros2 launch sllidar_ros2 sllidar_c1_launch.py; }
t2check() {
  t2env || return
  for t in /camera/image_raw /scan /encoder/hz; do
    echo "== $t (기대: 카메라 28~30 / 스캔 10 / 엔코더 50 Hz)"; timeout 4 ros2 topic hz $t 2>&1 | grep -m1 'average rate' || echo "   안 들어옴!"
  done
  ros2 topic list | grep -q '/camera/image_raw/compressed' && echo "== 압축 영상 있음 (녹화 용량 작음)" || echo "== 압축 영상 없음 (원본 녹화, 1분 약 1.5 GB)"
  df -h ~ | tail -1
}
t2rec() {
  t2env || return
  local tag=${1:-lo}; local name=man_$(date +%m%d_%H%M%S)_$tag
  local img=/camera/image_raw
  ros2 topic list | grep -q '/camera/image_raw/compressed' && img=/camera/image_raw/compressed
  mkdir -p $T2_BAGS; echo "녹화: $T2_BAGS/$name  (영상 $img). 끝나면 Ctrl+C"
  ros2 bag record -o $T2_BAGS/$name $img /camera/camera_info /scan /encoder/hz /rosout
}
t2recinfo() {
  t2env || return
  local last=$(ls -td $T2_BAGS/*/ 2>/dev/null | head -1)
  [ -n "$last" ] && ros2 bag info "$last" || echo "녹화 없음"
}
t2encmeter() { t2env && python3 ~/tt02_claude/tools/enc_meter.py; }
t2stop() {
  echo "정지 대상:"; t2ps
  read -p "위 프로세스를 Ctrl+C(SIGINT)로 끌까요? 다른 사람이 켠 측정도 꺼집니다 [y/N] " a
  [ "$a" = y ] || { echo "취소"; return; }
  pkill -INT -f 'ros2 bag record'; pkill -INT -f 'drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|lane_points_node|teleop_us'
  pkill -INT -f 'encoder_node|sllidar_node|usb_cam_node_exe|ros2 launch'
  sleep 2; echo "남은 것:"; t2ps
}
t2PWM_drive() {
  echo "!! 실제 PWM 출력: drive 노드가 조향·스로틀을 냅니다. 바퀴를 띄웠는지 확인."
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  t2env && ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false
}
t2PWM_teleop() {
  echo "!! 키보드로 스로틀 µs를 직접 냅니다 (W/S ±10, w/s ±1, space 중립). t2PWM_drive가 켜져 있어야 함."
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  t2env && ros2 run tt02_drive teleop_us --ros-args -p throttle_max_us:=2000.0
}

# ---- 11-30 학습 차선 모델(lane_seg_v4, method: trt_seg) 주행. 엔코더(t2enc)는 따로 켜야 속도가 나감 ----
t2lane() {   # 카메라+학습 차선+추종+drive dry_run. PWM 없음. 조향 µs 숫자만 확인
  t2env && ros2 launch tt02_lane_follow lane_test.launch.py drive:=true
}
t2lanecheck() {   # 학습 차선 상태 (t2lane 켠 상태에서). 기대: 점 25~30 Hz, 조향 12 Hz 이상, 처리 30 ms 이하
  t2env || return
  echo "== /lane/points Hz"; timeout 4 ros2 topic hz /lane/points 2>&1 | grep -m1 'average rate' || echo "   안 들어옴!"
  echo "== /lane_follow/steer_rad Hz"; timeout 4 ros2 topic hz /lane_follow/steer_rad 2>&1 | grep -m1 'average rate' || echo "   안 들어옴!"
  echo "== 처리 ms / 검출 수 / 조향 rad(+ 왼쪽)"; timeout 2 ros2 topic echo --once /lane/proc_ms | head -1
  timeout 2 ros2 topic echo --once /lane/seg_n | head -1; timeout 2 ros2 topic echo --once /lane_follow/steer_rad | head -1
}
t2PWM_lane_steer() {
  echo "!! 실제 PWM: 학습 차선으로 조향만 (속도 0). 바퀴 띄우고, 차를 차선 위에서 좌우로 옮겨 조향 방향 확인"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  t2env && ros2 launch tt02_lane_follow lane_test.launch.py drive:=true dry_run:=false
}
t2PWM_lane_run() {
  echo "!! 실제 PWM: 학습 차선 자율 주행 (스로틀 포함, v_set 0.4). t2enc 켜졌는지 확인. 코너 이탈 가능: 이탈하면 들어 올리기"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  t2env && ros2 launch tt02_lane_follow lane_test.launch.py drive:=true dry_run:=false run:=true
}

# ---- 11-30 학습 차선 주행 녹화 (t2lanerec). 위 함수는 그대로 두고 아래에서 t2ps/t2stop/t2help 를 다시 정의함 ----
# 카메라는 compressed 고정: lt1125_s4_2 bag에 /camera/image_raw/compressed 490개 있었음 (녹화를 주행 launch보다 먼저 켜므로 실행 시점에 고르지 않음)
t2lanerec() (   # 서브셸: trap이 바깥 셸에 남지 않음
  t2env || exit 1
  tag=${1:-run}; name=lane_$(date +%m%d_%H%M%S)_$tag
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  trap 'kill $tpid 2>/dev/null; wait $tpid 2>/dev/null; echo "저장: $T2_BAGS/$name (+ ${name}_lane_test.yaml, ${name}_tegrastats.txt)"' EXIT
  trap ':' INT                      # Ctrl+C는 ros2 bag만 끝내고, 이 셸은 이어서 EXIT 정리
  echo "녹화: $T2_BAGS/$name. 끝나면 Ctrl+C"
  ros2 bag record -o $T2_BAGS/$name /camera/image_raw/compressed /camera/camera_info \
    /lane/points /lane/proc_ms /lane/seg_n /lane_follow/steer_rad /lane_follow/speed_mps /lane_follow/debug \
    /lane_to_drive/state /drive_auto /drive /drive/output_us /encoder/hz /scan /estop /rosout
)
t2ps() {
  ps -ef | grep -Ei 'drive_node|teleop|lane_|encoder_node|sllidar|usb_cam|ros2 bag|cmd_mux|pololu|pwm|tegrastats' | grep -v grep || echo "(없음)"
}
t2stop() {
  echo "정지 대상:"; t2ps
  read -p "위 프로세스를 Ctrl+C(SIGINT)로 끌까요? 다른 사람이 켠 측정도 꺼집니다 [y/N] " a
  [ "$a" = y ] || { echo "취소"; return; }
  pkill -INT -f 'ros2 bag record'; pkill -INT -f 'drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|lane_points_node|teleop_us'
  pkill -INT -f 'encoder_node|sllidar_node|usb_cam_node_exe|ros2 launch'
  pkill -u "$USER" -x tegrastats
  sleep 2; echo "남은 것:"; t2ps
}
eval "_t2help_1130() $(declare -f t2help | tail -n +2)"
t2help() {
  _t2help_1130
  echo ' t2lanerec    학습 차선 주행 녹화 (LiDAR 포함, t2lidar 먼저). Ctrl+C로 저장 [터미널 4]'
}

# ---- 12-01 장애물 회피(E안) / 주차 단독 시험. 위 함수는 그대로 두고 t2ps/t2stop/t2help 를 다시 정의함 ----
# 엔코더(t2enc)·LiDAR(t2lidar)를 먼저 켜야 함. 카메라는 아래 명령이 켬 (t2cam·t2lane 과 같이 켜지 말 것)
_t2mission() {   # $1 = avoid/park, $2.. = launch 인자
  local m=$1; shift
  t2env && ros2 launch tt02_mission_test mission_test.launch.py mission:=$m "$@"
}
t2avoid()  { _t2mission avoid; }    # PWM 없음: 회피 계획·조향 숫자만 (drive dry_run)
t2park()   { _t2mission park; }     # PWM 없음
t2PWM_avoid_steer() {
  echo "!! 실제 PWM: 회피 조향만 (속도 0). 바퀴 띄우고, 상자를 차 앞 1.5 m 가운데에 두고 조향이 꺾이는지 확인"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  _t2mission avoid dry_run:=false
}
t2PWM_avoid_run() {
  echo "!! 실제 PWM: 차선 추종 + 장애물 회피 주행 (회피 0.35 m/s, 차선 v_set). t2enc·t2lidar 켜졌는지 확인. 이상하면 들어 올리기"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  _t2mission avoid dry_run:=false run:=true
}
t2PWM_park_steer() {
  echo "!! 실제 PWM: 주차 조향만 (속도 0). 바퀴 띄우고"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  _t2mission park dry_run:=false
}
t2PWM_park_run() {
  echo "!! 실제 PWM: 차선 추종 + 주차 (꺾는 중 0.3 m/s). 칸에서 멈추면 그대로 정지 유지. 다시 하려면 Ctrl+C 후 다시 실행"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; return; }
  _t2mission park dry_run:=false run:=true
}
t2mrec() (   # 회피·주차 녹화: t2mrec avoid / t2mrec park [태그]. Ctrl+C로 저장
  t2env || exit 1
  m=${1:-avoid}; tag=${2:-run}; name=${m}_$(date +%m%d_%H%M%S)_$tag
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  cp $T2_WS/src/tt02_mission_test/config/$m.yaml $T2_BAGS/${name}_$m.yaml
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  trap 'kill $tpid 2>/dev/null; wait $tpid 2>/dev/null; echo "저장: $T2_BAGS/$name"' EXIT
  trap ':' INT
  echo "녹화: $T2_BAGS/$name. 끝나면 Ctrl+C"
  ros2 bag record -o $T2_BAGS/$name /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz \
    /lane/points /lane/proc_ms /lane/seg_n /lane/white_line_dist /lane_follow/debug \
    /lane_follow_raw/steer_rad /lane_follow_raw/speed_mps /lane_follow/steer_rad /lane_follow/speed_mps \
    /avoid/state /avoid/path /park/state /lane_to_drive/state /drive_auto /drive /drive/output_us /estop /rosout
)
t2avoidbag() {   # PWM 없음. 11-24 상자 녹화를 재생해 회피 노드 확인 (차 없이). 다른 터미널에서: t2env; ros2 topic echo /avoid/state
  t2env || return
  local bag=${1:-$HOME/tt02_bags/1124/run_hi_2_143313}
  ros2 launch tt02_mission_test mission_test.launch.py mission:=${2:-avoid} replay:=true &
  local lp=$!; sleep 6
  ros2 bag play $bag --topics /camera/image_raw/compressed /camera/camera_info /scan /encoder/hz
  kill -INT $lp; wait $lp 2>/dev/null
}
t2ps() {
  ps -ef | grep -Ei 'drive_node|teleop|lane_|encoder_node|sllidar|usb_cam|ros2 bag|cmd_mux|pololu|pwm|tegrastats|avoid_node|park_run_node|lidar_odom_node' | grep -v grep || echo "(없음)"
}
t2stop() {
  echo "정지 대상:"; t2ps
  read -p "위 프로세스를 Ctrl+C(SIGINT)로 끌까요? 다른 사람이 켠 측정도 꺼집니다 [y/N] " a
  [ "$a" = y ] || { echo "취소"; return; }
  pkill -INT -f 'ros2 bag record'; pkill -INT -f 'drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|lane_points_node|teleop_us|avoid_node|park_run_node|lidar_odom_node'
  pkill -INT -f 'encoder_node|sllidar_node|usb_cam_node_exe|ros2 launch'
  pkill -u "$USER" -x tegrastats
  sleep 2; echo "남은 것:"; t2ps
}
eval "_t2help_1201() $(declare -f t2help | tail -n +2)"
t2help() {
  _t2help_1201
  cat <<'H'
 --- 12-01 회피·주차 (t2enc, t2lidar 먼저. 카메라는 아래가 켬) ---
 t2avoid            회피 dry run (PWM 없음). 로그에 "회피 시작/끝" 확인     [터미널 2]
 t2PWM_avoid_steer  !! 회피 조향만 (속도 0, 바퀴 띄움) — y 확인
 t2PWM_avoid_run    !! 차선 추종 + 회피 주행 — y 확인
 t2park             주차 dry run (PWM 없음)
 t2PWM_park_steer   !! 주차 조향만 (속도 0, 바퀴 띄움) — y 확인
 t2PWM_park_run     !! 차선 추종 + 주차 — y 확인
 t2mrec avoid|park  회피·주차 녹화. Ctrl+C로 저장                          [터미널 4]
 t2avoidbag         11-24 상자 녹화 재생으로 회피 확인 (차 없이)
H
}

# ---- 12-01 차선 코너 길 B/F 비교. t2lanerec 을 다시 정의해 /lane_follow/corner 도 녹화 ----
t2corner() {   # 주행 중 코너 방식 바꾸기: t2corner center | inside(B) | inner(F). lane_follow 노드가 켜져 있어야 함
  t2env || return
  case "$1" in center|inside|inner) ros2 param set /lane_follow corner_mode "$1";; *) echo "사용: t2corner center|inside|inner (지금 값 아래)"; ros2 param get /lane_follow corner_mode;; esac
}
t2lanerec() (
  t2env || exit 1
  tag=${1:-run}; name=lane_$(date +%m%d_%H%M%S)_$tag
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  ros2 param get /lane_follow corner_mode > $T2_BAGS/${name}_corner_mode.txt 2>&1
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  trap 'kill $tpid 2>/dev/null; wait $tpid 2>/dev/null; echo "저장: $T2_BAGS/$name"' EXIT
  trap ':' INT
  echo "녹화: $T2_BAGS/$name ($(cat $T2_BAGS/${name}_corner_mode.txt)). 끝나면 Ctrl+C"
  ros2 bag record -o $T2_BAGS/$name /camera/image_raw/compressed /camera/camera_info \
    /lane/points /lane/proc_ms /lane/seg_n /lane_follow/steer_rad /lane_follow/speed_mps /lane_follow/debug /lane_follow/corner \
    /lane_to_drive/state /drive_auto /drive /drive/output_us /encoder/hz /scan /estop /rosout
)
eval "_t2help_1201b() $(declare -f t2help | tail -n +2)"
t2help() {
  _t2help_1201b
  echo ' t2corner X   코너 길 바꾸기 (center 기존 / inside B / inner F). t2lane·t2PWM_lane_run 켠 상태에서'
}

# ---- 12-01 중복 실행 막기: 차선·drive·카메라 노드가 이미 있으면 새로 안 켬 (13:58 t2lane + t2PWM_lane_steer 동시 실행 사고) ----
_t2busy() {
  local p; p=$(ps -ef | grep -Ei 'drive_node|lane_points_node|lane_follow_node|usb_cam_node_exe|avoid_node|park_run_node|lidar_odom_node' | grep -v grep)
  [ -z "$p" ] && return 1
  echo "!! 이미 켜진 차선/drive/카메라 노드가 있습니다. 먼저 그 터미널에서 Ctrl+C 또는 t2stop:"; echo "$p" | awk '{print "   " $2, $NF}' | head; return 0
}
for f in t2lane t2cam t2PWM_lane_steer t2PWM_lane_run t2PWM_drive t2avoid t2park t2PWM_avoid_steer t2PWM_avoid_run t2PWM_park_steer t2PWM_park_run; do
  eval "_orig_$f() $(declare -f $f | tail -n +2)"
  eval "$f() { _t2busy && return 1; _orig_$f \"\$@\"; }"
done

# ---- 12-01 코너 방식 인자: t2PWM_lane_run inner / t2PWM_lane_steer inside / t2lane inner (없으면 center = yaml 기본) ----
# 노드를 새로 켜면 yaml 값(center)으로 돌아가므로, 노드가 뜨면 뒤에서 ros2 param set 으로 바꿈
_t2corner_after() {   # $1 = center|inside|inner
  case "$1" in center|inside|inner) ;; "") return;; *) echo "!! 코너 방식은 center|inside|inner"; return 1;; esac
  ( for i in $(seq 1 90); do sleep 1; ros2 node list 2>/dev/null | grep -qx /lane_follow && break; done
    ros2 param set /lane_follow corner_mode "$1" >/dev/null 2>&1 && echo ">> corner_mode = $1 적용됨" || echo "!! corner_mode 적용 안 됨 (취소했거나 노드가 안 뜸). 켜져 있으면 t2corner $1" ) &
}
for f in t2lane t2PWM_lane_steer t2PWM_lane_run t2avoid t2PWM_avoid_steer t2PWM_avoid_run; do
  eval "_c_$f() $(declare -f $f | tail -n +2)"
  eval "$f() { local m=\$1; case \"\$m\" in center|inside|inner|'') ;; *) echo '사용: $f [center|inside|inner]'; return 1;; esac; _t2busy && return 1; t2env && _t2corner_after \"\$m\"; _c_$f; }"
done

# ---- 12-02 회피 격자 점 방향(sl3) 켜기: t2PWM_avoid_run sl3 / t2avoid sl3 inner (코너 방식과 같이 써도 됨). 안 적으면 꺼짐 ----
_t2heading_after() {
  ( for i in $(seq 1 90); do sleep 1; ros2 node list 2>/dev/null | grep -qx /avoid && break; done
    ros2 param set /avoid use_heading true >/dev/null 2>&1 && echo ">> 격자 점 방향(sl3) 켜짐" || echo "!! sl3 적용 안 됨 (취소했거나 노드가 안 뜸). 켜져 있으면: ros2 param set /avoid use_heading true" ) &
}
for f in t2avoid t2PWM_avoid_steer t2PWM_avoid_run; do
  eval "_h_$f() $(declare -f $f | tail -n +2)"
  eval "$f() { local c='' h=''; for a in \"\$@\"; do case \"\$a\" in sl3) h=1;; center|inside|inner) c=\$a;; *) echo '사용: $f [sl3] [center|inside|inner]'; return 1;; esac; done; _t2busy && return 1; [ -n \"\$h\" ] && t2env && _t2heading_after; _h_$f \$c; }"
done

# ---- 12-02 센서 한 번에: t2sens (= t2drive). 엔코더 + LiDAR 를 한 터미널에서. PWM 없음 ----
# 카메라는 넣지 않음: t2lane·t2avoid·t2park·t2PWM_* 가 카메라를 직접 켬 (두 번 열면 충돌).
# odom 노드는 따로 없음: 회피·주차 노드가 엔코더 + 조향으로 안에서 계산.
t2sens() (
  t2env || exit 1
  pids=""
  if ps -ef | grep -v grep | grep -q encoder_node; then echo "엔코더: 이미 켜져 있음 (그대로 둠)"
  else ros2 run tt02_drive encoder_node & pids="$pids $!"; fi
  if ps -ef | grep -v grep | grep -q sllidar_node; then echo "LiDAR: 이미 켜져 있음 (그대로 둠)"
  else ros2 launch sllidar_ros2 sllidar_c1_launch.py & pids="$pids $!"; fi
  [ -z "$pids" ] && exit 0
  trap 'echo; echo "센서 끄는 중"; kill -TERM $pids 2>/dev/null; wait' INT TERM
  sleep 5; echo; echo "== 센서 켜짐 (PWM 없음). 확인: 다른 터미널에서 t2check. 끄기: 이 터미널에서 Ctrl+C"
  wait
)
t2drive() { echo "t2drive = 센서(엔코더+LiDAR)만 켭니다. PWM 없음. 주행은 다른 터미널에서 t2PWM_lane_run / t2PWM_avoid_run / t2PWM_park_run"; t2sens; }
eval "_t2help_1202() $(declare -f t2help | tail -n +2)"
t2help() {
  _t2help_1202
  cat <<'H'
 --- 12-02 ---
 t2sens (=t2drive)  엔코더 + LiDAR 한 번에 (PWM 없음). Ctrl+C로 둘 다 끔      [터미널 1]
 t2PWM_avoid_run sl3  회피 + 격자 점 방향 켜기 (안 붙이면 꺼짐)
H
}

# ==== 12-02 한 번에 켜기 + 자동 녹화 + 센서 확인 (도균: 녹화했는데 빠진 데이터가 있으면 곤란) ====
# 터미널 1: t2sens  (카메라 + 엔코더 + LiDAR. PWM 없음)
# 터미널 2: t2lane | t2avoid | t2park                  (PWM 없음, dry run)
#           t2PWM_lane_steer | t2PWM_avoid_steer | t2PWM_park_steer   (조향만, 속도 0)
#           t2PWM_lane_run | t2PWM_avoid_run | t2PWM_park_run         (실주행)
#           뒤에 붙일 수 있는 것: inner / inside / center (코너 방식), sl3 (회피 격자 점 방향), 그 밖의 말은 녹화 이름 태그
# 주행 명령은 (1) 카메라·LiDAR·엔코더가 제 속도로 나오는지 먼저 보고, 하나라도 없으면 안 켬 (2) 녹화를 자동으로 같이 켬
#   (3) Ctrl+C 하면 주행과 녹화가 같이 꺼지고 녹화에 무엇이 몇 개 들어갔는지 보여 줌. 따로 t2rec 할 필요 없음.
# odom 토픽은 따로 없음: 회피·주차 노드가 /avoid/state, /park/state 에 위치를 넣음.
T2_REC_TOPICS="/camera/image_raw/compressed /camera/camera_info /scan /encoder/hz /tf_static \
 /lane/points /lane/proc_ms /lane/seg_n /lane/white_line_dist /lane_follow/debug /lane_follow/corner \
 /lane_follow_raw/steer_rad /lane_follow_raw/speed_mps /lane_follow/steer_rad /lane_follow/speed_mps \
 /avoid/state /avoid/path /avoid/compare /park/state /lane_to_drive/state /drive_auto /drive /drive/output_us /estop /rosout"

t2sens() (
  t2env || exit 1
  pids=""
  if ps -ef | grep -v grep | grep -q usb_cam_node_exe; then echo "카메라: 이미 켜져 있음 (그대로 둠)"
  else ros2 launch tt02_lane_follow lane_test.launch.py lane:=false & pids="$pids $!"; fi
  if ps -ef | grep -v grep | grep -q encoder_node; then echo "엔코더: 이미 켜져 있음 (그대로 둠)"
  else ros2 run tt02_drive encoder_node & pids="$pids $!"; fi
  if ps -ef | grep -v grep | grep -q sllidar_node; then echo "LiDAR: 이미 켜져 있음 (그대로 둠)"
  else ros2 launch sllidar_ros2 sllidar_c1_launch.py & pids="$pids $!"; fi
  [ -z "$pids" ] && exit 0
  trap 'echo; echo "센서 끄는 중"; kill -TERM $pids 2>/dev/null; wait' INT TERM
  sleep 6; echo; echo "== 센서 켜짐 (카메라·엔코더·LiDAR, PWM 없음). 이제 터미널 2에서 주행 명령. 끄기: 여기서 Ctrl+C"
  wait
)

_t2check_sens() {   # 0 = 다 정상. 각 토픽 Hz를 동시에 4초 잼
  local d=$(mktemp -d) bad=0
  ( timeout 5 ros2 topic hz /camera/image_raw 2>/dev/null | grep -m1 'average rate' | awk '{print $3}' > $d/cam ) &
  ( timeout 5 ros2 topic hz /scan 2>/dev/null | grep -m1 'average rate' | awk '{print $3}' > $d/scan ) &
  ( timeout 5 ros2 topic hz /encoder/hz 2>/dev/null | grep -m1 'average rate' | awk '{print $3}' > $d/enc ) &
  wait
  for x in "cam 카메라 20" "scan LiDAR 7" "enc 엔코더 30"; do
    set -- $x; local r=$(cat $d/$1 2>/dev/null)
    if [ -z "$r" ] || [ "$(echo "$r < $3" | bc -l)" = 1 ]; then echo "!! $2: ${r:-안 나옴} Hz (최소 $3)"; bad=1; else echo "   $2: $r Hz"; fi
  done
  ros2 topic list --no-daemon 2>/dev/null | grep -qx /camera/image_raw/compressed || { echo "!! 압축 영상 토픽 없음 (녹화에 카메라가 안 들어감)"; bad=1; }
  rm -rf $d; return $bad
}

_t2go() (   # $1 = lane|avoid|park, $2 = dry|steer|run, 나머지 = 옵션
  kind=$1; mode=$2; shift 2
  corner=""; heading=""; tag=""
  for a in "$@"; do case "$a" in inner|inside|center) corner=$a;; sl3) heading=1;; *) tag="${tag}_$a";; esac; done
  [ -n "$heading" ] && [ "$kind" != avoid ] && { echo "!! sl3 는 회피에서만"; exit 1; }
  p=$(ps -ef | grep -Ei 'drive_node|lane_points_node|lane_follow_node|avoid_node|park_run_node|lidar_odom_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/녹화 노드가 있습니다. 그 터미널에서 Ctrl+C 또는 t2stop:"; echo "$p" | awk '{print "   " $2, $NF}'; exit 1; }
  t2env || exit 1
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 켜지 않습니다. 터미널 1에서 t2sens 를 켜고 위 숫자가 나오는지 확인 (t2check)"; exit 1; }
  if [ "$mode" != dry ]; then
    echo "!! 실제 PWM: $kind $mode $corner ${heading:+sl3}. $([ $mode = run ] && echo '바퀴가 돌아 차가 달립니다' || echo '조향만, 속도 0. 바퀴 띄우기')"
    read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  fi
  name=${kind}_${mode}_$(date +%m%d_%H%M%S)${corner:+_$corner}${heading:+_sl3}$tag
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  [ $kind != lane ] && cp $T2_WS/src/tt02_mission_test/config/$kind.yaml $T2_BAGS/${name}_$kind.yaml
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  sleep 1; kill -0 $rpid 2>/dev/null || { echo "!! 녹화가 안 켜짐: $T2_BAGS/${name}_rec.log"; kill $tpid; exit 1; }
  echo "== 녹화 켜짐: $T2_BAGS/$name"
  [ -n "$corner" ] && _t2corner_after $corner
  [ -n "$heading" ] && _t2heading_after
  ( sleep 15; r=$(timeout 10 ros2 topic hz /lane/points 2>/dev/null | grep -m1 'average rate' | awk '{print $3}')
    [ -z "$r" ] && echo "!!!! 차선 점이 안 나옵니다. Ctrl+C 로 끄고 로그 확인" || echo ">> 차선 점 $r Hz" ) &
  trap ':' INT
  case $mode in dry) args="";; steer) args="dry_run:=false";; run) args="dry_run:=false run:=true";; esac
  if [ $kind = lane ]; then ros2 launch tt02_lane_follow lane_test.launch.py drive:=true camera:=false $args
  else ros2 launch tt02_mission_test mission_test.launch.py mission:=$kind camera:=false $args; fi
  kill -TERM $rpid 2>/dev/null; wait $rpid 2>/dev/null; kill $tpid 2>/dev/null   # 뒤에서 켠 녹화는 Ctrl+C(SIGINT)를 무시하므로 TERM
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw/compressed|scan|encoder/hz|lane/points|avoid/state|park/state|drive) " | sed 's/Serialization Format.*//'
)
t2lane()           { _t2go lane dry "$@"; }
t2avoid()          { _t2go avoid dry "$@"; }
t2park()           { _t2go park dry "$@"; }
t2PWM_lane_steer() { _t2go lane steer "$@"; }
t2PWM_avoid_steer(){ _t2go avoid steer "$@"; }
t2PWM_park_steer() { _t2go park steer "$@"; }
t2PWM_lane_run()   { _t2go lane run "$@"; }
t2PWM_avoid_run()  { _t2go avoid run "$@"; }
t2PWM_park_run()   { _t2go park run "$@"; }
eval "_t2help_1202b() $(declare -f t2help | tail -n +2)"
t2help() {
  _t2help_1202b
  cat <<'H'
 === 12-02 이후 기본 순서 (위의 옛 설명보다 이것이 우선) ===
 터미널 1  t2sens                         카메라+엔코더+LiDAR (PWM 없음)
 터미널 2  t2PWM_avoid_run [sl3] [inner]  센서 확인 → 녹화 자동 → 주행. Ctrl+C면 둘 다 끄고 녹화 요약
           (lane/park, steer/dry 도 같음. t2lane·t2avoid·t2park = PWM 없음)
H
}

# ---- 12-02 격자 점 방향 기본 켜짐 (avoid.yaml use_heading: true). 끄고 달리기: t2PWM_avoid_run nosl3 ----
_t2heading_after() {   # $1 = true(기본) / false
  local v=${1:-true}
  ( for i in $(seq 1 90); do sleep 1; ros2 node list 2>/dev/null | grep -qx /avoid && break; done
    ros2 param set /avoid use_heading $v >/dev/null 2>&1 && echo ">> 격자 점 방향(sl3) = $v" || echo "!! 적용 안 됨 (취소했거나 노드가 안 뜸). 켜져 있으면: ros2 param set /avoid use_heading $v" ) &
}
eval "_t2go_1202() $(declare -f _t2go | tail -n +2)"
_t2go() {   # nosl3 를 빼고 원래 _t2go 로 넘긴 뒤, 노드가 뜨면 use_heading false
  local args=() off=""
  for a in "$@"; do [ "$a" = nosl3 ] && off=1 || args+=("$a"); done
  if [ -n "$off" ]; then
    [ "$1" != avoid ] && { echo "!! nosl3 는 회피에서만"; return 1; }
    ( t2env && _t2heading_after false ) ; _t2go_1202 "${args[@]}" _nosl3
  else _t2go_1202 "${args[@]}"; fi
}

# ---- 12-02 수정: 압축 영상이 없으면 막지 말고 원본 영상(/camera/image_raw, 1분 약 1.5 GB)으로 녹화 ----
eval "_t2check_sens_1202() $(declare -f _t2check_sens | tail -n +2)"
_t2check_sens() {
  local out rc; out=$(_t2check_sens_1202); rc=$?
  echo "$out" | grep -v "압축 영상 토픽 없음"
  if echo "$out" | grep -q "압축 영상 토픽 없음"; then
    echo "   (압축 영상 없음 -> 원본 영상으로 녹화, 1분 약 1.5 GB. 남은 디스크: $(df -h ~ | tail -1 | awk '{print $4}'))"
    T2_REC_TOPICS="${T2_REC_TOPICS//\/camera\/image_raw\/compressed//camera/image_raw}"
    echo "$out" | grep "^!!" | grep -vq "압축 영상" && return 1
    return 0
  fi
  return $rc
}

# ---- 12-02 t2stop 고침: 뒤에서 켠 녹화·센서는 Ctrl+C(SIGINT)를 무시함 -> 3초 뒤 남은 것은 SIGTERM (녹화는 TERM 에도 정상 저장) ----
t2stop() {
  echo "정지 대상:"; t2ps
  read -p "위 프로세스를 끌까요? 다른 사람이 켠 측정도 꺼집니다 [y/N] " a
  [ "$a" = y ] || { echo "취소"; return; }
  local pat='ros2 bag record|drive_node|cmd_mux_node|lane_to_drive|lane_follow_node|lane_points_node|teleop_us|avoid_node|park_run_node|lidar_odom_node|encoder_node|sllidar_node|usb_cam_node_exe|ros2 launch'
  pkill -INT -f "$pat"; pkill -u "$USER" -x tegrastats
  sleep 3
  if pgrep -f "$pat" >/dev/null; then echo "Ctrl+C로 안 꺼진 것 -> SIGTERM"; pkill -TERM -f "$pat"; sleep 3; fi
  local kpat='ros2 bag record|encoder_node|sllidar_node|usb_cam_node_exe'   # drive 노드는 강제 종료하지 않음 (중립 못 내고 죽을 수 있음)
  pgrep -f "$kpat" >/dev/null && { echo "그래도 남은 녹화·센서 -> 강제 종료"; pkill -KILL -f "$kpat"; sleep 1; }
  pgrep -f drive_node >/dev/null && echo "!! drive 노드가 아직 있음: 바퀴 띄운 채로 그 터미널 확인"
  echo "남은 것:"; t2ps
}

# ==== 12-02 녹화 명령 정리: 모든 녹화가 센서 확인(카메라·LiDAR·엔코더)을 거침. 녹화 토픽은 주행 명령과 같음 ====
# t2rec 태그   : 녹화만 (리모컨 주행, 직진 시험 등). 예) t2rec a1_straight
# t2lanerec / t2mrec 도 같은 녹화로 바뀜 (예전 이름 그대로 써도 됨)
_t2rec_safe() (
  t2env || exit 1
  tag=${1:-rec}; name=${tag}_$(date +%m%d_%H%M%S)
  ps -ef | grep -v grep | grep -q 'ros2 bag record' && { echo "!! 이미 녹화가 켜져 있습니다 (t2ps)"; exit 1; }
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 녹화하지 않습니다. 터미널 1에서 t2sens"; exit 1; }
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  trap ':' INT
  echo "== 녹화: $T2_BAGS/$name. 끝나면 Ctrl+C"
  ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS
  kill $tpid 2>/dev/null
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw(/compressed)?|scan|encoder/hz|lane/points|drive) " | sed 's/Serialization Format.*//'
)
t2rec()     { _t2rec_safe "${1:-man}"; }
t2lanerec() { _t2rec_safe "lane_${1:-run}"; }
t2mrec()    { _t2rec_safe "${1:-avoid}_${2:-run}"; }
t2usb() {   # 그날 녹화를 USB로 복사 (원본 유지) 후 개수·크기 비교. 예) t2usb 1202
  local day=${1:-$(date +%m%d)} u; u=$(ls -d /media/$USER/*/ 2>/dev/null | head -1)
  [ -z "$u" ] && { echo "!! USB가 안 보입니다 (/media/$USER/)"; return 1; }
  local D=${u}tt02_bags_$day; mkdir -p $D && cp -r $T2_BAGS/*_${day}_* $D/ && sync
  echo "원본 $(find $T2_BAGS -path "*_${day}_*" -type f | wc -l)개 $(du -cb $T2_BAGS/*_${day}_* | tail -1 | cut -f1)B / USB $(find $D -type f | wc -l)개 $(du -cb $D/* | tail -1 | cut -f1)B  ($D)"
  echo "뺄 때: udisksctl unmount -b $(df $u | tail -1 | cut -d' ' -f1)"
}
t2help() { cat ~/tt02_claude/명령정리.md 2>/dev/null || _t2help_1202b; }

# ---- 12-02 직진 시험: t2PWM_straight_test [거리 m=2] [속도 m/s=0.35]. 센서 셋 다 확인 -> 녹화 자동 -> 조향 0(+trim)으로 직진 -> 정지 ----
t2PWM_straight_test() (
  dist=${1:-2.0}; v=${2:-0.35}
  p=$(ps -ef | grep -Ei 'drive_node|lane_points_node|lane_follow_node|avoid_node|park_run_node|lidar_odom_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/녹화 노드가 있습니다 (t2stop):"; echo "$p" | awk '{print "   " $2, $NF}'; exit 1; }
  t2env || exit 1
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 출발하지 않습니다. 터미널 1에서 t2sens"; exit 1; }
  trim=$(grep -m1 'steer_trim_rad' $T2_WS/src/tt02_lane_follow/config/lane_test.yaml | awk '{print $2}')
  echo "!! 실제 PWM: 조향 0 + trim $trim rad 으로 ${dist} m 직진 (${v} m/s). 앞 공간 확인"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  name=straight_$(date +%m%d_%H%M%S)_trim${trim}
  mkdir -p $T2_BAGS; cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false > $T2_BAGS/${name}_launch.log 2>&1 & lpid=$!
  sleep 5
  kill -0 $lpid 2>/dev/null || { echo "!! drive 가 안 켜짐: $T2_BAGS/${name}_launch.log"; kill -TERM $rpid; exit 1; }
  trap ':' INT
  python3 ~/tt02_claude/tools/straight_test.py $dist $v
  sleep 1; kill -TERM $lpid 2>/dev/null; wait $lpid 2>/dev/null
  kill -TERM $rpid 2>/dev/null; wait $rpid 2>/dev/null
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw(/compressed)?|scan|encoder/hz|drive/output_us) " | sed 's/Serialization Format.*//'
)

# ---- 12-02 17:35 고침: 뒤에서 켠 launch 의 자식(drive_node 등)이 SIGINT를 무시하고 남던 문제 -> setsid 로 따로 묶고 묶음 전체에 SIGTERM ----
_t2kill_group() {   # $1 = setsid 로 켠 프로세스 pid (= 묶음 번호). TERM -> 5초 -> 남으면 KILL (drive 제외)
  local g=$1; [ -z "$g" ] && return
  kill -TERM -- -$g 2>/dev/null
  for i in 1 2 3 4 5; do sleep 1; pgrep -g $g >/dev/null || return 0; done
  echo "!! 안 꺼진 것:"; pgrep -g $g -a | cut -c1-120
  pgrep -g $g -a | grep -v drive_node | awk '{print $1}' | xargs -r kill -KILL
}
t2PWM_straight_test() (
  dist=${1:-2.0}; v=${2:-0.35}
  p=$(ps -ef | grep -Ei 'drive_node|lane_to_drive|lane_points_node|lane_follow_node|avoid_node|park_run_node|lidar_odom_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/녹화 노드가 있습니다. t2stop 으로 끄고 다시:"; echo "$p" | awk '{print "   " $2, $8, $9}'; exit 1; }
  t2env || exit 1
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 출발하지 않습니다. 터미널 1에서 t2sens"; exit 1; }
  center=$(grep -m1 'steer_us' $T2_WS/src/tt02_bringup/config/vehicle.yaml | grep -oE '\[[^]]*\]')
  echo "!! 실제 PWM: 조향 0 (steer_us $center) 으로 ${dist} m 직진 (${v} m/s). 앞 공간 확인"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  name=straight_$(date +%m%d_%H%M%S)
  mkdir -p $T2_BAGS; cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  cp $T2_WS/src/tt02_bringup/config/tt02.yaml $T2_BAGS/${name}_tt02.yaml; cp $T2_WS/src/tt02_bringup/config/vehicle.yaml $T2_BAGS/${name}_vehicle.yaml
  setsid -w ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  setsid -w ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false > $T2_BAGS/${name}_launch.log 2>&1 & lpid=$!
  trap '_t2kill_group $lpid; _t2kill_group $rpid' EXIT
  sleep 5
  kill -0 $lpid 2>/dev/null || { echo "!! drive 가 안 켜짐: $T2_BAGS/${name}_launch.log"; exit 1; }
  trap ':' INT
  python3 ~/tt02_claude/tools/straight_test.py $dist $v
  sleep 1; _t2kill_group $lpid; sleep 1; _t2kill_group $rpid
  trap - EXIT
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw(/compressed)?|scan|encoder/hz|drive/output_us) " | sed 's/Serialization Format.*//'
  p=$(ps -ef | grep -E 'drive_node|lane_to_drive' | grep -v grep); [ -n "$p" ] && echo "!! 아직 남은 주행 노드가 있습니다: t2stop"
)

# ---- 12-03 차선 선별 추적기(perline guard2 + numba): 주행 전에 numba 번역(cache)을 미리 만듦 ----
# lane_test.yaml lane_follow.tracker: perline(새) / old(12-02까지). 노드도 켤 때 한 번 미리 계산하지만, cache 가 없으면 첫 번역이 수 초 걸려서 여기서 먼저 함
t2lanewarm() (
  t2env || exit 1
  grep -q '^    tracker: perline' $T2_WS/src/tt02_lane_follow/config/lane_test.yaml || { echo "== 차선 추적기 old: 미리 번역 필요 없음"; exit 0; }
  python3 - <<'PY'
import time, numpy as np
t0 = time.perf_counter()
from tt02_lane_follow.plfast import FastLC
from tt02_lane_follow.perline import PerLineEstimator
e = PerLineEstimator(FastLC); x = np.linspace(0.3, 1.3, 60)
for k in range(3):
    e.propagate(0.02, 0.0, 0.0); e.update(np.r_[np.c_[x, np.full(60, 0.26)], np.c_[x, np.full(60, -0.26)]], 0.05 * k)
print("== 차선 추적기 perline numba 미리 번역 %.1f s (두 번째부터는 1초 안)" % (time.perf_counter() - t0))
PY
)
eval "_t2go_1203() $(declare -f _t2go | tail -n +2)"
_t2go() { t2lanewarm || return 1; _t2go_1203 "$@"; }

# ---- 12-03 area model 시험: t2PWM_lane_run area / t2lane area (차선만). 켤 때만 lane_test.yaml lane_source 를 area 로, 끝나면 line 으로 되돌림 ----
eval "_t2go_1203b() $(declare -f _t2go | tail -n +2)"
_t2go() {
  local args=() area=""
  for a in "$@"; do [ "$a" = area ] && area=1 || args+=("$a"); done
  [ -z "$area" ] && { _t2go_1203b "$@"; return; }
  local Y=$T2_WS/src/tt02_lane_follow/config/lane_test.yaml E=$(grep -m1 '^    area_engine:' $T2_WS/src/tt02_lane_follow/config/lane_test.yaml | awk '{print $2}')
  [ -f "$E" ] || { echo "!! area 엔진이 없습니다: $E  (t2areaengine 먼저)"; return 1; }
  sed -i 's/^    lane_source: line /    lane_source: area /' $Y
  echo "== lane_source = area (출발~횡단보도 구간만. 3차선·주차장·cone 전에 다른 터미널에서: ros2 param set /lane_points lane_source line)"
  _t2go_1203b "${args[@]}" area
  sed -i 's/^    lane_source: area /    lane_source: line /' $Y; echo "== lane_source = line 으로 되돌림"
}
t2areaengine() {   # area_v2p.onnx -> FP16 엔진 (한 번만, 몇 분). 예) t2areaengine ~/Downloads/area_v2p.onnx
  local o=${1:-$HOME/Downloads/area_v2p.onnx} e=$HOME/tt02_claude/models/trt_1203/area_v2p_fp16.engine
  [ -f "$o" ] || { echo "!! ONNX 없음: $o"; return 1; }
  echo "sha256: $(sha256sum $o | cut -c1-8)… (README: 671446eb…)"; mkdir -p $(dirname $e)
  /usr/src/tensorrt/bin/trtexec --onnx=$o --fp16 --saveEngine=$e 2>&1 | tail -3 && ls -la $e
}
t2areahz() {   # 바퀴 띄움·PWM 없음: line 과 area 각 30초 /lane/points Hz·처리 ms. t2sens 켠 상태에서
  t2env || return
  local Y=$T2_WS/src/tt02_lane_follow/config/lane_test.yaml
  for src in line area; do
    sed -i "s/^    lane_source: [a-z]* /    lane_source: $src /" $Y
    echo "== $src 30초"; setsid -w ros2 launch tt02_lane_follow lane_test.launch.py camera:=false > /tmp/t2areahz_$src.log 2>&1 & local lp=$!
    sleep 12; python3 ~/tt02_claude/tools/topic_rate.py /lane/points 25 2>/dev/null; python3 ~/tt02_claude/tools/topic_rate.py /lane_follow/steer_rad 8 2>/dev/null; echo "   (아래 data = 한 장 처리 ms)"
    timeout 5 ros2 topic echo /lane/proc_ms --once 2>/dev/null | head -1
    [ $src = area ] && timeout 5 ros2 topic echo /lane/area_used --once 2>/dev/null | head -1
    _t2kill_group $lp
  done
  sed -i 's/^    lane_source: [a-z]* /    lane_source: line /' $Y; echo "== lane_source = line 으로 되돌림"
}
T2_REC_TOPICS="$T2_REC_TOPICS /lane/area_used /lane/area_width"   # 12-03 area 시험 기록

# ---- 12-03 _t2kill_group 고침: 대화형 터미널에서는 setsid 가 한 번 갈라져서($! = 감싼 쪽) 실제 묶음 번호가 그 자식 pid 임 ----
_t2kill_group() {
  local g=$1; [ -z "$g" ] && return
  local c; c=$(pgrep -P $g | head -1); [ -n "$c" ] && ! pgrep -g $g >/dev/null 2>&1 && g=$c
  pgrep -g $g >/dev/null 2>&1 || g=${c:-$g}
  kill -TERM -- -$g 2>/dev/null; kill -TERM $1 2>/dev/null
  for i in 1 2 3 4 5; do sleep 1; pgrep -g $g >/dev/null || return 0; done
  echo "!! 안 꺼진 것:"; pgrep -g $g -a | cut -c1-120
  pgrep -g $g -a | grep -v drive_node | awk '{print $1}' | xargs -r kill -KILL
}
T2_REC_TOPICS="$T2_REC_TOPICS /odom /lidar_odom/state"   # 12-03 LiDAR 위치

# ---- 12-03 녹화가 원본 영상으로 바뀌던 문제 고침 (도균 요청) ----
# 원인 [측정 12-03]: 카메라가 압축 영상을 내는 중에도 'ros2 topic list --no-daemon' 이 5번 중 2번 그 토픽을 못 봄
# -> 12-02 대체 규칙이 원본 영상(1분 1.5 GB)으로 녹화 -> 13:54 area 주행에서 차선 처리 12 -> 6 Hz, 33번 멈춤.
# 이제: 5번 다시 확인하고, 그래도 안 보여도 원본으로 바꾸지 않음 (ros2 bag record 는 토픽이 뜨면 자동으로 받음)
_t2check_sens() {
  local out rc ok=""; out=$(_t2check_sens_1202); rc=$?
  T2_REC_TOPICS=$(echo " $T2_REC_TOPICS " | sed 's# /camera/image_raw # /camera/image_raw/compressed #; s/^ //; s/ $//')
  if echo "$out" | grep -q "압축 영상 토픽 없음"; then
    for i in 1 2 3 4 5; do ros2 topic list --no-daemon --spin-time 1 2>/dev/null | grep -qx /camera/image_raw/compressed && { ok=1; break; }; done
    echo "$out" | grep -v "압축 영상 토픽 없음"
    [ -n "$ok" ] && echo "   압축 영상: 있음 (다시 확인)" \
      || echo "!! 압축 영상이 5번 다 안 보임. 원본 영상은 녹화하지 않음 (무거움). 압축 토픽이 뜨면 녹화가 자동으로 받음"
    echo "$out" | grep "^!!" | grep -vq "압축 영상" && return 1
    return 0
  fi
  echo "$out"; return $rc
}

# ==== 12-03 정리판 _t2go: 명령 뒤에 붙인 값은 launch 인자로 켤 때 바로 넘김 (뒤에서 param set 하던 방식 폐기) ====
# 붙일 수 있는 것: inner|inside|center (코너), sl3|nosl3 (회피 방향 격자 켜기/끄기), area|hybrid (차선 점 출처), 그 밖 = 녹화 이름 태그
# 녹화 토픽은 ~/tt02_claude/rec_topics.txt 에서 매번 새로 읽음 (터미널 다시 불러오기 필요 없음)
_t2topics() { grep -v '^#' ~/tt02_claude/rec_topics.txt | tr '\n' ' '; }
_t2go() (
  kind=$1; mode=$2; shift 2
  corner=""; heading=""; lsrc=""; tag=""
  for a in "$@"; do case "$a" in
    inner|inside|center) corner=$a;; sl3) heading=true;; nosl3) heading=false;; area|hybrid) lsrc=$a;; *) tag="${tag}_$a";; esac; done
  [ -n "$heading" ] && [ "$kind" != avoid ] && { echo "!! sl3/nosl3 는 회피에서만"; exit 1; }
  p=$(ps -ef | grep -Ei 'drive_node|lane_points_node|lane_follow_node|avoid_node|park_run_node|lidar_odom_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/녹화 노드가 있습니다. t2stop 으로 끄고 다시:"; echo "$p" | awk '{print "   " $2, $8, $9}'; exit 1; }
  t2env || exit 1
  t2lanewarm || exit 1
  T2_REC_TOPICS=$(_t2topics)
  if [ -n "$lsrc" ]; then
    E=$(grep -m1 '^    area_engine:' $T2_WS/src/tt02_lane_follow/config/lane_test.yaml | awk '{print $2}')
    [ -f "$E" ] || { echo "!! area 엔진 없음: $E (t2areaengine)"; exit 1; }
  fi
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 켜지 않습니다. 터미널 1에서 t2sens"; exit 1; }
  desc="$kind $mode${corner:+ 코너=$corner}${heading:+ 방향격자=$heading}${lsrc:+ 차선점=$lsrc}"
  if [ "$mode" != dry ]; then
    echo "!! 실제 PWM: $desc. $([ $mode = run ] && echo '바퀴가 돌아 차가 달립니다' || echo '조향만, 속도 0. 바퀴 띄우기')"
    read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  fi
  name=${kind}_${mode}_$(date +%m%d_%H%M%S)${corner:+_$corner}${heading:+_h$heading}${lsrc:+_$lsrc}$tag
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  [ $kind != lane ] && cp $T2_WS/src/tt02_mission_test/config/$kind.yaml $T2_BAGS/${name}_$kind.yaml
  echo "$desc" > $T2_BAGS/${name}_args.txt; cp $T2_WS/src/tt02_bringup/config/vehicle.yaml $T2_BAGS/${name}_vehicle.yaml   # 12-04 차 모델
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  setsid -w ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  sleep 1; kill -0 $rpid 2>/dev/null || { echo "!! 녹화가 안 켜짐: $T2_BAGS/${name}_rec.log"; kill $tpid; exit 1; }
  echo "== 녹화 켜짐: $T2_BAGS/$name ($desc)"
  ( sleep 15; python3 ~/tt02_claude/tools/topic_rate.py /lane/points 5 2>/dev/null | sed 's/^/>> /' ) &
  trap ':' INT
  case $mode in dry) args="";; steer) args="dry_run:=false";; run) args="dry_run:=false run:=true";; esac
  la="${corner:+corner:=$corner} ${lsrc:+lane_source:=$lsrc}"
  if [ $kind = lane ]; then ros2 launch tt02_lane_follow lane_test.launch.py drive:=true camera:=false $args $la
  else ros2 launch tt02_mission_test mission_test.launch.py mission:=$kind camera:=false $args $la ${heading:+heading:=$heading}; fi
  _t2kill_group $rpid; kill $tpid 2>/dev/null
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw(/compressed)?|scan|encoder/hz|lane/points|odom|avoid/state|park/state|drive) " | sed 's/Serialization Format.*//'
  p=$(ps -ef | grep -E 'drive_node|lane_to_drive|lidar_odom_node' | grep -v grep); [ -n "$p" ] && echo "!! 아직 남은 노드가 있습니다: t2stop"
)
t2lane()           { _t2go lane dry "$@"; }
t2avoid()          { _t2go avoid dry "$@"; }
t2park()           { _t2go park dry "$@"; }
t2PWM_lane_steer() { _t2go lane steer "$@"; }
t2PWM_avoid_steer(){ _t2go avoid steer "$@"; }
t2PWM_park_steer() { _t2go park steer "$@"; }
t2PWM_lane_run()   { _t2go lane run "$@"; }
t2PWM_avoid_run()  { _t2go avoid run "$@"; }
t2PWM_park_run()   { _t2go park run "$@"; }
eval "_t2rec_safe_1203() $(declare -f _t2rec_safe | tail -n +2)"
_t2rec_safe() { T2_REC_TOPICS=$(_t2topics); _t2rec_safe_1203 "$@"; }
eval "_t2straight_1203() $(declare -f t2PWM_straight_test | tail -n +2)"
t2PWM_straight_test() { T2_REC_TOPICS=$(_t2topics); _t2straight_1203 "$@"; }

# ---- 12-03 원 돌기 시험 (조향 각도 표 다시 재기): t2PWM_circle_test left|right [거리 m=5] [속도=0.3]. 최대 조향으로 원을 돌며 녹화, LiDAR 로 실제 반경을 잼 ----
t2PWM_circle_test() (
  side=${1:-left}; dist=${2:-5.0}; v=${3:-0.3}
  case $side in left) st=0.33;; right) st=-0.33;; *) echo "사용: t2PWM_circle_test left|right [거리 m] [속도]"; exit 1;; esac
  echo "== 원 돌기: $side 최대 조향($st rad), ${dist} m, ${v} m/s. 주변 반경 1.5 m 비우기"
  T2_REC_TOPICS=$(_t2topics)
  p=$(ps -ef | grep -Ei 'drive_node|lane_to_drive|lane_points_node|lane_follow_node|avoid_node|park_run_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 노드가 있습니다 (t2stop)"; exit 1; }
  t2env || exit 1
  _t2check_sens || { echo "!! 센서가 다 안 나와서 출발하지 않습니다 (t2sens)"; exit 1; }
  read -p "!! 실제 PWM. 진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  name=circle_${side}_$(date +%m%d_%H%M%S); mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_bringup/config/tt02.yaml $T2_BAGS/${name}_tt02.yaml; cp $T2_WS/src/tt02_bringup/config/vehicle.yaml $T2_BAGS/${name}_vehicle.yaml
  setsid -w ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  setsid -w ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false > $T2_BAGS/${name}_launch.log 2>&1 & lpid=$!
  trap '_t2kill_group $lpid; _t2kill_group $rpid' EXIT
  sleep 5; trap ':' INT
  python3 ~/tt02_claude/tools/straight_test.py $dist $v - $st
  sleep 1; _t2kill_group $lpid; sleep 1; _t2kill_group $rpid; trap - EXIT
  echo "== 녹화 저장: $T2_BAGS/$name (끝나면 '원 끝'이라고 알려 주세요)"
)

# ---- 12-03 출발까지 빠르게: 센서 확인을 노드 하나로 약 3초 (예전 10~25초), 차선 추적기 미리 번역은 동시에 ----
_t2check_sens() { python3 ~/tt02_claude/tools/sens_check.py 2.5 2>/dev/null; }
eval "_t2lanewarm_1203() $(declare -f t2lanewarm | tail -n +2)"
t2lanewarm() { _t2lanewarm_1203 > /tmp/t2lanewarm_$$.log 2>&1 & echo "== 차선 추적기 미리 번역 (뒤에서)"; }

# ---- 12-03 조향 서보 끝값 찾기 (도균): t2steer_limit_test left|right. 차를 들어 올리고! 스로틀 중립, 녹화 없음 ----
t2steer_limit_test() (
  side=${1:-left}; case $side in left|right) ;; *) echo "사용: t2steer_limit_test left|right"; exit 1;; esac
  p=$(ps -ef | grep -Ei 'drive_node|lane_to_drive|lane_follow_node|avoid_node|park_run_node' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행 노드가 있습니다 (t2stop)"; exit 1; }
  t2env || exit 1
  echo "!! 실제 조향 PWM (스로틀 중립). 차를 들어 올려 바퀴가 바닥에 안 닿게. 1840/1345 µs 밖으로 10 µs씩 감 (한계 1950/1250)"
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  Y=$T2_WS/src/tt02_bringup/config/tt02.yaml
  setsid -w ros2 run tt02_drive drive_node --ros-args --params-file $Y --params-file $T2_WS/src/tt02_bringup/config/vehicle.yaml -r __node:=drive -p dry_run:=false \
    -p "vehicle.steer_us:=[1250.0, 1602.0, 1950.0]" -p "vehicle.steer_angle_rad:=[-1.0, 0.0, 1.0]" > /tmp/t2steer_limit_drive.log 2>&1 & dpid=$!
  trap '_t2kill_group $dpid' EXIT
  sleep 3; kill -0 $dpid 2>/dev/null || { echo "!! drive 가 안 켜짐: /tmp/t2steer_limit_drive.log"; exit 1; }
  python3 ~/tt02_claude/tools/steer_limit_test.py $side 1.5
)

# ---- 12-06 조향 반응 시험 (sim-to-real, 도균 승인 12-06 20:31): t2PWM_steer_step lift|floor [항목=all] [속도=0.3]
#      lift = 바퀴 들고 속도 0 (먼저 이것). floor = 바닥 저속, 항목 하나씩 (step08 step17 step25 sq1 sq2 sq4). 녹화함 ----
t2PWM_steer_step() (
  mode=${1:-lift}; item=${2:-all}; v=${3:-0.3}
  case $mode in lift|floor) ;; *) echo "사용: t2PWM_steer_step lift|floor [항목=all] [속도=0.3]"; exit 1;; esac
  p=$(ps -ef | grep -Ei 'pwm|pololu|drive_node|lane_to_drive|lane_points_node|lane_follow_node|avoid_node|park_run_node|teleop|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 노드가 있습니다 (t2stop)"; echo "$p"; exit 1; }
  t2env || exit 1
  _t2check_sens || { echo "!! 센서가 다 안 나와서 출발하지 않습니다 (t2sens)"; exit 1; }
  if [ $mode = lift ]; then echo "!! 실제 조향 PWM, 속도 0. 차를 들어 바퀴가 바닥에 안 닿게"
  else echo "!! 실제 PWM, 바닥 ${v} m/s. 앞 2 m 비우기. 항목마다 멈추면 차를 다시 놓고 Enter"; fi
  read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  T2_REC_TOPICS="$(_t2topics) /steer_test/cmd /steer_test/phase"
  name=steerstep_${mode}_$(date +%m%d_%H%M%S); mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_bringup/config/tt02.yaml $T2_BAGS/${name}_tt02.yaml; cp $T2_WS/src/tt02_bringup/config/vehicle.yaml $T2_BAGS/${name}_vehicle.yaml
  setsid -w ros2 bag record -o $T2_BAGS/$name $T2_REC_TOPICS > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  setsid -w ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false > $T2_BAGS/${name}_launch.log 2>&1 & lpid=$!
  trap '_t2kill_group $lpid; _t2kill_group $rpid' EXIT
  sleep 5; trap ':' INT
  python3 ~/tt02_claude/tools/steer_step_test.py $mode $item $v
  sleep 1; _t2kill_group $lpid; sleep 1; _t2kill_group $rpid; trap - EXIT
  echo "== 녹화 저장: $T2_BAGS/$name"
)
