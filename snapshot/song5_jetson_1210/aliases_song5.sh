# 12-09 song5 워크스페이스용 명령: aliases_song4.sh 와 같은 방식 (t2XXX -> s5XXX, 워크스페이스·녹화 폴더만 song5)
#   ~/tt02_ws_song5 = 전체 주행(미션 상태머신) race.launch.py 가 있는 워크스페이스
#   예) s5sens, s5race, s5PWM_race, s5rec, s5ps, s5stop ...   (t2XXX = song2, s3XXX = song3, s4XXX = song4 그대로)
# .bashrc 에는 안 넣음. 쓸 때: source ~/tt02_claude/aliases_song5.sh  (aliases.sh 가 이미 불린 터미널에서)
# 녹화: s5XXX 녹화는 ~/tt02_claude/bags_song5
type t2env >/dev/null 2>&1 || { echo "!! t2 명령이 없습니다. aliases.sh 를 먼저 불러야 합니다"; return 1 2>/dev/null || exit 1; }
T2_WS_SONG5=~/tt02_ws_song5
T2_BAGS_SONG5=~/tt02_claude/bags_song5
mkdir -p $T2_BAGS_SONG5
for _f in $(compgen -A function | grep '^t2'); do
  eval "s5${_f#t2}() { local T2_WS=\$T2_WS_SONG5 T2_BAGS=\$T2_BAGS_SONG5; $_f \"\$@\"; }"
done
unset _f
# ---- song5 녹화 토픽: 공용 rec_topics.txt (t2/s3/s4 도 씀) 는 안 고침. T2_WS 가 song5 일 때만 _t2topics 뒤에 붙임 ----
S5_EXTRA_TOPICS="/encoder/state /mission/state /mission/event /light/front /cone/state /cone/cmd/steer_rad /stop_line/state"
if ! declare -f _t2topics 2>/dev/null | grep -q _s5topics_mark; then
  eval "_s5topics_prev_t2topics() $(declare -f _t2topics | tail -n +2)"
  _t2topics() {
    : _s5topics_mark
    local t x; t=$(_s5topics_prev_t2topics)
    if [ -n "$T2_WS_SONG5" ] && [ "$T2_WS" = "$T2_WS_SONG5" ]; then
      for x in $S5_EXTRA_TOPICS; do [[ " $t " == *" $x "* ]] || t="$t $x"; done
    fi
    echo "$t"
  }
fi
# ---- 전체 주행 race.launch.py: s5race (PWM 없음) / s5PWM_race_steer (조향만) / s5PWM_race (실주행) ----
#   센서는 터미널 1에서 s5sens (카메라 포함) -> 여기서는 camera:=false. 녹화 자동, Ctrl+C 로 같이 끔. 뒤에 붙인 말은 녹화 이름 태그
# 12-10 프로세스별 CPU 로그 (pidstat 없음 -> top). 1초마다: === 시각 + top 머리 5줄 + CPU 높은 25개 (명령줄 전체 = ROS 노드 이름)
#   $1 = 로그 파일, $2 = 지켜볼 PID (그게 끝나면 스스로 멈춤). 자기 프로세스 그룹으로 떠서 kill -- -PID 로 top 까지 같이 끔
_s5cpulog() {
  exec setsid bash -c '
    top -b -d 1 -c -w 400 | awk -W interactive '"'"'/^top - /{print "=== " strftime("%Y-%m-%d %H:%M:%S"); h=1; n=0}
      h{print; if ($1=="PID") {h=0; n=25}; next} n>0 && NF{print; n--} {fflush()}'"'"' > "$1" &
    while kill -0 "$2" 2>/dev/null; do sleep 1; done; kill 0' _ "$1" "$2"
}
_s5race() (   # $1 = dry|steer|run, 나머지 = 태그
  local T2_WS=$T2_WS_SONG5 T2_BAGS=$T2_BAGS_SONG5
  mode=$1; shift; tag=""; start=""; for a in "$@"; do case $a in start:=*) start=${a#start:=};; *) tag="${tag}_$a";; esac; done
  [ -n "$start" ] && { tag="${tag}_start$start"; echo "== 시작 미션: $start"; }
  p=$(ps -ef | grep -Ei 'drive_node|cmd_mux_node|lane_points_node|lane_follow_node|avoid_node|park_run_node|cone_node|mission_sm_node|lidar_odom_node|ros2 bag record' | grep -v grep)
  [ -n "$p" ] && { echo "!! 이미 켜진 주행/녹화 노드가 있습니다. 그 터미널에서 Ctrl+C 또는 s5stop:"; echo "$p" | awk '{print "   " $2, $NF}'; exit 1; }
  t2env || exit 1
  echo "== 센서 확인 (4초)"
  _t2check_sens || { echo "!! 센서가 다 안 나와서 켜지 않습니다. 터미널 1에서 s5sens"; exit 1; }
  if [ "$mode" != dry ]; then
    echo "!! 실제 PWM: 전체 주행 $mode. $([ $mode = run ] && echo '바퀴가 돌아 차가 달립니다' || echo '조향만, 속도 0. 바퀴 띄우기')"
    read -p "진행? [y/N] " a; [ "$a" = y ] || { echo "취소"; exit 0; }
  fi
  name=race_${mode}_$(date +%m%d_%H%M%S)$tag${S5_NOREC:+_norec}
  mkdir -p $T2_BAGS
  cp $T2_WS/src/tt02_lane_follow/config/lane_test.yaml $T2_BAGS/${name}_lane_test.yaml
  for y in mission avoid park stop_line; do cp $T2_WS/src/tt02_mission_test/config/$y.yaml $T2_BAGS/${name}_$y.yaml; done
  tegrastats --interval 1000 --logfile $T2_BAGS/${name}_tegrastats.txt & tpid=$!
  me=$BASHPID; _s5cpulog $T2_BAGS/${name}_cpu.log $me & cpid=$!   # 12-10: 프로세스별 CPU (어느 노드인지 명령줄 전체)
  # 12-10 도균 "녹화만 빠지게": S5_NOREC=1 이면 bag 녹화만 안 함 (tegrastats, cpu.log, yaml 복사는 그대로)
  rpid=""
  if [ -n "$S5_NOREC" ]; then
    echo "== 녹화 꺼짐 (S5_NOREC=1). 로그만: $T2_BAGS/${name}_tegrastats.txt, ${name}_cpu.log"
  else
  ros2 bag record -o $T2_BAGS/$name $(_t2topics) > $T2_BAGS/${name}_rec.log 2>&1 & rpid=$!
  sleep 1; kill -0 $rpid 2>/dev/null || { echo "!! 녹화가 안 켜짐: $T2_BAGS/${name}_rec.log"; kill $tpid; kill -- -$cpid 2>/dev/null; exit 1; }
  echo "== 녹화 켜짐: $T2_BAGS/$name"
  fi
  trap ':' INT
  case $mode in dry) args="";; steer) args="dry_run:=false";; run) args="dry_run:=false run:=true";; esac
  # 12-10 도균: 준비가 다 된 뒤 y 로 출발, 미션 시간은 그때부터. launch 는 뒤에서, 이 터미널 앞에는 ready_go (표 + y 대기)
  #   예전처럼 바로 시작: S5_NOWAIT=1 s5race ...  (race.launch wait_go:=false)
  if [ -n "$S5_NOWAIT" ]; then
    echo "== S5_NOWAIT: 출발 신호 안 기다림 (예전 동작)"
    ros2 launch tt02_mission_test race.launch.py camera:=false ${start:+start_mission:=$start} $args wait_go:=false
  else
    ros2 launch tt02_mission_test race.launch.py camera:=false ${start:+start_mission:=$start} $args < /dev/null & lpid=$!
    ( while kill -0 $lpid 2>/dev/null; do sleep 1; done; pkill -INT -f 'lib/tt02_mission_test/ready_go' ) & wpid=$!   # launch 가 먼저 죽으면 ready_go 도 끔
    echo "== 출발 신호 대기: 표가 전부 ok 로 3초 가면 '준비 완료' -> y Enter 로 출발. Ctrl+C = 전체 끔"
    ros2 run tt02_mission_test ready_go; rc=$?   # 0 = 출발 확인 뒤 ready_go 끝 (12-10 도균 "출발 뒤에는 꺼야")
    if [ $rc = 0 ] && kill -0 $lpid 2>/dev/null; then
      echo "== 주행 중: Ctrl+C 로 전체 종료 (launch + 녹화)"
      wait $lpid 2>/dev/null                    # Ctrl+C 는 위 trap 으로 wait 만 풀림 -> 아래에서 launch 끔
    fi
    kill -INT $lpid 2>/dev/null
    for _i in $(seq 30); do kill -0 $lpid 2>/dev/null || break; sleep 0.5; done
    kill -TERM $lpid 2>/dev/null; wait $lpid 2>/dev/null; kill $wpid 2>/dev/null
  fi
  [ -n "$rpid" ] && { kill -TERM $rpid 2>/dev/null; wait $rpid 2>/dev/null; }
  kill $tpid 2>/dev/null; kill -- -$cpid 2>/dev/null
  [ -z "$rpid" ] && { echo; echo "== 녹화 없음 (S5_NOREC). 로그: $T2_BAGS/${name}_cpu.log"; exit 0; }
  echo; echo "== 녹화 저장: $T2_BAGS/$name"
  ros2 bag info $T2_BAGS/$name 2>/dev/null | grep -E "Duration|Topic: /(camera/image_raw/compressed|scan|encoder/hz|lane/points|mission/state|drive) " | sed 's/Serialization Format.*//'
)
s5race()           { _s5race dry "$@"; }     # PWM 없음 (drive dry_run)
s5PWM_race_steer() { _s5race steer "$@"; }   # 실제 PWM: 조향만, 속도 0 (바퀴 띄우기, y 확인)
s5PWM_race()       { _s5race run "$@"; }     # 실제 PWM: 실주행 (y 확인)
