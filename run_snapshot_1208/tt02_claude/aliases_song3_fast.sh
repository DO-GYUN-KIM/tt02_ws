# 12-07 song3 속도 fast 판 (값: fast.yaml) 명령. aliases.sh, aliases_song3.sh 다음에 불러야 함:
#   source ~/tt02_claude/aliases_song3_fast.sh
# s3lane_fast / s3avoid_fast          : PWM 없음 (값 확인용)
# s3PWM_lane_run_fast / s3PWM_avoid_run_fast : 실제 주행. 녹화 이름 끝에 _fast
# 원래 s3XXX 와 같은 일을 하되 'ros2 launch' 만 ~/tt02_claude/fast_song3/*_fast.launch.py 로 바꿈.
# 바꾸는 값: ~/tt02_claude/fast_song3/fast.yaml (song3 yaml 은 안 고침). 이 파일을 지우면 끝.
T2_FAST_DIR_SONG3=~/tt02_claude/fast_song3
ros2() {
  if [ -n "$T2_FAST_ON" ] && [ "$1" = launch ]; then
    local k=""
    case "$2 $3" in
      "tt02_lane_follow lane_test.launch.py") k=lane;;
      "tt02_mission_test mission_test.launch.py") k=mission;;
    esac
    if [ -n "$k" ]; then
      shift 3
      echo "== 속도 fast 판 (값: fast.yaml): $T2_FAST_DIR_SONG3/fast.yaml"; grep -E '^  [a-z_]+:' $T2_FAST_DIR_SONG3/fast.yaml | sed 's/^/   /'
      [ -n "$name" ] && [ -n "$T2_BAGS" ] && cp $T2_FAST_DIR_SONG3/fast.yaml $T2_BAGS/${name}_fast.yaml
      command ros2 launch $T2_FAST_DIR_SONG3/${k}_fast.launch.py "$@"; return
    fi
  fi
  command ros2 "$@"
}
s3lane_fast()          { local T2_FAST_ON=1; s3lane "$@" fast; }
s3avoid_fast()         { local T2_FAST_ON=1; s3avoid_dry "$@" fast; }   # PWM 없음
s3PWM_lane_run_fast()  { local T2_FAST_ON=1; s3PWM_lane_run "$@" fast; }
s3PWM_avoid_run_fast() { local T2_FAST_ON=1; s3PWM_avoid_run "$@" fast; }
type s3PWM_lane_run >/dev/null 2>&1 || echo "!! s3 명령이 없습니다. aliases_song3.sh 를 먼저 불러야 합니다"
