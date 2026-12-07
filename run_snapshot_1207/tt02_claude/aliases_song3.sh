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
