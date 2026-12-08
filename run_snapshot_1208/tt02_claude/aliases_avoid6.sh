# 12-07 회피 PR6 워크스페이스(~/tt02_ws_avoid6) 명령. aliases.sh 는 고치지 않음.
# 새 터미널에서: source ~/tt02_claude/aliases_avoid6.sh  ->  t2sens / t2avoid / t2PWM_avoid_run ... 이 avoid6 에서 돎
# 원래대로: 새 터미널에서 source ~/tt02_claude/aliases.sh
# 녹화 위치는 그대로 ~/tt02_claude/bags, 이름 끝에 _avoid6 가 붙음 (예: avoid_run_1207_143000_avoid6)
source ~/tt02_claude/aliases.sh
T2_WS=~/tt02_ws_avoid6
eval "_t2go_avoid6() $(declare -f _t2go | tail -n +2)"
_t2go() { _t2go_avoid6 "$@" avoid6; }   # 맨 뒤 값은 녹화 이름 태그가 됨
eval "_t2rec_safe_avoid6() $(declare -f _t2rec_safe | tail -n +2)"
_t2rec_safe() { _t2rec_safe_avoid6 "${1:-rec}_avoid6"; }
echo "회피 PR6 워크스페이스 ($T2_WS)"
