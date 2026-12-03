#!/bin/bash
# 대회 노드 동시 실행 부하 측정 (dry run, PWM 없음). 도메인 77 (실차 42와 분리).
# 사용: run_load_test.sh <출력폴더> [대기초 120] [CPU단계초 300] [전체단계초 600]
# 단계 A: 아무 노드 없음 / B: 카메라대리+차선(실제)+drive dry+엔코더대리+ICP+EKF대리+미션대리4+녹화 / C: B + 학습모델 2개

OUT=$1; TA=${2:-120}; TB=${3:-300}; TC=${4:-600}
D=$(cd "$(dirname "$0")" && pwd)
SEG=${ENGINE_SEG:-$D/seg_proxy.engine}; DET=${ENGINE_DET:-$D/det_proxy.engine}
BAG=${BAG:-$HOME/tt02_bags/1124/run_hi_1_143217}
mkdir -p "$OUT"; cd "$OUT"
source /opt/ros/jazzy/setup.bash; source ~/tt02_ws_song2/install/setup.bash
export ROS_DOMAIN_ID=77
PIDS=()
N=0
bg() { N=$((N+1)); setsid "$@" > "log_${N}_$(basename "$2" 2>/dev/null | tr -c 'a-zA-Z0-9_\n' _ | cut -c1-30)_$(basename "$3" 2>/dev/null | tr -c 'a-zA-Z0-9_\n' _ | cut -c1-20).txt" 2>&1 & PIDS+=($!); }
mark() { echo "$(date +%s.%N) $1" >> phases.txt; echo "[$(date +%T)] $1"; }
cleanup() { for p in "${PIDS[@]}"; do kill -INT -- -$p 2>/dev/null; done; sleep 3; for p in "${PIDS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
trap cleanup EXIT
echo "seg=$SEG det=$DET bag=$BAG $(nvpmodel -q 2>/dev/null | head -1)" > setup.txt
bg tegrastats --interval 1000 --logfile "$OUT/tegrastats.txt"
bg python3 "$D/sampler.py" "$OUT/proc.csv"
mark A_idle; sleep "$TA"
mark B_start
bg python3 "$D/cam_proxy.py" "$BAG" 30
sleep 8
bg ros2 bag play "$BAG" --loop --topics /scan /tf_static
bg python3 "$D/enc_proxy.py" 1150
bg ros2 launch tt02_lane_follow lane_test.launch.py camera:=false drive:=true dry_run:=true run:=true
bg python3 "$D/icp_node.py"
bg python3 "$D/ekf_proxy.py"
for k in 1 2 3 4; do bg python3 "$D/mission_proxy.py" $k; done
bg python3 "$D/probe.py" "$OUT/probe.csv"
bg ros2 bag record -o "$OUT/rec" /camera/image_raw/compressed /camera/camera_info /scan /lane/points /lane/proc_ms \
   /lane_follow/steer_rad /lane_follow/speed_mps /lane_follow/debug /lane_to_drive/state /drive_auto /drive /drive/output_us /encoder/hz /rosout
sleep 15; mark B_steady; sleep "$TB"
mark C_start
bg python3 "$D/trt_node.py" lane_seg "$SEG" seg
bg python3 "$D/trt_node.py" sign_det "$DET" det
sleep 15; mark C_steady; sleep "$TC"
mark END
