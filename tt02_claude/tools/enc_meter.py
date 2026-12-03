# 엔코더 거리 측정 도구 (PWM 없음). 화면에 리셋 뒤 카운트를 계속 보여 줌.
#   Enter 또는 r : 리셋 (지금 카운트를 0으로)
#   숫자 (예 2.0) : 리셋 뒤 실제로 간 거리[m] 입력 -> 기록 저장 (mm/카운트 계산)
#   s : 지금까지 기록 요약     q : 종료
import os, sys, time, threading, rclpy
from std_msgs.msg import Float32MultiArray
OUT = os.path.expanduser(f"~/tt02_claude/tmp/enc_meter_{time.strftime('%m%d_%H%M')}.csv")
K0 = 0.00294   # 현재 설정값 [m/카운트] (lane_test.yaml enc_k0)
rclpy.init(); n = rclpy.create_node('enc_meter'); st = {'c': None, 'hz': 0.0}
def cb(m): st['c'] = m.data[2]; st['hz'] = m.data[0]
n.create_subscription(Float32MultiArray, '/encoder/hz', cb, 10)
threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
while st['c'] is None: time.sleep(0.1)
base = st['c']; rows = []
with open(OUT, 'a') as f: f.write('time,dist_m,counts,mm_per_count\n')
stop = threading.Event()
def show():
    while not stop.is_set():
        d = st['c'] - base
        sys.stdout.write(f"\r  리셋 뒤 카운트 {d:6.0f}  (설정값으로 {d*K0:5.2f} m)  엔코더 {st['hz']:5.0f} Hz   > "); sys.stdout.flush()
        time.sleep(0.2)
print(f"엔코더 거리 측정. Enter/r=리셋, 숫자=실제 거리[m] 기록, s=요약, q=종료\n저장: {OUT}")
threading.Thread(target=show, daemon=True).start()
try:
    for line in sys.stdin:
        x = line.strip().lower()
        if x in ('', 'r'):
            base = st['c']; print("\n  [리셋] 0부터 다시 셉니다")
        elif x == 'q':
            break
        elif x == 's':
            print()
            for r in rows: print(f"  {r[0]:.3f} m  {r[1]:.0f} 카운트  {r[2]:.3f} mm/카운트")
            if rows: print(f"  평균 {sum(r[2] for r in rows)/len(rows):.3f} mm/카운트 (설정값 {K0*1e3:.2f})")
        else:
            try: dist = float(x)
            except ValueError: print("\n  ? Enter/r, 숫자, s, q 중 하나"); continue
            c = st['c'] - base
            if c <= 0: print("\n  카운트가 0이라 기록 안 함"); continue
            mm = dist * 1e3 / c; rows.append((dist, c, mm))
            with open(OUT, 'a') as f: f.write(f"{time.strftime('%H:%M:%S')},{dist},{c:.0f},{mm:.4f}\n")
            print(f"\n  기록: {dist} m / {c:.0f} 카운트 = {mm:.3f} mm/카운트  (설정값 {K0*1e3:.2f}). 다음 측정 전 Enter로 리셋")
finally:
    stop.set(); print(f"\n저장됨: {OUT}"); rclpy.try_shutdown()
