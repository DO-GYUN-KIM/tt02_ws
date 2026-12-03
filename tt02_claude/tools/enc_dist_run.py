# 바닥 거리 시험: lane_to_drive 에 조향 0 / 속도 v 를 보내다가 엔코더 카운트가 target 만큼 늘면 속도 0.
# 사용: python3 enc_dist_run.py <target_counts> <v_mps> <max_s> <out.csv>
# 멈춘 시점 카운트와 2초 뒤(관성 포함) 카운트를 출력. max_s 를 넘으면 무조건 멈춤.
import sys, time, rclpy
from std_msgs.msg import Float32, Float32MultiArray
tgt, v, max_s, out = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rclpy.init(); n = rclpy.create_node('enc_dist_run')
ps = n.create_publisher(Float32, '/lane_follow/steer_rad', 10); pv = n.create_publisher(Float32, '/lane_follow/speed_mps', 10)
c = [None]; st = [None]
n.create_subscription(Float32MultiArray, '/encoder/hz', lambda m: c.__setitem__(0, m.data[2]), 10)
n.create_subscription(Float32MultiArray, '/lane_to_drive/state', lambda m: st.__setitem__(0, list(m.data)), 10)
f = open(out, 'w'); f.write('t,count,us,v_enc,fault\n')
t_end = time.time() + 3
while c[0] is None and time.time() < t_end: rclpy.spin_once(n, timeout_sec=0.05)
if c[0] is None: print('엔코더 메시지 없음, 중단'); sys.exit(1)
c0 = c[0]; t0 = time.time(); why = 'max_s'
try:
    while time.time() - t0 < max_s:
        ps.publish(Float32(data=0.0)); pv.publish(Float32(data=v)); rclpy.spin_once(n, timeout_sec=0.02)
        s = st[0] or [0]*8
        f.write(f"{time.time()-t0:.3f},{c[0]-c0:.0f},{s[1]:.1f},{s[3]:.3f},{s[6]:.0f}\n")
        if c[0] - c0 >= tgt: why = 'target'; break
        if s[6] in (3.0, 4.0, 5.0): why = f'fault{s[6]:.0f}'; break
finally:
    c_stop = c[0] - c0; t_stop = time.time() - t0
    t2 = time.time() + 2
    while time.time() < t2:
        ps.publish(Float32(data=0.0)); pv.publish(Float32(data=0.0)); rclpy.spin_once(n, timeout_sec=0.05)
    f.close()
print(f"멈춘 이유={why} 시간={t_stop:.2f}s 멈춤명령시 카운트={c_stop:.0f} 2초뒤 카운트={c[0]-c0:.0f}")
