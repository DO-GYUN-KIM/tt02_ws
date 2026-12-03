# 바퀴 띄움 벤치용: 조향/속도 목표를 20 Hz로 N초 publish 하며 /lane_to_drive/state 를 csv로 기록. 끝나면 speed 0 몇 번 보내고 종료.
import sys, time, rclpy
from std_msgs.msg import Float32, Float32MultiArray
steer, v, dur, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
rclpy.init(); n = rclpy.create_node('bench_pub')
ps = n.create_publisher(Float32, '/lane_follow/steer_rad', 10); pv = n.create_publisher(Float32, '/lane_follow/speed_mps', 10)
f = open(out, 'w'); f.write('t,steer,us,v_tgt,v_enc,i,age,fault,hz\n'); t0 = time.time()
n.create_subscription(Float32MultiArray, '/lane_to_drive/state', lambda m: f.write(f"{time.time()-t0:.2f}," + ",".join(f"{x:.3f}" for x in m.data) + "\n"), 10)
time.sleep(1.0)
try:
    while time.time() - t0 < dur:
        ps.publish(Float32(data=steer)); pv.publish(Float32(data=v)); rclpy.spin_once(n, timeout_sec=0.05)
finally:
    for _ in range(10):
        ps.publish(Float32(data=0.0)); pv.publish(Float32(data=0.0)); rclpy.spin_once(n, timeout_sec=0.05)
    f.close()
