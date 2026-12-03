# /encoder/hz 누적 카운트를 시각과 함께 계속 기록 (변할 때만 + 1초마다)
import sys, time, rclpy
from std_msgs.msg import Float32MultiArray
rclpy.init(); n = rclpy.create_node('enc_log'); f = open(sys.argv[1], 'a', buffering=1); last = [None, 0.0]
def cb(m):
    c = m.data[2]; t = time.time()
    if c != last[0] or t - last[1] > 1.0:
        f.write(f"{time.strftime('%H:%M:%S')},{t:.2f},{c:.0f}\n"); last[0], last[1] = c, t
n.create_subscription(Float32MultiArray, '/encoder/hz', cb, 10); rclpy.spin(n)
