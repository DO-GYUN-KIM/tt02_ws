# 미션별 경로 노드 대리 (미구현). 4개 각각: /scan 을 점으로 바꿔 차로 안 장애물 검사(10 Hz),
# /lane/points 로 경로 후보 21개 x 50점 생성·충돌 검사 후 하나 고름(20 Hz). 실제 노드 부하는 [추정].
import sys, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import Float32MultiArray

class Mission(Node):
    def __init__(self, k):
        super().__init__(f'mission_path_{k}')
        self.obs = np.zeros((0, 2)); self.lane = None
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/lane/points', self.on_lane, 1)
        self.pub = self.create_publisher(Float32MultiArray, f'/mission_path_{k}/path', 10)
        self.create_timer(0.05, self.plan)
    def on_scan(self, m):
        r = np.array(m.ranges); a = m.angle_min + m.angle_increment * np.arange(len(r)); ok = np.isfinite(r) & (r > 0.15) & (r < 4)
        P = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]
        self.obs = P[(P[:, 0] > 0) & (np.abs(P[:, 1]) < 0.6)]
    def on_lane(self, m):
        self.lane = np.frombuffer(bytes(m.data), np.float32)[:max(0, (len(m.data) // 4) // 3 * 3)].reshape(-1, 3)[:, :2] if len(m.data) else None
    def plan(self):
        s = np.linspace(0, 1.5, 50); best, bc = None, 1e9
        off = np.linspace(-0.4, 0.4, 21)
        for o in off:
            path = np.c_[s, o * np.sin(np.pi * s / 3.0)]
            c = abs(o)
            if len(self.obs):
                d = np.min(np.linalg.norm(path[:, None] - self.obs[None], axis=2), 1); c += 10 * np.sum(d < 0.2)
            if self.lane is not None and len(self.lane):
                c += 0.1 * np.mean(np.min(np.linalg.norm(path[:, None] - self.lane[None, :200], axis=2), 1))
            if c < bc: bc, best = c, path
        self.pub.publish(Float32MultiArray(data=best.ravel().tolist()))

def main():
    rclpy.init(); n = Mission(sys.argv[1])
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
