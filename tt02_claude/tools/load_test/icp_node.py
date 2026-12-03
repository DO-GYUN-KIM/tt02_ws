# ICP 오도메트리 노드(측정용 래퍼). 알고리즘은 icp_timing.py(11-24 icp_odom.py와 같은 코드)를 그대로 import.
# /scan 마다 1번 정합, 처리 시간을 /icp/ms 로 냄. 시작값은 직전 이동(등속 가정). 엔코더 예측을 시작값으로 쓰는 버전은 아직 없음.
import sys, os, time, numpy as np, rclpy
sys.path.insert(0, os.path.expanduser('~/tt02_claude/tools'))
import icp_timing as I
from scipy.spatial import cKDTree
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32MultiArray

class Icp(Node):
    def __init__(self):
        super().__init__('icp_odom')
        self.kf = None; self.pose = np.eye(3); self.kfp = np.eye(3); self.last = np.zeros(3)
        self.pub = self.create_publisher(Float32MultiArray, '/icp/ms', 10)
        self.create_subscription(LaserScan, '/scan', self.on, qos_profile_sensor_data)
    def on(self, m):
        t0 = time.perf_counter()
        P = I.pts(np.array(m.ranges, float), m.angle_min, m.angle_increment)
        if self.kf is None or len(P) < 30:
            if len(P) >= 30: self.kf = P; self.tree = cKDTree(P); self.N, self.good = I.normals(P, self.tree)
            return
        guess = I.v(np.linalg.inv(self.kfp) @ self.pose @ I.T(self.last))
        x, nm, rms = I.icp(P, self.kf, self.tree, self.N, self.good, guess)
        if nm < 30: x = guess
        newp = self.kfp @ I.T(x); self.last = I.v(np.linalg.inv(self.pose) @ newp); self.pose = newp
        if np.hypot(*x[:2]) > 0.25 or abs(x[2]) > 0.15:
            self.kfp = self.pose; self.kf = P; self.tree = cKDTree(P); self.N, self.good = I.normals(P, self.tree)
        self.pub.publish(Float32MultiArray(data=[(time.perf_counter() - t0) * 1e3, float(nm)]))

def main():
    rclpy.init(); n = Icp()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
