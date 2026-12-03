# EKF 대리 (robot_localization 미설치, 11-30 확인). 15상태 EKF 예측 50 Hz + 엔코더 갱신 50 Hz + ICP 갱신 10 Hz를 numpy로.
# robot_localization(C++)보다 무거울 가능성이 큼 (Python) -> 보수적 추정.
import numpy as np, rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

class Ekf(Node):
    def __init__(self):
        super().__init__('ekf_proxy')
        self.x = np.zeros(15); self.P = np.eye(15); self.Q = np.eye(15) * 1e-3
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 10)
        self.create_subscription(Float32MultiArray, '/icp/ms', self.on_icp, 10)
        self.pub = self.create_publisher(Float32MultiArray, '/odom_proxy', 10)
        self.create_timer(0.02, self.predict)
    def predict(self):
        F = np.eye(15); F[0:6, 6:12] = np.eye(6) * 0.02
        self.x = F @ self.x; self.P = F @ self.P @ F.T + self.Q
        self.pub.publish(Float32MultiArray(data=self.x[:6].tolist()))
    def upd(self, H, z, R):
        S = H @ self.P @ H.T + R; K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x); self.P = (np.eye(15) - K @ H) @ self.P
    def on_enc(self, m):
        H = np.zeros((2, 15)); H[0, 6] = 1; H[1, 11] = 1; self.upd(H, np.array([m.data[0] * 1e-3, 0.0]), np.eye(2) * 0.01)
    def on_icp(self, m):
        H = np.zeros((3, 15)); H[0, 0] = H[1, 1] = H[2, 5] = 1; self.upd(H, self.x[[0, 1, 5]], np.eye(3) * 0.01)

def main():
    rclpy.init(); n = Ekf()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
