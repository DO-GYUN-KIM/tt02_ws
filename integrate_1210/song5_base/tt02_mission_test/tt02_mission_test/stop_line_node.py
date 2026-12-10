"""정지선 거리 노드 (12-06, 도균 "세 가지 적용해"). 계산은 stop_line.LineAnchor (ROS 없음, 녹화 재생과 같은 코드).

입력  /lane/white_line_cands  [X 가운데, Y 가운데, X 가까운 끝, X 먼 끝, 점수] x N (lane_points, white_line_pub: true 일 때)
      /odom                   lidar_odom 노드 (뒷축 자세). 회전 속도는 이 자세 이력에서 계산 (엔코더 거리 안 씀)
      /stop_line/arm          std_msgs/Bool. true = 새 선을 찾기 시작(이전 고정 지움), false = 끔. 미션 순서 노드가 켬
출력  /stop_line/state  Float32MultiArray
      [armed, fixed, 앞바퀴->선 남은 거리 m (없으면 nan), 지금 보이는 선 X (nan), 고정에 쓴 수, 멀어서 뺀 수, 회전 중이라 뺀 수, 다른 선이라 뺀 수, 회전 관측으로 대신 고정(1/0)]
이 노드는 거리만 냄. 감속·정지 명령은 미션 순서 노드(아직 없음)가 이 값을 보고 정함.
"""
import math
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32MultiArray

from tt02_common.ros_vehicle import load_vehicle
from .stop_line import AnchorCfg, LineAnchor


class StopLineNode(Node):
    def __init__(self):
        super().__init__('stop_line')
        P = self.declare_parameter
        self.veh = load_vehicle(self)
        P('anchor_max_x', 0.8); P('anchor_min_x', 0.0); P('max_yaw_rate_deg', 10.0)
        P('keep_n', 5); P('max_jump', 0.10)
        P('lane_half', 0.20)          # 차 가운데 ± 이 안에 가운데가 있는 가로선만 (차로 안쪽 폭 0.50 [도면])
        P('min_score', 0.4)
        P('cam_latency_s', 0.08)      # park.yaml 과 같은 값 [측정 12-03]
        P('yaw_rate_window_s', 0.2)   # 회전 속도를 이 시간의 자세 차이로
        P('pub_hz', 30.0)
        g = self.g
        self.cfg = AnchorCfg(anchor_max_x=g('anchor_max_x'), anchor_min_x=g('anchor_min_x'),
                             max_yaw_rate_deg=g('max_yaw_rate_deg'), keep_n=int(g('keep_n')),
                             max_jump=g('max_jump'), wheel_ahead=self.veh.wb)
        self.an = LineAnchor(self.cfg)
        self.armed = False; self.hist = deque(maxlen=200); self.x_vis = float('nan')
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Float32MultiArray, '/lane/white_line_cands', self.on_cands, 5)
        self.create_subscription(Bool, '/stop_line/arm', self.on_arm, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub = self.create_publisher(Float32MultiArray, '/stop_line/state', 10)
        self.create_timer(1.0 / g('pub_hz'), self.tick)
        self.get_logger().info(f"stop_line 시작: 고정은 앞 {self.cfg.anchor_max_x} m 안, 회전 {self.cfg.max_yaw_rate_deg}°/s 미만, "
                               f"앞바퀴 = 뒷축 앞 {self.veh.wb} m")

    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_arm(self, m):
        self.armed = bool(m.data); self.an.reset(); self.x_vis = float('nan')

    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.hist.append((self.now(), m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)))

    def pose_at(self, t):
        if not self.hist:
            return None
        best = min(self.hist, key=lambda h: abs(h[0] - t))
        return best[1:]

    def yaw_rate_at(self, t):
        w = self.g('yaw_rate_window_s')
        a, b = self.pose_at(t - w), self.pose_at(t)
        if a is None:
            return float('inf')
        d = math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))
        return d / w

    def on_cands(self, m):
        if not self.armed or not self.hist:
            return
        d = list(m.data); C = [d[i:i + 5] for i in range(0, len(d) - 4, 5)]
        C = [c for c in C if abs(c[1]) <= self.g('lane_half') and c[4] >= self.g('min_score') and c[2] > 0]
        if not C:
            self.x_vis = float('nan'); return
        c = min(C, key=lambda c: c[2])
        self.x_vis = float(c[2])
        t = self.now() - self.g('cam_latency_s')
        self.an.observe(self.pose_at(t), self.yaw_rate_at(t), float(c[2]))

    def tick(self):
        p = self.pose_at(self.now())
        r = self.an.remaining(p) if (self.armed and p is not None) else None
        a = self.an
        self.pub.publish(Float32MultiArray(data=[float(v) for v in (
            self.armed, a.fixed, r if r is not None else float('nan'), self.x_vis, len(a.pts), a.n_far, a.n_turn, a.n_jump, a.from_turn)]))


def main():
    rclpy.init()
    n = StopLineNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
