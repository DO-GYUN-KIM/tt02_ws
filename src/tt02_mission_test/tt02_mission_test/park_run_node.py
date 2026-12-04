"""주차 시험 노드 (전진 한 번 꺾기, 폐루프). 2026-12-01 첫 실차 시험용 최소 형태. 계산은 park_core (parking_1201 초안).

미션 상태기계가 아직 없어서 이 노드를 켜면 바로 SEARCH (start_active). 차선 추종 출력은 avoid_node와 같은 방식으로 받음:
  lane_follow 출력 -> /lane_follow_raw/... -> (이 노드) -> /lane_follow/steer_rad·speed_mps -> lane_to_drive
SEARCH : 차선 추종 그대로. 카메라 흰 가로선(/lane/white_line_dist, 뒷축 앞 m)과 LiDAR 오른쪽 옆 칸 장애물 두 개로 칸 위치 추정.
         차로 방향·옆 위치는 차선 추종 값(/lane_follow/debug e0, psi0)을 씀 (차 방향을 쓰면 2 m 앞 칸이 10~20 cm 틀어짐 [시뮬]).
TURN   : entry_require 근거가 모이고 필요한 곡률이 1/r_plan에 닿으면 꺾기 시작. LiDAR로 칸을 다시 재며 원호 곡률로 조향.
STOP   : 칸 가운데가 차체 가운데 옆에 오면 속도 0. 노드를 다시 켤 때까지 계속 0.
위치(odom): robot_localization 없음 -> 엔코더 거리 + 내가 낸 조향(자전거 모델)으로 이 노드 안에서 적분.
출력: /park/state Float32MultiArray [상태(0 WAIT/1 SEARCH/2 TURN/3 STOP), x, y, 방향, 칸x, 칸y, 근거(0 없음/1 LiDAR/2 카메라),
       카메라칸 있음, LiDAR칸 있음, 조향, 속도, 남은 앞거리, e0, psi0]
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, Float32MultiArray

from .park_core import ParkController, DEFAULT_CFG
from .common import EncDist, scan_xy, to_frame, LaneObs, OdomFollow

STATE_CODE = {'WAIT': 0, 'SEARCH': 1, 'TURN': 2, 'STOP': 3}
SRC_CODE = {'none': 0, 'lidar': 1, 'camera': 2}


class ParkRunNode(Node):
    def __init__(self):
        super().__init__('park')
        for k, v in DEFAULT_CFG.items():
            self.declare_parameter(k, list(v) if isinstance(v, tuple) else v)
        P = self.declare_parameter
        P('enable', False)                 # launch run:=true 일 때만 true. false면 꺾는 중 속도 0
        P('start_active', True)            # 미션 관리자 없음: 켜자마자 SEARCH
        P('wb', 0.257)
        P('lidar_x', 0.283); P('lidar_yaw_offset', math.pi)
        P('self_filter_r', 0.18)           # LiDAR 차 자기 몸 거르기 [측정 12-01 녹화분석]
        P('scan_max_range', 2.5)
        P('cluster_gap', 0.06); P('cluster_min_pts', 3); P('cluster_max_size', 0.5)
        P('enc_k0', 0.000887); P('enc_timeout_s', 0.5)
        P('lane_timeout_s', 0.3)
        P('white_line_min', 0.30); P('white_line_max', 1.40)   # 이 범위 밖 가로선 거리는 안 믿음 [가정]
        P('ctrl_hz', 20.0)
        P('lane_yaw_src', 'psi')           # 12-03 시험: 차로 방향을 psi = 차 방향 + 카메라 psi0 (12-01) / car = 차 방향만 (카메라 psi0 안 씀)
        P('odom_source', 'internal')       # 12-03: internal = 엔코더+낸 조향 / lidar = lidar_odom 노드 /odom. 끊기면 엔코더로 이어감
        g = self.g
        cfg = {k: (tuple(g(k)) if isinstance(DEFAULT_CFG[k], tuple) else g(k)) for k in DEFAULT_CFG}
        self.ctl = ParkController(cfg)
        if g('start_active'):
            self.ctl.activate()
        self.enc = EncDist(float(g('enc_k0')))
        self.lane = LaneObs()
        self.car = [0.0, 0.0, 0.0]
        self.steer = 0.0; self.v_out = 0.0; self.raw_v = 0.0
        self.t_enc = -1e9
        self.o = dict(state=self.ctl.state)
        self.pub_d = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pub_v = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.pub_st = self.create_publisher(Float32MultiArray, '/park/state', 10)
        self.create_subscription(Float32, '/lane_follow_raw/steer_rad', self.on_raw_d, 10)
        self.create_subscription(Float32, '/lane_follow_raw/speed_mps', self.on_raw_v, 10)
        self.create_subscription(Float32MultiArray, '/lane_follow/debug', lambda m: self.lane.update(m.data, self.now()), 10)
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 20)
        self.of = OdomFollow()
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Float32, '/lane/white_line_dist', self.on_line, 5)
        self.create_timer(1.0 / g('ctrl_hz'), self.tick)
        self.get_logger().info(f"park 시작: 상태 {self.ctl.state}, enable={g('enable')}, entry_require={g('entry_require')}, "
                               f"칸 {g('slot_w')}x{g('slot_d')} m, obst_half {g('obst_half')}")

    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def driving_lane(self):
        return self.ctl.state in ('WAIT', 'SEARCH')

    def on_raw_d(self, m):
        if self.driving_lane():
            self.steer = float(m.data); self.pub_d.publish(m)

    def on_raw_v(self, m):
        self.raw_v = float(m.data)
        if self.driving_lane():
            self.pub_v.publish(m)

    def on_enc(self, m):
        if len(m.data) < 3:
            return
        self.t_enc = self.now()
        ds = self.enc.step(float(m.data[2]))
        if ds > 0 and not (self.g('odom_source') == 'lidar' and self.of.fresh(self.now())):
            x, y, th = self.car
            self.car = [x + ds * math.cos(th), y + ds * math.sin(th), th + ds / self.g('wb') * math.tan(self.steer)]

    def on_odom(self, m):
        q = m.pose.pose.orientation
        was = self.of.fresh(self.now())
        self.of.update(m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w), self.now())
        if self.g('odom_source') != 'lidar':
            return
        if not was or self.of.p0 is None:
            self.of.anchor(self.car)
        self.car = self.of.pose()

    def lane_ref(self):
        """차로 가운데 위 한 점과 차로 방향 (odom). 차선이 안 보이면 None"""
        if not self.lane.good(self.now(), self.g('lane_timeout_s')):
            return None
        x, y, th = self.car; e0 = self.lane.e0
        return x - e0 * math.sin(th), y + e0 * math.cos(th), th + (0.0 if self.g('lane_yaw_src') == 'car' else self.lane.psi0)

    def on_line(self, m):
        dist = float(m.data)
        if self.ctl.state != 'SEARCH' or self.ctl.est.cam is not None:
            return
        if not (self.g('white_line_min') <= dist <= self.g('white_line_max')) or not self.lane.good(self.now(), self.g('lane_timeout_s')):
            return
        self.ctl.est.on_white_line(tuple(self.car), dist, -self.lane.e0, self.lane.psi0)
        self.get_logger().info(f"카메라 흰 가로선: 뒷축 앞 {dist:.2f} m -> 칸 가운데(카메라) {self.ctl.est.cam[0]:.2f}, {self.ctl.est.cam[1]:.2f}")

    def on_scan(self, msg):
        if self.ctl.state not in ('SEARCH', 'TURN'):
            return
        if self.ctl.est.lane_yaw is None:
            ref = self.lane_ref()
            if ref is None:
                return               # 차로 방향을 모르면 옆 칸 판정을 하지 않음
            self.ctl.est.set_lane(*ref)
        P = scan_xy(msg, self.g('lidar_x'), self.g('lidar_yaw_offset'), self.g('self_filter_r'), self.g('scan_max_range'))
        pts = to_frame(P, self.car)
        # 이웃 점 간격으로 물체 나누기 -> 물체 가운데 (원본 park_node와 같음)
        clusters, cur = [], []
        for pt in pts:
            if cur and math.dist(pt, cur[-1]) > self.g('cluster_gap'):
                clusters.append(cur); cur = []
            cur.append(pt)
        if cur:
            clusters.append(cur)
        cents = [tuple(np.mean(c, 0)) for c in clusters
                 if len(c) >= self.g('cluster_min_pts') and math.dist(c[0], c[-1]) <= self.g('cluster_max_size')]
        had = self.ctl.est.lidar is not None
        self.ctl.est.on_lidar(cents)
        if not had and self.ctl.est.lidar is not None:
            self.get_logger().info(f"LiDAR 옆 칸 장애물 쌍 찾음 -> 칸 가운데(LiDAR) {self.ctl.est.lidar[0]:.2f}, {self.ctl.est.lidar[1]:.2f}")

    def tick(self):
        prev = self.o.get('state')
        o = self.ctl.step(tuple(self.car))
        self.o = o
        if o['state'] != prev:
            self.get_logger().info(f"park 상태 {prev} -> {o['state']} ({o.get('src', '')})")
        if o.get('warn'):
            self.get_logger().warn(o['warn'], throttle_duration_sec=1.0)
        if o['state'] in ('TURN', 'STOP'):
            k = o.get('kappa') or 0.0
            d = math.atan(self.g('wb') * k)
            v = float(o.get('v') or 0.0)
            if not self.g('enable') or self.now() - self.t_enc > self.g('enc_timeout_s'):
                v = 0.0
            self.steer, self.v_out = d, v
            self.pub_d.publish(Float32(data=float(d)))
            self.pub_v.publish(Float32(data=float(v)))
        est = self.ctl.est
        ctr = o.get('center') or (float('nan'), float('nan'))
        self.pub_st.publish(Float32MultiArray(data=[float(x) for x in (
            STATE_CODE.get(o['state'], -1), *self.car, ctr[0], ctr[1], SRC_CODE.get(o.get('src', 'none'), 0),
            est.cam is not None, est.lidar is not None, self.steer,
            self.v_out if o['state'] in ('TURN', 'STOP') else self.raw_v,
            o.get('center_ahead', float('nan')), self.lane.e0, self.lane.psi0)]))


def main():
    rclpy.init()
    n = ParkRunNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            n.pub_v.publish(Float32(data=0.0))
        except Exception:
            pass
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
