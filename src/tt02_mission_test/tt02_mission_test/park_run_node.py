"""주차 시험 노드 (전진 한 번 꺾기, 폐루프). 2026-12-01 첫 실차 시험용 최소 형태. 계산은 park_core (parking_1201 초안).

미션 상태기계가 아직 없어서 이 노드를 켜면 바로 SEARCH (start_active). 차선 추종 출력은 avoid_node와 같은 방식으로 받음:
  lane_follow 출력 -> /lane_follow_raw/... -> (이 노드) -> /lane_follow/steer_rad·speed_mps -> lane_to_drive
SEARCH : 차선 추종 그대로. 카메라 흰 가로선(/lane/white_line_dist, 뒷축 앞 m)과 LiDAR 오른쪽 옆 칸 장애물 두 개로 칸 위치 추정.
         차로 방향·옆 위치는 차선 추종 값(/lane_follow/debug e0, psi0)을 씀 (차 방향을 쓰면 2 m 앞 칸이 10~20 cm 틀어짐 [시뮬]).
TURN   : entry_require 근거가 모이고 필요한 곡률이 1/r_plan에 닿으면 꺾기 시작. LiDAR로 칸을 다시 재며 원호 곡률로 조향.
STOP   : 칸 가운데가 차체 가운데 옆에 오면 속도 0. 노드를 다시 켤 때까지 계속 0.
위치: lidar_odom 의 /odom (엔코더+조향 예측 -> ICP -> 벽 각도). 12-04 정리 C: 이 노드 안 엔코더 적분 사본 없앰, 끊기면 속도 0.
차 모델(휠베이스, 조향 한계, 차체 가운데, LiDAR 장착값)은 tt02_bringup/config/vehicle.yaml.
출력: /park/state Float32MultiArray [상태(0 WAIT/1 SEARCH/2 TURN/3 STOP), x, y, 방향, 칸x, 칸y, 근거(0 없음/1 LiDAR/2 카메라),
       카메라칸 있음, LiDAR칸 있음, 조향, 속도, 남은 앞거리, e0, psi0]
"""
import math
import numpy as np
import rclpy
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.geom import to_frame
from .park_core import ParkController, DEFAULT_CFG
from .mission_base import MissionNode

STATE_CODE = {'WAIT': 0, 'SEARCH': 1, 'TURN': 2, 'STOP': 3}
SRC_CODE = {'none': 0, 'lidar': 1, 'camera': 2}


class ParkRunNode(MissionNode):
    def __init__(self):
        super().__init__('park', scan_max_range=2.5)
        for k, v in DEFAULT_CFG.items():
            self.declare_parameter(k, list(v) if isinstance(v, tuple) else v)
        P = self.declare_parameter
        P('start_active', True)            # 미션 관리자 없음: 켜자마자 SEARCH
        P('cluster_gap', 0.06); P('cluster_min_pts', 3); P('cluster_max_size', 0.5)
        P('white_line_min', 0.30); P('white_line_max', 1.40)   # 이 범위 밖 가로선 거리는 안 믿음 [가정]
        P('ctrl_hz', 20.0)
        P('lane_yaw_src', 'psi')           # 12-03 시험: 차로 방향을 psi = 차 방향 + 카메라 psi0 (12-01) / car = 차 방향만 (카메라 psi0 안 씀)
        g = self.g
        cfg = {k: (tuple(g(k)) if isinstance(DEFAULT_CFG[k], tuple) else g(k)) for k in DEFAULT_CFG}
        self.ctl = ParkController(cfg, self.veh)
        if g('start_active'):
            self.ctl.activate()
        self.o = dict(state=self.ctl.state)
        self.pub_st = self.create_publisher(Float32MultiArray, '/park/state', 10)
        self.create_subscription(Float32, '/lane/white_line_dist', self.on_line, 5)
        self.create_timer(1.0 / g('ctrl_hz'), self.tick)
        self.get_logger().info(f"park 시작: 상태 {self.ctl.state}, enable={g('enable')}, entry_require={g('entry_require')}, "
                               f"칸 {g('slot_w')}x{g('slot_d')} m, obst_half {g('obst_half')}")

    def driving_lane(self):
        return self.ctl.state in ('WAIT', 'SEARCH')

    def lane_ref(self):
        """차로 가운데 위 한 점과 차로 방향 (odom). 차선이 안 보이면 None"""
        if not self.lane.good(self.now(), self.g('lane_timeout_s')):
            return None
        x, y, th = self.pose; e0 = self.lane.e0
        return x - e0 * math.sin(th), y + e0 * math.cos(th), th + (0.0 if self.g('lane_yaw_src') == 'car' else self.lane.psi0)

    def on_line(self, m):
        dist = float(m.data)
        if self.ctl.state != 'SEARCH' or self.ctl.est.cam is not None:
            return
        if not (self.g('white_line_min') <= dist <= self.g('white_line_max')) or not self.lane.good(self.now(), self.g('lane_timeout_s')):
            return
        self.ctl.est.on_white_line(tuple(self.pose), dist, -self.lane.e0, self.lane.psi0)
        self.get_logger().info(f"카메라 흰 가로선: 뒷축 앞 {dist:.2f} m -> 칸 가운데(카메라) {self.ctl.est.cam[0]:.2f}, {self.ctl.est.cam[1]:.2f}")

    def on_points(self, P):
        if self.ctl.state not in ('SEARCH', 'TURN'):
            return
        if self.ctl.est.lane_yaw is None:
            ref = self.lane_ref()
            if ref is None:
                return               # 차로 방향을 모르면 옆 칸 판정을 하지 않음
            self.ctl.est.set_lane(*ref)
        pts = to_frame(P, self.pose)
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
        o = self.ctl.step(tuple(self.pose))
        self.o = o
        if o['state'] != prev:
            self.get_logger().info(f"park 상태 {prev} -> {o['state']} ({o.get('src', '')})")
        if o.get('warn'):
            self.get_logger().warn(o['warn'], throttle_duration_sec=1.0)
        if o['state'] in ('TURN', 'STOP'):
            k = o.get('kappa') or 0.0
            self.send(self.veh.steer_from_kappa(k), float(o.get('v') or 0.0))   # enable 꺼짐·/odom 끊김이면 속도 0
        est = self.ctl.est
        ctr = o.get('center') or (float('nan'), float('nan'))
        self.pub_st.publish(Float32MultiArray(data=[float(x) for x in (
            STATE_CODE.get(o['state'], -1), *self.pose, ctr[0], ctr[1], SRC_CODE.get(o.get('src', 'none'), 0),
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
        n.stop_output()
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
