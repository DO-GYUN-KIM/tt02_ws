"""콘 구간 노드 (미션 8, 12-09). 계산은 cone_core (AutoRace cone_follow / cone_lane2 를 TT-02 로 옮김).

/mission/state 의 모드가 콘(2)일 때만 움직임. 그 밖에는 아무것도 안 냄 (명령 고르기는 mission_sm 노드).
입력  /scan, /odom (짧은 거리 기억용), /lane_follow_raw/steer_rad·speed_mps (콘 들어가기 전·나온 뒤 차선 명령), /mission/state
출력  /cone/cmd/speed_mps, /cone/cmd/steer_rad (속도 먼저)
      /cone/state [단계(0 대기 1 콘 2 복귀 3 끝), 조향, 속도, 왼쪽 콘 수, 오른쪽 콘 수, 길 폭, 끝(1/0), 콘 수, 모드(0 none 1 pair 2 single 3 gap)]
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.ros_vehicle import load_vehicle
from tt02_common.geom import scan_xy
from .cone_core import ConeCfg, ConeFollower, ConeStage

STAGE = {'wait': 0, 'cone': 1, 'rejoin': 2, 'done': 3}
FMODE = {'none': 0, 'pair': 1, 'single': 2, 'gap': 3}


class ConeNode(Node):
    def __init__(self):
        super().__init__('cone')
        self.veh = load_vehicle(self)
        P = self.declare_parameter
        base = ConeCfg()
        for k, v in base.__dict__.items():
            if k not in ('lidar_x', 'wheelbase', 'steer_left', 'steer_right'):
                P(k, v)
        stage = dict(entry_x=1.2, entry_y=0.6, exit_hold_s=0.6, v_wait=0.30, v_rejoin=0.20, rejoin_stable_s=0.5,
                     rejoin_dsteer=0.08, rejoin_steer_max=0.25, rejoin_max_m=0.5, wait_max_m=1.5, cone_max_m=6.0,
                     yolo_exit=False, yolo_exit_n=3, yolo_exit_s=0.5, yolo_seen_n=4, yolo_front_x=1.0)
        for k, v in stage.items():
            P(k, v)
        P('lane_timeout_s', 0.5); P('odom_timeout_s', 0.3); P('mode_code', 2)
        P('yolo_cone_cls', 12); P('yolo_cone_conf', 0.4)
        g = self.g
        cfg = ConeCfg(**{k: g(k) for k in base.__dict__ if k not in ('lidar_x', 'wheelbase', 'steer_left', 'steer_right')},
                      lidar_x=self.veh.lidar_x, wheelbase=self.veh.wb, steer_left=self.veh.max_left,
                      steer_right=self.veh.max_right)
        self.f = ConeFollower(cfg)
        self.stg = ConeStage(self.f, **{k: g(k) for k in stage})
        self.active = False; self.odom = None; self.t_odom = -1e9; self.travel = 0.0; self.prev = None
        self.lane_v = 0.0; self.lane_d = 0.0; self.t_lane = -1e9; self.out = None
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Float32, '/lane_follow_raw/speed_mps', self.on_lane_v, 10)
        self.create_subscription(Float32, '/lane_follow_raw/steer_rad', self.on_lane_d, 10)
        self.create_subscription(Float32MultiArray, '/mission/state', self.on_mission, 10)
        self.create_subscription(Float32MultiArray, '/det/boxes', self.on_det, 10)
        self.pub_v = self.create_publisher(Float32, '/cone/cmd/speed_mps', 10)
        self.pub_d = self.create_publisher(Float32, '/cone/cmd/steer_rad', 10)
        self.pub_st = self.create_publisher(Float32MultiArray, '/cone/state', 10)
        self.get_logger().info(f"cone 시작: 콘 속도 {cfg.v}, 조향 한계 좌 {cfg.steer_left:.3f} 우 {cfg.steer_right:.3f} rad")

    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_mission(self, m):
        on = len(m.data) > 2 and int(m.data[2]) == int(self.g('mode_code'))
        if on and not self.active:
            self.stg.reset(); self.get_logger().info('콘 모드 켜짐: 콘 찾는 중 (차선 명령 따라감)')
        self.active = on

    def on_det(self, m):
        """/det/boxes [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n] -> 이 프레임 YOLO 콘 개수"""
        d = list(m.data)
        if not self.active or len(d) < 2:
            return
        k, cf = int(self.g('yolo_cone_cls')), float(self.g('yolo_cone_conf'))
        xs = [d[4 + 8 * i] for i in range(int(d[1])) if len(d) >= 10 + 8 * i
              and int(d[2 + 8 * i]) == k and d[3 + 8 * i] >= cf]
        fx = float(self.g('yolo_front_x'))
        self.stg.set_yolo(self.now(), len(xs), sum(1 for x in xs if 0.0 < x <= fx))

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        if self.prev is not None:
            self.travel += math.hypot(x - self.prev[0], y - self.prev[1])
        self.prev = (x, y); self.odom = (x, y, 2 * math.atan2(q.z, q.w)); self.t_odom = self.now()

    def on_lane_v(self, m):
        self.lane_v = float(m.data)

    def on_lane_d(self, m):
        self.t_lane = self.now(); self.lane_d = float(m.data)
        if self.active and self.stg.state in ('wait', 'rejoin', 'done'):
            self.run(scan=None)

    def lane_cmd(self, t):
        return (self.lane_v, self.lane_d) if t - self.t_lane <= self.g('lane_timeout_s') else None

    def on_scan(self, msg):
        if not self.active:
            return
        self.run(scan=msg)

    def run(self, scan):
        t = self.now()
        if self.odom is None or t - self.t_odom > self.g('odom_timeout_s'):
            self.send(0.0, 0.0, t)
            self.get_logger().warn('콘: /odom 끊김 -> 속도 0', throttle_duration_sec=1.0)
            return
        self.f.update_pose(*self.odom)
        if scan is not None:
            self.f.add_points(scan_xy(scan, self.veh, self.f.p.max_range), t)
        st0 = self.stg.state
        o = self.stg.step(t, self.travel, self.lane_cmd(t))
        if self.stg.state != st0:
            why = f', YOLO 콘 {self.stg.y_n}개 (최대 {self.stg.y_max})' if st0 == 'cone' and self.stg.yolo_exit_now(t) else ''
            self.get_logger().info(f'콘 단계 {st0} -> {self.stg.state} (콘 {len(self.f.cones)}개, 길 폭 {self.f.width:.2f} m{why})')
        if o is not None:
            self.send(o[0], o[1], t)

    def send(self, v, d, t):
        self.pub_v.publish(Float32(data=float(v))); self.pub_d.publish(Float32(data=float(d)))
        s = self.stg
        self.pub_st.publish(Float32MultiArray(data=[float(x) for x in (
            STAGE[s.state], d, v, s.nl, s.nr, self.f.width, s.state == 'done', len(self.f.cones), FMODE.get(self.f.mode, 0))]))


def main():
    rclpy.init()
    n = ConeNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
