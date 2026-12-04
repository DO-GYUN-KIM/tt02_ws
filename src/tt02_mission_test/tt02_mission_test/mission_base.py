"""미션 노드 공통 바탕 (12-04 정리 C). 회피·주차(그리고 나중에 콘·갈림길)가 같은 뼈대를 씀.

전에는 avoid_node 와 park_run_node 가 아래를 각자 복사해 가지고 있었음:
  차선 추종 출력 통과(raw -> /lane_follow/*), 엔코더 적분(odom 이 끊길 때 대신), /odom 이어 붙이기, 차선 값 읽기, 스캔 변환.
지금
  - 위치는 lidar_odom 노드의 /odom 하나만 씀 (lidar_odom 이 엔코더+조향 예측을 이미 하고 ICP 가 실패해도 /odom 을 냄).
    /odom 이 odom_timeout_s 넘게 안 오면 속도 0 (엔코더로 따로 적분하던 두 번째 길은 없앰).
  - 12-04: /odom 은 LiDAR 가 끊겨도 엔코더 예측으로 계속 나옴. 그래서 '마지막 정상 스캔 시각'을 따로 봄.
    enable(미션 켜짐) 이면 정상 스캔이 scan_timeout_s 넘게 없을 때 차선 통과(FOLLOW·SEARCH)를 포함한 모든 속도를 0으로.
  - 차 모델(휠베이스, 조향 한계, LiDAR 장착값)은 vehicle.yaml (tt02_common).
하위 클래스가 할 일: driving_lane() (True 면 차선 추종을 그대로 통과), on_points(P) (차 기준 LiDAR 점), 필요하면 on_lane_obs().
"""
import math

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.ros_vehicle import load_vehicle
from tt02_common.geom import scan_xy
from .common import LaneObs, OdomFollow


class MissionNode(Node):
    def __init__(self, name, scan_max_range):
        super().__init__(name)
        self.veh = load_vehicle(self)
        P = self.declare_parameter
        P('enable', False)                 # launch run:=true 일 때만 true. false면 미션 중 속도 0
        P('odom_timeout_s', 0.3)           # /odom 이 이만큼 끊기면 미션 중 속도 0
        P('lane_timeout_s', 0.3)
        P('scan_timeout_s', 0.3)           # 정상 스캔이 이만큼 없으면 미션 중 속도 0 (아래 yaml 주석 참고)
        P('scan_min_points', 30)           # 정상 스캔 = 유효 거리 점이 이 수 이상 (lidar_odom icp_min_match 와 같은 뜻)
        P('scan_max_range', scan_max_range)
        self.lane = LaneObs()
        self.of = OdomFollow(float(self.g('odom_timeout_s')))
        self.pose = [0.0, 0.0, 0.0]        # 이 노드 좌표계의 차 자세 (뒷축). 하위 클래스가 다시 잡을 수 있음 (reanchor)
        self.steer = 0.0; self.v_out = 0.0; self.raw_v = 0.0
        self.t_scan_ok = None              # 마지막 정상 스캔을 받은 시각 (12-04)
        self.pub_d = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pub_v = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.create_subscription(Float32, '/lane_follow_raw/steer_rad', self._on_raw_d, 10)
        self.create_subscription(Float32, '/lane_follow_raw/speed_mps', self._on_raw_v, 10)
        self.create_subscription(Float32MultiArray, '/lane_follow/debug', self._on_lane, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)

    # ---- 하위 클래스가 정함 ----
    def driving_lane(self):
        raise NotImplementedError

    def on_points(self, P):
        pass

    def on_lane_obs(self):
        pass

    # ---- 공통 ----
    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_raw_d(self, m):
        if self.driving_lane():
            self.steer = float(m.data)
            self.pub_d.publish(m)

    def _on_raw_v(self, m):
        self.raw_v = float(m.data)
        if self.driving_lane():
            if self.g('enable') and not self.scan_ok():
                self._warn_scan()
                m = Float32(data=0.0)          # 미션 켜짐 + LiDAR 끊김: 차선 통과 속도도 0 (12-04)
            self.pub_v.publish(m)

    def _on_lane(self, m):
        self.lane.update(m.data, self.now())
        self.on_lane_obs()

    def _on_odom(self, m):
        q = m.pose.pose.orientation
        was = self.of.fresh(self.now())
        self.of.update(m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w), self.now())
        if not was or self.of.p0 is None:      # 처음, 끊겼다 다시 들어옴, reanchor 뒤: 지금 자세에서 이어 붙임
            self.of.anchor(self.pose)
        self.pose = self.of.pose()

    def reanchor(self, pose):
        """이 노드 좌표계를 새로 잡음: 지금 차 자세 = pose. 다음 /odom 부터 여기서 이어 감"""
        self.pose = list(pose)
        self.of.p0 = None

    def odom_ok(self):
        return self.of.fresh(self.now())

    def scan_ok(self):
        return self.t_scan_ok is not None and self.now() - self.t_scan_ok < float(self.g('scan_timeout_s'))

    def _warn_scan(self):
        self.get_logger().warn('/scan 끊김 또는 점 부족 (LiDAR 확인): 속도 0', throttle_duration_sec=1.0)

    def _on_scan(self, msg):
        n = sum(1 for r in msg.ranges if msg.range_min <= r <= msg.range_max)   # inf·nan 은 비교가 거짓이라 빠짐
        if n >= int(self.g('scan_min_points')):
            self.t_scan_ok = self.now()
        self.on_points(scan_xy(msg, self.veh, float(self.g('scan_max_range'))))

    def send(self, d, v):
        """미션이 조향을 잡고 있을 때 명령. enable 이 꺼졌거나 /odom 또는 정상 /scan 이 끊겼으면 속도 0"""
        if not self.g('enable'):
            v = 0.0
        elif not self.odom_ok():
            self.get_logger().warn('/odom 끊김 (lidar_odom 확인): 속도 0', throttle_duration_sec=1.0)
            v = 0.0
        elif not self.scan_ok():
            self._warn_scan()
            v = 0.0
        self.steer, self.v_out = float(d), float(v)
        self.pub_d.publish(Float32(data=self.steer))
        self.pub_v.publish(Float32(data=self.v_out))

    def stop_output(self):
        try:
            self.pub_v.publish(Float32(data=0.0))
        except Exception:
            pass
