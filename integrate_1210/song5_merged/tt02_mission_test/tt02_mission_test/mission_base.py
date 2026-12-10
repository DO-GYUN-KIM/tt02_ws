"""미션 노드 공통 바탕 (12-04 정리 C). 회피·주차(그리고 나중에 콘·갈림길)가 같은 뼈대를 씀.

전에는 avoid_node 와 park_run_node 가 아래를 각자 복사해 가지고 있었음:
  차선 추종 출력 통과(raw -> /lane_follow/*), 엔코더 적분(odom 이 끊길 때 대신), /odom 이어 붙이기, 차선 값 읽기, 스캔 변환.
지금
  - 위치는 lidar_odom 노드의 /odom 하나만 씀 (lidar_odom 이 엔코더+조향 예측을 이미 하고 ICP 가 실패해도 /odom 을 냄).
    /odom 이 odom_timeout_s 넘게 안 오면 속도 0 (엔코더로 따로 적분하던 두 번째 길은 없앰).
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
        P('scan_max_range', scan_max_range)
        # 12-09 미션 상태머신: mission_gate true 면 /mission/state 모드가 mission_mode 일 때만 미션을 시작 (차례가 아니면 차선 통과만).
        #   false = 예전처럼 혼자 켜진 시험 (mission_test.launch). race.launch 가 true 로 줌.
        P('mission_gate', False)
        P('mission_mode', -1)              # 1 회피 / 3 주차 (sm_core.MODES)
        P('mission_timeout_s', 0.5)
        self.mis_mode = -1; self.mis_t = -1e9; self.mis_floor = False
        self.lane = LaneObs()
        self.of = OdomFollow(float(self.g('odom_timeout_s')))
        self.pose = [0.0, 0.0, 0.0]        # 이 노드 좌표계의 차 자세 (뒷축). 하위 클래스가 다시 잡을 수 있음 (reanchor)
        self.steer = 0.0; self.v_out = 0.0; self.raw_v = 0.0
        self.pub_d = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pub_v = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.create_subscription(Float32, '/lane_follow_raw/steer_rad', self._on_raw_d, 10)
        self.create_subscription(Float32, '/lane_follow_raw/speed_mps', self._on_raw_v, 10)
        self.create_subscription(Float32MultiArray, '/lane_follow/debug', self._on_lane, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Float32MultiArray, '/mission/state', self._on_mission, 10)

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
            self.pub_v.publish(m)

    def _on_lane(self, m):
        self.lane.update(m.data, self.now())
        self.on_lane_obs()

    def _on_mission(self, m):
        if len(m.data) > 2:
            self.mis_mode = int(m.data[2]); self.mis_t = self.now()
            self.mis_floor = len(m.data) > 12 and m.data[12] > 0.5     # 12-10: 바닥 글자 지나고 floor_after_m 감 (sm_core)

    def my_turn(self):
        """12-09: 상태머신이 이 미션 차례라고 했는지. mission_gate false 면 늘 True (예전 동작)"""
        if not self.g('mission_gate'):
            return True
        return self.now() - self.mis_t <= self.g('mission_timeout_s') and self.mis_mode == int(self.g('mission_mode'))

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

    def _on_scan(self, msg):
        self.on_points(scan_xy(msg, self.veh, float(self.g('scan_max_range'))))

    def send(self, d, v):
        """미션이 조향을 잡고 있을 때 명령. enable 이 꺼졌거나 /odom 이 끊겼으면 속도 0"""
        if not self.g('enable') or not self.odom_ok():
            if self.g('enable'):
                self.get_logger().warn('/odom 끊김 (lidar_odom 확인): 속도 0', throttle_duration_sec=1.0)
            v = 0.0
        self.steer, self.v_out = float(d), float(v)
        self.pub_d.publish(Float32(data=self.steer))
        self.pub_v.publish(Float32(data=self.v_out))

    def stop_output(self):
        try:
            self.pub_v.publish(Float32(data=0.0))
        except Exception:
            pass
