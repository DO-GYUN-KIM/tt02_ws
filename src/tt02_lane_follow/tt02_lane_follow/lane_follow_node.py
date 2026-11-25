"""ROS 2 Jazzy 차선 추종 노드 (초안, 차에 배포 안 함 / 실차 시험 전).

입력
  /lane/points   sensor_msgs/PointCloud2  노란 선 점 (x 앞, y 왼쪽, 뒷축 기준 m). header.stamp = 영상 촬영 시각 (지연 보상에 필수)
                 방식 A(고전 마스크)와 B(YOLO 분할) 둘 다 lane_points_node가 이 형식으로 낸다.
  /encoder/hz    std_msgs/Float32MultiArray  [hz, 마지막 에지 후 s, 누적 카운트]  (11-24 bag 형식 [추정])
                 속도 = 0.1 s 카운트 차분, k = 2.94 + 0.42 v mm/count (11-24 검증, 이 노드가 직접 계산)
  /lane_follow/route_side  std_msgs/String  'L' / 'R' / '' : 갈림길에서 따라갈 쪽 (임무 노드가 설정, 없으면 '')
출력
  /lane_follow/steer_rad   std_msgs/Float32  조향각 명령 [rad], + = 왼쪽
  /lane_follow/speed_mps   std_msgs/Float32  속도 명령 [m/s]
  /lane_follow/debug       std_msgs/Float32MultiArray [e0, psi0, k0, k1, k_far, Ld, mode_code, v_enc, v_set_eff]
  ※ 기존 drive_node의 입력 토픽·형식은 이 PC에서 확인하지 못했다 [미확인]. Jetson 코드 확인 뒤 출력부만 맞춘다.
     µs 변환(조향 1345/1600(1561)/1840, 스로틀 PCA9685)은 기존 drive_node 몫으로 둔다.

안전
  - 선을 hold_s 넘게 못 보면 속도 0.
  - 점 메시지가 timeout_s 넘게 안 오면 속도 0.
  - enable 파라미터가 false면 속도 0만 낸다 (기본 false: 켜려면 ros2 param set).
"""
import math, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, Float32MultiArray, String

from tt02_lane_follow.lane_core import (LaneFollower, LaneParams, PurePursuit, PPParams, Stanley, StanleyParams)

MODE_CODE = {"init": 0, "both": 1, "left_only": 2, "right_only": 3, "hold": 4, "lost": 5}


class SpeedFromCount:
    def __init__(self):
        self.c_prev = None; self.t_prev = None; self.v = 0.0

    def update(self, count, t):
        if self.c_prev is None:
            self.c_prev, self.t_prev = count, t; return self.v
        dt = t - self.t_prev
        if dt >= 0.1:
            dc = max(0.0, count - self.c_prev)
            self.v = 0.00294 * dc / max(dt - 0.00042 * dc, 1e-3)
            self.c_prev, self.t_prev = count, t
        return self.v


class LaneFollowNode(Node):
    def __init__(self):
        super().__init__("lane_follow")
        P = self.declare_parameter
        P("enable", False)
        P("controller", "PP2")            # PP0 / PP1 / PP2 / PP2f / S  (시뮬레이션 비교 결과 보고 고름)
        P("v_set", 0.6)
        P("timeout_s", 0.3)
        P("enc_timeout_s", 0.5)           # 엔코더 메시지가 이만큼 끊기면 경고 + 속도 0
        P("tau_cam", 0.10)                # 영상 지연 [s] 실측해서 넣기
        # 영상 촬영 시각을 무엇으로 볼지. receive = 받은 시각 - tau_cam (기본),
        # header = 카메라가 찍은 stamp. usb_cam stamp에 일정한 어긋남(11-24 약 0.38 s)이 있어 확인 전엔 receive [기록 10-19]
        P("stamp_source", "receive")
        P("tau_act", 0.05)                # 조향 지연 [s] 벤치 측정해서 넣기
        P("delta_max", math.atan(0.257 / 0.72))
        P("Ld0", 0.40); P("kv", 0.30); P("Ld_min", 0.45); P("Ld_max", 1.10)
        P("lpf_tau", 0.06)
        P("ff_gain", 0.5); P("ds_far", 0.5)
        P("a_lat_max", 1.2); P("v_min", 0.35)
        P("accel", 0.8); P("decel", 1.5)          # 속도 명령 변화 한계 [m/s^2]
        # 조향 기준 감속: 조향이 최대의 steer_slow_frac를 넘으면 목표 속도를 v_steer로 내린다.
        # 곡률 추정이 틀려도 차가 실제로 많이 꺾고 있으면 느려지게 하는 안전장치.
        P("steer_slow_frac", 0.7); P("v_steer", 0.45)
        P("lane_width", 0.52); P("gate", 0.12); P("hold_s", 1.0)
        g = lambda n: self.get_parameter(n).value
        name = g("controller")
        if name == "S":
            ctrl = Stanley(StanleyParams(delta_max=g("delta_max")))
        else:
            ctrl = PurePursuit(PPParams(
                delta_max=g("delta_max"), Ld0=g("Ld0"), kv=g("kv"), Ld_min=g("Ld_min"), Ld_max=g("Ld_max"),
                delay_comp=name != "PP0", tau_cam=g("tau_cam"), tau_act=g("tau_act"),
                lpf_tau=0.0 if name == "PP0" else g("lpf_tau"),
                ff_on=name in ("PP2", "PP2f"), ff_gain=g("ff_gain"), ds_far=g("ds_far"),
                slow_on=name == "PP2", a_lat_max=g("a_lat_max"), v_min=g("v_min"),
                accel=g("accel"), decel=g("decel")))
        self.F = LaneFollower(ctrl, LaneParams(lane_width=g("lane_width"), gate=g("gate"), hold_s=g("hold_s")),
                              tau_act=g("tau_act"))
        self.spd = SpeedFromCount()
        self.v_meas = 0.0
        self.t_last_pts = 0.0
        self.t_enc = None                 # 마지막 엔코더 메시지 시각
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(PointCloud2, "/lane/points", self.on_points, qos)
        self.create_subscription(Float32MultiArray, "/encoder/hz", self.on_enc, 10)
        self.create_subscription(String, "/lane_follow/route_side", self.on_side, 10)
        self.pub_d = self.create_publisher(Float32, "/lane_follow/steer_rad", 10)
        self.pub_v = self.create_publisher(Float32, "/lane_follow/speed_mps", 10)
        self.pub_dbg = self.create_publisher(Float32MultiArray, "/lane_follow/debug", 10)
        self.create_timer(0.05, self.watchdog)
        self.get_logger().info(f"lane_follow 시작: controller={name}, enable={g('enable')} (false면 속도 0)")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_enc(self, m):
        if len(m.data) >= 3:
            self.t_enc = self.now()
            self.v_meas = self.spd.update(float(m.data[2]), self.now())

    def on_side(self, m):
        s = m.data.strip().upper()
        self.F.est.prefer = s if s in ("L", "R") else None
        self.F.est.prefer_force = s in ("L", "R")

    def on_points(self, msg):
        t_now = self.now()
        if self.get_parameter("stamp_source").value == "receive":
            t_img = t_now - float(self.get_parameter("tau_cam").value)
        else:
            t_img = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t_now - t_img > 1.0 or t_img > t_now + 0.05:
            # 시계가 안 맞으면 지연 보상이 엉뚱해짐: 카메라 stamp와 노드 시계 확인 (11-24 bag: 헤더가 수신보다 0.38 s 이름)
            self.get_logger().warn(f"영상 시각 차이 {t_now - t_img:.2f} s: stamp 확인 필요", throttle_duration_sec=2.0)
        pts = np.array([[p[0], p[1]] for p in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True)],
                       dtype=float).reshape(-1, 2)
        v_set = float(self.get_parameter("v_set").value)
        # 조향 기준 감속: 직전에 낸 조향이 크면 목표 속도부터 낮춘다 (곡률 감속과 함께 둘 중 느린 쪽)
        dmax = float(self.get_parameter("delta_max").value)
        if abs(self.F.last[0]) > float(self.get_parameter("steer_slow_frac").value) * dmax:
            v_set = min(v_set, float(self.get_parameter("v_steer").value))
        d, v, info = self.F.on_frame(pts, t_img, t_now, self.v_meas, v_set)
        # 엔코더가 없으면 차가 움직인 만큼 차선 위치를 못 옮겨서 코너에서 거의 실패한다 [시뮬 11-25: 40회 중 39회].
        enc_ok = self.t_enc is not None and t_now - self.t_enc < float(self.get_parameter("enc_timeout_s").value)
        if not enc_ok:
            self.get_logger().warn("/encoder/hz 가 안 들어옴: 엔코더 노드(song2 encoder_node)를 켜야 함. 속도 0으로 둠",
                                   throttle_duration_sec=2.0)
            v = 0.0
        if not self.get_parameter("enable").value:
            v = 0.0
        self.t_last_pts = t_now
        self.pub_d.publish(Float32(data=float(d)))
        self.pub_v.publish(Float32(data=float(v)))
        lp = info.get("lp", np.zeros(4))
        self.pub_dbg.publish(Float32MultiArray(data=[float(x) for x in lp] + [float(info.get("k_far", 0.0)),
                                                     float(info.get("Ld", 0.0)), float(MODE_CODE.get(info["mode"], -1)),
                                                     float(self.v_meas), float(v_set)]))

    def watchdog(self):
        if self.now() - self.t_last_pts > float(self.get_parameter("timeout_s").value):
            self.pub_v.publish(Float32(data=0.0))


def main():
    rclpy.init()
    n = LaneFollowNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.pub_v.publish(Float32(data=0.0))
        n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
