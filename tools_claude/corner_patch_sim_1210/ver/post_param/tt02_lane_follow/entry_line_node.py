"""칸 입구선 노드 (12-04). 전에는 lane_points 안에서 2장에 1번 계산했는데, 그 장마다 +43 ms 걸려
차선 처리가 29.8 -> 21.8 Hz 로 떨어졌음 [측정 12-04 Jetson dry A/B]. 그래서 따로 떼어 냄.

입력: 압축 영상 + camera_info. 바쁠 때는 가장 최근 장만 처리 (QoS depth 1 -> 밀린 장은 버려짐), max_hz 이하.
출력: /lane/entry_line Float32MultiArray [n, a, b, x_lo, x_hi, rms, age_s]
      차 오른쪽 칸 입구선(차로 오른쪽 경계선) Y = a + b X (뒷축 기준 바닥 m). 못 찾으면 [0].
      age_s = 발행 시각 - 영상 stamp (카메라 지연 + 이 노드 처리). park 노드가 이만큼 전 차 자세에 붙임.
바닥 투영·흰 픽셀·직선 찾기는 park_vision (lane_points 와 같은 함수). 카메라 장착값은 vehicle.yaml.
"""
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, CameraInfo
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.ros_vehicle import load_vehicle
from . import park_vision


class EntryLineNode(Node):
    def __init__(self):
        super().__init__("entry_line")
        P = self.declare_parameter
        self.veh = load_vehicle(self)
        P("image_topic", "/camera/image_raw/compressed")
        P("info_topic", "/camera/camera_info")
        P("max_hz", 15.0)                   # [가정] 입구선은 주차 칸 찾는 동안 천천히 변함. CPU 여유 보며 조정
        P("seg_roi_row", 180)               # lane_points 와 같은 값 (lane_test.yaml)
        P("entry_x_range", [0.45, 1.25])    # [가정] 바닥 투영을 믿는 앞 거리 (카메라 바닥 시야 0.53 m~)
        P("entry_y_range", [-0.9, -0.02])   # [가정] 차 오른쪽 띠. 칸 입구선은 차로 가운데 -0.2725 [도면] 근처
        P("entry_max_angle_deg", 15.0)      # [가정] 차 방향과 나란한 선만 (12-01 bag 24° 가짜 선 [측정])
        P("entry_tol", 0.015)               # [가정] 선폭 0.02 [도면] + 투영 잡음
        P("entry_min_inliers", 40)          # [가정]
        P("white_contrast", 35.0); P("white_v_min", 150); P("white_s_max", 255)
        # 12-08 도균: 주차 모드(/lane/park_mode = 1, lane_points park_switch)가 켜지기 전에는 쉼 -> CPU 아낌.
        #   쉬는 동안은 영상 구독 자체를 안 함. 켜지면 그때 구독 시작 (한 번 켜지면 끝까지). false = 예전처럼 처음부터 계산.
        P("wait_park_mode", False)
        self.K = None; self.D = None; self.t_last = 0.0
        self.create_subscription(CameraInfo, self.g("info_topic"), self.on_info, 10)
        self.sub_img = None
        if self.g("wait_park_mode"):
            self.create_subscription(Float32, "/lane/park_mode", self.on_park_mode, 10)
            self.get_logger().info("entry_line: 주차 모드가 켜질 때까지 쉼 (wait_park_mode)")
        else:
            self.start_img()
        self.pub = self.create_publisher(Float32MultiArray, "/lane/entry_line", 10)
        self.pub_ms = self.create_publisher(Float32, "/lane/entry_ms", 10)
        self.get_logger().info(f"entry_line 시작: 최대 {self.g('max_hz')} Hz, {self.g('image_topic')}")

    def start_img(self):
        if self.sub_img is None:
            q = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
            self.sub_img = self.create_subscription(CompressedImage, self.g("image_topic"), self.on_img, q)

    def on_park_mode(self, m):
        if m.data > 0.5 and self.sub_img is None:
            self.start_img()
            self.get_logger().info("entry_line: 주차 모드 켜짐 -> 입구선 계산 시작")

    def g(self, n):
        return self.get_parameter(n).value

    def on_info(self, m):
        if self.K is None:
            K = np.array(m.k, float).reshape(3, 3)
            if K[0, 0] > 0 and K[1, 1] > 0:
                self.K = K; self.D = np.array(m.d, float)

    def ground(self, u, v):
        return park_vision.ground_xy(self.K, self.veh, u, v)

    def on_img(self, msg):
        now = time.monotonic()
        if self.K is None or now - self.t_last < 1.0 / max(1e-3, float(self.g("max_hz"))):
            return
        self.t_last = now
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        P = park_vision.white_ground_points(bgr, self.K, self.D, self.ground, int(self.g("seg_roi_row")),
                                            float(self.g("white_contrast")), int(self.g("white_v_min")), int(self.g("white_s_max")))
        xr, yr = list(self.g("entry_x_range")), list(self.g("entry_y_range"))
        L = park_vision.entry_line(P, xr[0], xr[1], yr[0], yr[1], float(self.g("entry_max_angle_deg")),
                                   float(self.g("entry_tol")), int(self.g("entry_min_inliers")))
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = self.get_clock().now().nanoseconds * 1e-9 - st if st > 0 else float("nan")
        data = [0.0] if L is None else [float(L["n"]), L["a"], L["b"], L["x_lo"], L["x_hi"], L["rms"], float(age)]
        self.pub.publish(Float32MultiArray(data=[float(v) for v in data]))
        self.pub_ms.publish(Float32(data=(time.perf_counter() - t0) * 1e3))


def main():
    rclpy.init()
    n = EntryLineNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
