"""영상 -> 노란 선 마스크 -> 바닥 점(뒷축 기준) -> /lane/points (PointCloud2). 초안, 실차 미시험.

방식(method 파라미터)
  classical : 검출 스레드의 05_lane_classical.py와 같은 HSV 노랑 규칙 (label_1124/lanes/classical_params.json 값)
  yolo_seg  : YOLO11n-seg 가중치(pt 또는 Jetson에서 만든 TensorRT engine). yellow_class 이름의 마스크만 씀
              (ultralytics 필요. 11-30 Jetson에 없음)
  trt_seg   : 학습 차선 세그 TensorRT 엔진을 ctypes로 직접 (ultralytics 없이, trt_seg.py). 11-30 추가.
              원본(왜곡 보정 전) 영상에 돌리고, 나온 픽셀 좌표만 왜곡 보정 -> 바닥 투영. seg_classes, seg_roi_row
              engine_io: yolo_raw = trtexec로 만든 YOLO11n-seg 그대로 (후처리 CPU) / fused = 앞뒤 처리를 넣은 새 엔진
바닥 투영: 카메라 장착값은 tt02_bringup/config/vehicle.yaml (cam_h, cam_pitch_deg, cam_x ...). 카메라를 다시 달면 그 파일만 바꾼다.
  왜곡 보정은 camera_info(plumb_bob)로.
  - 예전 bev_src_px/bev_dst_cm 호모그래피 대신 이 방식을 쓰는 이유: 카메라를 다시 달아도 각도·높이만 재면 됨.
header.stamp는 입력 영상의 stamp를 그대로 넘긴다 (lane_follow의 지연 보상이 이 값을 씀).
"""
import math
import numpy as np
import cv2
from tt02_common.ros_vehicle import load_vehicle
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
import time
from sensor_msgs.msg import CompressedImage, Image, CameraInfo, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, Float32, Float32MultiArray, String, Bool

from . import park_vision

# 05_lane_classical.py 기본값 (검출 스레드, 2026-11-24)
P_CLASSICAL = dict(y_h=(15, 40), y_s_min=60, y_v_min=110, horizon_frac=0.36, min_area=60)


def yellow_mask_classical(img, p=P_CLASSICAL):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv)
    m = ((H >= p["y_h"][0]) & (H <= p["y_h"][1]) & (S >= p["y_s_min"]) & (V >= p["y_v_min"])).astype(np.uint8)
    m[: int(m.shape[0] * p["horizon_frac"])] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < p["min_area"]:
            m[lab == i] = 0
    return m


class LanePointsNode(Node):
    def __init__(self):
        super().__init__("lane_points")
        P = self.declare_parameter
        P("method", "trt_seg")          # 11-30 교수님 지시: 학습 모델. classical = HSV 규칙 (비교용)
        P("image_type", "compressed")   # compressed / raw (usb_cam yuyv2rgb -> rgb8)
        P("image_topic", "/camera/image_raw/compressed")
        P("info_topic", "/camera/camera_info")
        self.veh = load_vehicle(self)          # 12-04: 카메라 장착값(cam_h, cam_pitch_deg, cam_x, cam_y, cam_yaw_deg)은 vehicle.yaml 한 곳
        P("x_max", 1.30); P("y_max", 0.60)     # 카메라 앞 최대 거리, 좌우 최대
        P("max_points", 300)
        # 노란 선 HSV 기준 (기본값 = 05_lane_classical.py, 2026-11-24). 조명이 다르면 YAML에서 바꿈
        P("y_h_min", P_CLASSICAL["y_h"][0]); P("y_h_max", P_CLASSICAL["y_h"][1])
        P("y_s_min", P_CLASSICAL["y_s_min"]); P("y_v_min", P_CLASSICAL["y_v_min"])
        P("horizon_frac", P_CLASSICAL["horizon_frac"]); P("min_area", P_CLASSICAL["min_area"])
        P("yolo_weights", ""); P("yellow_class", "yellow_lane"); P("yolo_conf", 0.3)
        P("seg_engine", ""); P("engine_io", "yolo_raw")
        P("seg_names", ["lane_yellow", "lane_white_dashed", "stop_line"])   # lane_seg_v4.onnx 메타데이터 순서
        P("seg_classes", ["lane_yellow", "lane_white_dashed"])             # stop_line은 추적기 곡선을 망가뜨려 뺌
        P("seg_roi_row", 180); P("seg_conf", 0.3); P("seg_up", 2)
        # 12-01 주차 시험: 학습 모델 stop_line 상자 -> 흰 가로선까지 뒷축 앞 거리 /lane/white_line_dist (fused 엔진만).
        # 기본 false = 11-30 동작 그대로. 주차 모델이 칸 앞 가로선을 stop_line으로 잡는지는 [미확인]
        P("white_line_pub", False); P("white_line_class", 2); P("white_line_conf", 0.4)
        # 12-04 주차 카메라 고침 (결과_주차_1203저녁.md 10절). white_line_pub 일 때:
        #  /lane/white_line_cands  [X 가운데, Y 가운데, X 아래끝, X 위끝, 점수] x N  (stop_line 상자 모두, 뒷축 기준 바닥 m)
        #  /lane/det_boxes         [x1, y1, x2, y2, 점수, 클래스] x N  (엔진 검출 상자 원본 픽셀, 녹화·검증용)
        # entry_line_pub 일 때 /lane/entry_line [n, a, b, x_lo, x_hi, rms]: 차 오른쪽 칸 입구선(= 차로 오른쪽 경계선, 이 트랙은 노란 선) Y = a + b X (못 찾으면 [0])
        P("entry_line_pub", False); P("entry_line_every", 2)          # 몇 장에 한 번. 12-04: 기본은 따로 떼어 낸 entry_line_node 를 씀
        #   (여기서 켜면 그 장마다 +43 ms, 차선 29.8 -> 21.8 Hz [측정 12-04]). 비교·재생용으로만 남김
        P("entry_x_range", [0.45, 1.25])    # [가정] 바닥 투영을 믿는 앞 거리 (카메라 바닥 시야 0.53 m~, 12-04 9절 ±3 cm 는 1.3 m 안)
        P("entry_y_range", [-0.9, -0.02])   # [가정] 차 오른쪽 띠. 칸 입구선은 차로 가운데 -0.2725 [도면] 근처
        P("entry_max_angle_deg", 15.0)      # [가정] 차 방향과 나란한 선만 (칸 나눔 선·가로선 끝과 이어진 비스듬한 선은 뺌, 12-01 bag 에서 24° 가짜 선 [측정])
        P("entry_tol", 0.015)               # [가정] 선폭 0.02 [도면] + 투영 잡음
        P("entry_min_inliers", 40)          # [가정]
        P("white_contrast", 35.0); P("white_v_min", 150); P("white_s_max", 255)   # [가정, 12-04 모자이크] 밝은 선 픽셀. 칸 입구 쪽 차로 경계는 이 트랙에서 노란 선이라 색(채도)으로 거르지 않음 (255 = 끔) [측정 12-01·12-03 영상]
        # 12-03 area model: line = 지금 그대로 / area = 주행 영역 경계 점 / hybrid = 영역 안의 노란 선 점만 (jetson_area_1203)
        P("lane_source", "line"); P("area_engine", ""); P("area_names", ["drivable_area"])
        P("area_conf", 0.3); P("area_up", 2)
        P("area_engine_io", "yolo_raw")   # 12-03: fused = area_v2p_fused_up2 engine (conf 0.3·ROI 180·up 2 는 engine 에 고정)
        P("area_w_min", 0.35); P("area_w_max", 0.85)   # 0.45~0.95 m 앞 영역 폭이 이 밖이면 이번 frame 은 line 점 사용
        P("area_band_px", 10)                          # hybrid: 영역 밖 몇 px 까지 노란 점을 인정할지
        self.K = None; self.D = None; self.maps = None; self.rgb_in = None
        self.model = None
        if self.get_parameter("method").value == "yolo_seg":
            from ultralytics import YOLO   # Jetson: TensorRT engine 권장 (엔진은 Jetson에서 직접 만들어야 함)
            self.model = YOLO(self.get_parameter("yolo_weights").value, task="segment")
        self.seg = None
        self.area = None
        if self.get_parameter("method").value == "trt_seg":
            from .trt_seg import TrtSeg, TrtSegFused
            g = lambda n: self.get_parameter(n).value
            cls = TrtSegFused if g("engine_io") == "fused" else TrtSeg
            self.seg = cls(g("seg_engine"), names=list(g("seg_names")))
            if g("white_line_pub"):
                if hasattr(self.seg, "want_dets"):
                    self.seg.want_dets = True
                else:
                    self.get_logger().warn("white_line_pub: fused 엔진에서만 됨. 흰 가로선 안 냄")
            if True:   # 12-04 song3: area 항상 (lane_source 무시)
                _AreaSeg = TrtSegFused if g("area_engine_io") == "fused" else TrtSeg
                try:
                    self.area = _AreaSeg(g("area_engine"), names=list(g("area_names")))
                    self.get_logger().info(f"area model ONLY ({g('area_engine_io')}): {g('area_engine')}  (선 모델 점은 주행에 안 씀)")
                except Exception as e:     # 12-04 song3: 엔진을 못 읽으면 점 없음 -> lane_follow 가 속도 0 (line 대체 없음)
                    self.area = None
                    self.get_logger().error(f"!!!!! area 엔진을 못 읽음 -> 차선 점 없음 (속도 0): {e}")
            self.pub_src = self.create_publisher(Float32, "/lane/area_used", 10)   # 1 = 이번 frame area 사용, 0 = line
            self.pub_aw = self.create_publisher(Float32, "/lane/area_width", 10)   # 영역 폭 (m), 기록·튜닝용
            self.get_logger().info(f"trt_seg {g('engine_io')}: {g('seg_engine')} 클래스 {list(g('seg_classes'))} ROI {g('seg_roi_row')}행~")
        self.pub_n = self.create_publisher(Float32, "/lane/seg_n", 10)   # 이번 프레임에 쓴 검출(선) 수
        self.create_subscription(CameraInfo, self.get_parameter("info_topic").value, self.on_info, 10)
        # 12-03 도균 규칙: 카메라는 압축 영상이 기본. 원본(0.9 MB/장)은 CPU가 바쁘면 노드에 닿기 전에 사라짐
        # (부하 시 29.6 -> 16~24 Hz, 원본 구독 하나 더면 7.9 Hz [측정 12-03]). 원본은 allow_raw: true 일 때만 씀
        P("allow_raw", False)
        if self.get_parameter("image_type").value != "compressed" or not self.get_parameter("image_topic").value.endswith("/compressed"):
            if self.get_parameter("allow_raw").value:
                self.get_logger().error("!!!!! 원본 영상(raw) 구독 중 (allow_raw: true). CPU가 바쁘면 차선 Hz가 절반 아래로 떨어짐 !!!!!")
            else:
                self.get_logger().error(f"!!!!! image_type={self.get_parameter('image_type').value} / "
                                        f"{self.get_parameter('image_topic').value} 설정 무시 -> 압축 영상으로 받음. "
                                        "원본을 꼭 써야 하면 allow_raw: true !!!!!")
                self.set_parameters([rclpy.parameter.Parameter("image_type", value="compressed"),
                                     rclpy.parameter.Parameter("image_topic", value="/camera/image_raw/compressed")])
        typ = CompressedImage if self.get_parameter("image_type").value == "compressed" else Image
        self.create_subscription(typ, self.get_parameter("image_topic").value, self.on_img,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))   # 12-10: 밀린 장 처리 방지 (예전 sensor_data depth 5)
        self.pub = self.create_publisher(PointCloud2, "/lane/points", 1)
        self.pub_ms = self.create_publisher(Float32, "/lane/proc_ms", 10)   # 처리 시간 기록용 (부하 확인)
        self.pub_wl = self.create_publisher(Float32, "/lane/white_line_dist", 10)
        self.pub_wlc = self.create_publisher(Float32MultiArray, "/lane/white_line_cands", 10)
        self.pub_det = self.create_publisher(Float32MultiArray, "/lane/det_boxes", 10)
        self.pub_entry = self.create_publisher(Float32MultiArray, "/lane/entry_line", 10)
        self.n_img = 0
        # 12-04 song3: 인식 모니터 영상 /lane/debug/compressed (보는 쪽이 있을 때만 그림 -> 평소 부하 0). 보기: s3view
        P("area_side_tag", False)   # 12-11: true = /lane/points z 칸에 area 좌우 표시 (+1 길 왼쪽 끝 = 왼쪽 선, -1 오른쪽 선, 0 모름). false = z 0 (예전)
        P("area_fit", True)   # 12-04 song3: true = 영역 경계를 좌우 곡선으로 맞춘 점 / false = 경계 점 그대로 (실행 중 ros2 param set 가능)
        P("area_fit_tol", 0.025)
        P("area_par_tol", 0.0)   # 12-04 도균: 좌우 곡선 거리 흔들림 [m] 이 이보다 크면 왼쪽 버리고 오른쪽 기준. 0 = 끔 (값 정하는 중)
        # 12-10 코너 패치 area_edges 고정값을 yaml 로 (기본 = 패치 원래 값): 반대로 휜 두 선 곡률 / 두 선 가까움(w_min 배) / 비평행 [m] / 남길 쪽 곡률
        P("area_geo_opp_k", 0.30); P("area_geo_close_frac", 0.65); P("area_geo_par", 0.20); P("area_geo_keep_k", 0.35)
        P("area_lshift", 0.03); P("area_lshift_rmax", 2.0)   # 12-04 도균: 왼쪽 곡선이 우회전 모양(R <= rmax m)이면 안쪽으로 [m]. 0 = 끔   # RANSAC 곡선 오차 [m] [가정]
        P("debug_image", True); P("debug_every", 3); P("debug_jpeg_q", 60)
        self.pub_dbg = self.create_publisher(CompressedImage, "/lane/debug/compressed", 1)
        self.pub_par = self.create_publisher(Float32, "/lane/area_par", 10)   # 좌우 곡선 거리 흔들림 [m] (nan = 한쪽만)
        # 12-08 주차 모드 (park_lane.py, 도균 결정): 주차 표지판(YOLO /det/boxes) 또는 area 폭으로 한 번 켜지면 끝까지,
        #   그 뒤로 주행 점 = 선 모델의 왼쪽 노란 선 + 선 간격만큼 오른쪽 가상 선 (area 는 주차 칸을 영역으로 잡아서 안 씀).
        #   기본 false = 예전 동작 그대로. park.yaml 이 주차 시험 때만 켬. 선 모델이 돌아야 함 (white_line_pub: true).
        P("park_switch", False)
        P("park_trigger", "sign_or_width")      # sign / width / sign_or_width
        P("park_sign_class", "parking"); P("det_class_names", ['slow_down', 'no_speed_limit', 'parking', 'fork_a', 'fork_b',
              'light_stop', 'light_go', 'road_slow', 'road_crosswalk', 'road_a', 'road_b', 'box', 'cone'])   # box_det_node NAMES_V8C 순서
        P("park_sign_conf", 0.5); P("park_sign_n", 3)       # 12-07 녹화 2개: 칸 3.7 m 앞부터 점수 0.83~0.96 (det_v7·v8c 같음)
        P("park_width_min", 0.60); P("park_width_n", 3)     # 12-07 녹화 2개: 직선 0.45~0.52, 칸 시작에서 0.57~1.04
        P("park_w_line", 0.52)                              # 선 가운데 사이 [m] = lane_test.yaml lane_width 와 같은 값
        # 12-08 도균 "8 m 뒤에서 보인다고 주차 모드 켜지면 어떡함": 표지판까지 실제 거리 <= park_sign_d_on 일 때만 셈.
        #   거리 = box_det X 를 표지판 판 아래 끝 높이(park_sign_h)로 고친 값 (park_lane.sign_dist). 0 = 거리 안 봄 (예전).
        P("park_sign_d_on", 0.0); P("park_sign_h", 0.0)
        # 12-08 도균: 가로선 후보(/lane/white_line_cands, white_line_dist)는 주차 모드가 켜진 뒤에만 냄
        #   (출발 앞 횡단보도 줄을 칸 앞 가로선으로 잘못 씀 -> 칸이 2 m 가깝게 잡힘). false = 예전처럼 늘 냄.
        P("park_cands_after_mode", False)
        # 12-09 v4: 전체 주행(race.launch) 안전·최적화
        #   park_mission_gate: true 면 /mission/state 모드가 주차(3)일 때만 주차 차선 모드를 켬 (7.3 s 옆 차로 표지판 오작동 방지)
        #   seg_on_demand: true 면 정지선 찾는 중(/stop_line/arm 또는 /stop_line/state[0])이나 주차 차례일 때만 3번 모델(lane_seg_v4) 실행
        P("park_mission_gate", False); P("park_mission_mode", 3)
        P("seg_on_demand", False)
        from .park_lane import ParkSwitch
        g0 = lambda n: self.get_parameter(n).value
        self.park_sw = ParkSwitch(g0("park_trigger"), g0("park_sign_conf"), g0("park_sign_n"), g0("park_width_min"), g0("park_width_n"))
        self.park_prev = None
        self.mis_park = False; self.line_armed = False
        self.pub_pm = self.create_publisher(Float32, "/lane/park_mode", 10)   # 0 = area, 1 = 주차 모드 (왼쪽 노란 선). lane_follow 가 받음
        self.route_side = ""
        self.create_subscription(String, "/lane_follow/route_side", self.on_route_side, 10)
        if g0("park_mission_gate"):
            self.create_subscription(Float32MultiArray, "/mission/state", self.on_mission_state, 10)
            self.get_logger().info(f"주차 차선 모드 게이트 켬: /mission/state 모드 == {g0('park_mission_mode')} 일 때만 켜짐")
        if g0("seg_on_demand"):
            self.create_subscription(Bool, "/stop_line/arm", self.on_line_arm, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(Float32MultiArray, "/stop_line/state", self.on_line_state, 10)
            self.get_logger().info("정지선 모델(lane_seg_v4) 필요 시에만 실행: /stop_line/arm 또는 주차 차례에만 켬")
        if g0("park_switch"):
            names = list(g0("det_class_names"))
            self.park_cls = names.index(g0("park_sign_class")) if g0("park_sign_class") in names else -1
            self.create_subscription(Float32MultiArray, "/det/boxes", self.on_det, 10)
            if not g0("white_line_pub"):
                self.get_logger().error("park_switch: 선 모델이 안 돎 (white_line_pub false) -> 주차 모드가 켜져도 area 그대로 씀")
            self.get_logger().info(f"(안내) 주차 모드 기능 준비: 실제로 켜지면 '주차 모드 켜짐' 줄이 따로 나옴. 표지판 거리 <= {g0('park_sign_d_on')} m (0 = 안 봄), "
                                   f"가로선 후보는 주차 모드 뒤에만: {g0('park_cands_after_mode')}")
            self.get_logger().info(f"주차 모드 전환 켬: {g0('park_trigger')} (표지판 {g0('park_sign_class')} 점수 {g0('park_sign_conf')} x{g0('park_sign_n')}, "
                                   f"area 폭 > {g0('park_width_min')} x{g0('park_width_n')})")

    def on_info(self, m):
        if self.K is None:
            K = np.array(m.k, float).reshape(3, 3)
            if K[0, 0] <= 0 or K[1, 1] <= 0:
                self.get_logger().error("camera_info에 보정값이 없음 (fx=0). camera_info_url 확인 전엔 점을 내지 않음",
                                        throttle_duration_sec=5.0)
                return
            self.K = K; self.D = np.array(m.d, float)
            self.get_logger().info(f"camera_info 받음: fx {self.K[0,0]:.1f} fy {self.K[1,1]:.1f} (fx·fy 차이가 크면 보정 재확인)")

    def mask(self, img):
        if self.model is None:
            g = lambda n: self.get_parameter(n).value
            return yellow_mask_classical(img, dict(y_h=(g("y_h_min"), g("y_h_max")), y_s_min=g("y_s_min"),
                                                   y_v_min=g("y_v_min"), horizon_frac=g("horizon_frac"),
                                                   min_area=g("min_area")))
        r = self.model.predict(img, conf=float(self.get_parameter("yolo_conf").value), verbose=False)[0]
        m = np.zeros(img.shape[:2], np.uint8)
        if r.masks is None:
            return m
        names = r.names; want = self.get_parameter("yellow_class").value
        for cls, mk in zip(r.boxes.cls.cpu().numpy().astype(int), r.masks.data.cpu().numpy()):
            if names[cls] == want:
                m |= (cv2.resize(mk, (img.shape[1], img.shape[0])) > 0.5).astype(np.uint8)
        return m

    def on_route_side(self, m):
        s = m.data.strip().upper()
        ns = s if s in ("L", "R") else ""
        if ns != self.route_side:
            self.get_logger().info(f"lane_points 갈림길 방향: {ns or '해제'}")
        self.route_side = ns

    def on_mission_state(self, m):
        if len(m.data) <= 2:
            return
        on = int(m.data[2]) == int(self.get_parameter("park_mission_mode").value)
        if on and not self.mis_park:
            self.mis_park = True
            if self.get_parameter("park_switch").value and not self.park_sw.on:
                self.park_sw.on = True; self.park_sw.why = "mission_sm park mode"
                self.get_logger().info("주차 모드 켜짐 (mission_sm 주차 차례): 이제 왼쪽 노란 선 기준")
        elif not on and self.mis_park:
            self.mis_park = False
            self.park_prev = None

    def on_line_arm(self, m):
        self.line_armed = bool(m.data)

    def on_line_state(self, m):
        if len(m.data) >= 1:
            self.line_armed = m.data[0] > 0.5

    def on_det(self, m):
        if self.get_parameter("park_mission_gate").value and not self.mis_park:
            return
        from .park_lane import sign_conf_from_det
        was = self.park_sw.on
        g = lambda n: self.get_parameter(n).value
        self.park_sw.on_sign(sign_conf_from_det(list(m.data), self.park_cls, float(g("park_sign_d_on")),
                                                self.veh.cam_x, self.veh.cam_h, float(g("park_sign_h"))))
        if self.park_sw.on and not was:
            self.get_logger().info(f"주차 모드 켜짐 ({self.park_sw.why}): 이제 왼쪽 노란 선 기준")

    def on_img(self, msg):
        if self.K is None:
            return
        t0 = time.perf_counter()
        img = self.decode(msg)
        if img is None:
            return
        self.n_img += 1
        if self.get_parameter("entry_line_pub").value and self.n_img % max(1, int(self.get_parameter("entry_line_every").value)) == 0:
            self.entry_line(img)
        if self.maps is None:
            h, w = img.shape[:2]
            self.maps = cv2.initUndistortRectifyMap(self.K, self.D, None, self.K, (w, h), cv2.CV_16SC2)
        nmax = int(self.get_parameter("max_points").value)
        G = None   # 12-04 song3: area 곡선 맞춤이면 바닥 점 (X, Y) 를 바로 씀
        T = None   # 12-11 area 좌우 표시 (G 와 같은 순서)
        if self.seg is not None:
            g = lambda n: self.get_parameter(n).value
            rgb = img[:, :, ::-1] if self.rgb_in is None else self.rgb_in
            # 12-04 song3 도균: 주행 점은 무조건 area 경계만. 선 모델(lane_seg_v4) 점은 주행에 안 씀 (line·hybrid 대체 없음).
            #   선 모델 엔진은 주차의 흰 정지선 상자(white_line_pub: true, park.yaml)가 필요할 때만 돌림. 되돌리기: .bak_1204_areaonly
            u = v = np.zeros(0)
            dbg = dict(am=None, eu=None, ev=None, use=None, wd=float("nan"))
            _uv = None
            park_gate = bool(g("park_mission_gate"))
            need_seg = bool(g("white_line_pub")) and (
                (not bool(g("seg_on_demand"))) or self.line_armed or self.mis_park or ((not park_gate) and self.park_sw.on)
            )
            if need_seg:
                _uv, cnt = self.seg.infer(np.ascontiguousarray(rgb), list(g("seg_classes")), roi_row=int(g("seg_roi_row")),
                                          conf=float(g("seg_conf")), up=int(g("seg_up")))
                self.pub_n.publish(Float32(data=float(sum(x for x in cnt.values() if np.isscalar(x)))))
                if "boxes" in cnt and not (g("park_switch") and g("park_cands_after_mode") and not self.park_sw.on):
                    self.white_line(cnt)
            park_on = bool(g("park_switch")) and self.park_sw.on and ((not park_gate) or self.mis_park) and _uv is not None
            if park_on:   # 12-08 주차 모드: area 안 돌림. 선 모델 점 -> 왼쪽 노란 선 + 가상 오른쪽 선
                from .park_lane import left_line_lane
                pu, pv = _uv
                PX, PY = self.undist_ground(pu, pv)
                q, coef, pinfo = left_line_lane(PX, PY, self.park_prev, w_line=float(g("park_w_line")))
                self.park_prev = coef   # 못 찾으면 None -> 다음 장은 거름 없이 다시 찾음
                G = (q[:, 0], q[:, 1]) if q is not None else (np.zeros(0), np.zeros(0))
                dbg.update(park=pinfo)
            elif self.area is None:
                self.get_logger().error("area 엔진이 없음 -> 차선 점 없음 (속도 0). lane_source: area 와 area_engine 확인",
                                        throttle_duration_sec=2.0)
            else:
                from .area_edges import area_edges, width_ok
                (ua, va), _c = self.area.infer(np.ascontiguousarray(rgb), list(g("area_names")), roi_row=int(g("seg_roi_row")),
                                               conf=float(g("area_conf")), up=int(g("area_up")))
                (eu, ev), am = area_edges(ua, va, roi_row=int(g("seg_roi_row")), prefer=self.route_side)
                wok = False; wd = float("nan")
                if len(eu):   # 폭 검사는 기록용으로만 (/lane/area_width). 탈락해도 area 점을 씀
                    q = cv2.undistortPoints(np.c_[eu, ev].astype(np.float32).reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
                    EX, EY = self.ground(q[:, 0].astype(float), q[:, 1].astype(float))
                    f = np.isfinite(EX)
                    wok, wd = width_ok(EX[f], EY[f], w_min=float(g("area_w_min")), w_max=float(g("area_w_max")))
                u, v = eu, ev                                       # 영역 경계 = 노란 선 안쪽 가장자리
                dbg.update(am=am, eu=eu, ev=ev, use=len(eu) > 0, wd=wd, wok=wok, fit=None)
                if g("area_fit"):                                   # 경계 -> 좌우 곡선 (줄마다 양 끝 + RANSAC 2차식)
                    from .area_edges import fit_area_lines
                    G, finfo = fit_area_lines(am, self.undist_ground, roi_row=int(g("seg_roi_row")),
                                              x_max=self.veh.cam_x + float(g("x_max")), tol=float(g("area_fit_tol")),
                                              w_min=float(g("area_w_min")), w_max=float(g("area_w_max")),
                                              lshift=float(g("area_lshift")), lshift_rmax=float(g("area_lshift_rmax")),
                                              par_tol=float(g("area_par_tol")), prefer=self.route_side,
                                              geo_opp_k=float(g("area_geo_opp_k")), geo_close_frac=float(g("area_geo_close_frac")),
                                              geo_par=float(g("area_geo_par")), geo_keep_k=float(g("area_geo_keep_k")))
                    self.pub_par.publish(Float32(data=finfo["par"]))
                    nL_ = 0 if finfo.get("pts_L") is None else len(finfo["pts_L"])
                    nR_ = 0 if finfo.get("pts_R") is None else len(finfo["pts_R"])
                    if nL_ + nR_ == len(G[0]):
                        T = np.r_[np.ones(nL_), -np.ones(nR_)]
                    dbg.update(fit=finfo, G=G)
                self.pub_aw.publish(Float32(data=wd))
                if g("park_switch") and not self.park_sw.on and (not bool(g("park_mission_gate")) or self.mis_park):
                    self.park_sw.on_width(wd)
                    if self.park_sw.on:
                        self.get_logger().info(f"주차 모드 켜짐 ({self.park_sw.why}): 다음 장부터 왼쪽 노란 선 기준")
                self.pub_src.publish(Float32(data=1.0 if len(eu) else 0.0))   # 1 = area 점 있음 (이제 line 대체 없음)
            if len(u) > nmax:
                idx = np.linspace(0, len(u) - 1, nmax).astype(int); u, v = u[idx], v[idx]
            if len(u):   # 원본 픽셀 -> 왜곡 보정된 픽셀 (같은 K로)
                q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
                u, v = q[:, 0].astype(float), q[:, 1].astype(float)
        else:
            und = cv2.remap(img, *self.maps, cv2.INTER_LINEAR)
            m = self.mask(und)
            v, u = np.nonzero(m)
            if len(u) > nmax:
                idx = np.linspace(0, len(u) - 1, nmax).astype(int); u, v = u[idx], v[idx]
        if self.get_parameter("park_switch").value:
            pm_on = self.park_sw.on and (not self.get_parameter("park_mission_gate").value or self.mis_park)
            self.pub_pm.publish(Float32(data=1.0 if pm_on else 0.0))
        X, Y = (np.asarray(G[0], float), np.asarray(G[1], float)) if G is not None else self.ground(u.astype(float), v.astype(float))
        if T is None or len(T) != len(X) or not self.get_parameter("area_side_tag").value:
            T = np.zeros(len(X))
        g = lambda n: float(self.get_parameter(n).value)
        ok = np.isfinite(X) & (X - self.veh.cam_x <= g("x_max")) & (np.abs(Y) <= g("y_max"))
        pts = np.c_[X[ok], Y[ok], T[ok]].astype(np.float32)
        hdr = Header(stamp=msg.header.stamp, frame_id="base_link")   # base_link = 뒷축 가운데로 가정 [TF 확인 필요]
        self.pub.publish(point_cloud2.create_cloud_xyz32(hdr, pts.tolist()))
        ms = float((time.perf_counter() - t0) * 1e3)
        self.pub_ms.publish(Float32(data=ms))
        if (self.seg is not None and self.get_parameter("debug_image").value and self.pub_dbg.get_subscription_count() > 0
                and self.n_img % max(1, int(self.get_parameter("debug_every").value)) == 0):
            self.debug_image(img, dbg, int(ok.sum()), ms, msg.header)

    def debug_image(self, img, dbg, n_used, ms, hdr):
        """인식 모니터 (원본 픽셀 좌표, 왜곡 보정 전). 초록 = area 영역, 빨강 = 영역 경계 점(이번 frame 에 씀),
        회색 = 경계 점(폭 검사 탈락 -> 안 씀), 노랑 = 선 모델 점(line 이거나 area 탈락 때 씀), 파란 가로선 = ROI 위 끝"""
        g = lambda n: self.get_parameter(n).value
        bgr = (img if self.rgb_in is None else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)).copy()
        H, W = bgr.shape[:2]
        if dbg["am"] is not None:
            m = cv2.resize(dbg["am"], (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            bgr[m] = (0.6 * bgr[m] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
        def dots(u, v, col, r=1):
            if u is None or not len(u):
                return
            u = np.clip(np.asarray(u).astype(int), r, W - 1 - r); v = np.clip(np.asarray(v).astype(int), r, H - 1 - r)
            for du in range(-r, r + 1):
                for dv in range(-r, r + 1):
                    bgr[v + dv, u + du] = col
        fi = dbg.get("fit")
        if fi is None:
            dots(dbg["eu"], dbg["ev"], (0, 0, 255), 1)                       # 빨강 = 주행에 쓰는 area 경계 점 (area_fit false)
        else:
            dots(dbg["eu"], dbg["ev"], (150, 150, 150), 0)                   # 회색 = 경계 (참고)
            for side, col in (("L", (255, 0, 255)), ("R", (0, 0, 255))):  # 자홍 = 왼쪽 곡선, 빨강 = 오른쪽 곡선 (주행에 씀)
                Q = fi.get("pts_" + side)
                if Q is None or len(Q) < 2:
                    continue
                pp = self.to_pix(Q[:, 0], Q[:, 1])
                ok_ = np.isfinite(pp).all(1)
                if ok_.sum() >= 2:
                    cv2.polylines(bgr, [pp[ok_].astype(np.int32).reshape(-1, 1, 2)], False, col, 3, cv2.LINE_AA)
        y0 = int(g("seg_roi_row")); cv2.line(bgr, (0, y0), (W - 1, y0), (255, 120, 0), 1)
        fi = dbg.get("fit")
        ftxt = "edges raw" if fi is None else " ".join(f"{sd}:" + ("--" if fi[sd] is None else (f"line{fi['n'+sd]}" if fi[sd][0] == "line" else f"R{fi[sd][1][2]:.2f}m/{fi['n'+sd]}")) for sd in ("L", "R")) + f" w={fi['wd']:.2f}m" + (f" L-in{g('area_lshift')*100:.0f}cm" if fi.get("lshift") else "") + f" par={fi['par']*100:.0f}cm" + (f" Ldrop:{fi['ldrop']}" if fi.get("ldrop") else "")
        pk = dbg.get("park")
        if pk is not None:   # 12-08 주차 모드
            ftxt = f"PARK left line n={pk.get('n_left', 0)} " + (f"centre {pk['centre']:+.2f}m psi {pk['psi_deg']:+.0f}deg" if "centre" in pk else pk.get("reason", ""))
        txt = [f"{'PARK' if pk is not None else 'AREA only'}  {ftxt}",
               f"pts={n_used} proc={ms:.0f}ms"]
        for i, t in enumerate(txt):
            cv2.putText(bgr, t, (6, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, t, (6, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(g("debug_jpeg_q"))])
        if ok:
            self.pub_dbg.publish(CompressedImage(header=hdr, format="jpeg", data=buf.tobytes()))

    def white_line(self, det):
        """stop_line 상자 중 가장 가까운(아래쪽) 것의 가운데 -> 바닥 투영 x (뒷축 앞 m). (예전 그대로, 비교용으로 남김)
        12-04: 상자 전부를 바닥 투영해 /lane/white_line_cands 로, 엔진 상자 원본을 /lane/det_boxes 로 같이 냄"""
        g = lambda n: self.get_parameter(n).value
        B = np.asarray(det["boxes"], float).reshape(-1, 4); S = np.asarray(det["scores"], float); C = np.asarray(det["classes"], float)
        self.pub_det.publish(Float32MultiArray(data=[float(v) for v in np.c_[B, S, C].ravel()]))
        cands = park_vision.stop_line_cands(B, S, C, self.K, self.D, self.ground, int(g("white_line_class")), float(g("white_line_conf")))
        self.pub_wlc.publish(Float32MultiArray(data=[float(v) for c in cands for v in c]))
        ok = (det["classes"] == int(g("white_line_class"))) & (det["scores"] >= float(g("white_line_conf")))
        if not ok.any():
            return
        b = det["boxes"][ok]; b = b[np.argmax(b[:, 3])]
        q = cv2.undistortPoints(np.array([[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]], np.float32), self.K, self.D, P=self.K).reshape(2)
        X, _ = self.ground(np.array([q[0]], float), np.array([q[1]], float))
        if np.isfinite(X[0]):
            self.pub_wl.publish(Float32(data=float(X[0])))

    def entry_line(self, img):
        """칸 입구선 (차 오른쪽, 차로와 나란한 가장 가까운 흰 선). img 는 decode 결과 (seg 경로면 RGB 일 수 있음)"""
        g = lambda n: self.get_parameter(n).value
        bgr = img if self.rgb_in is None else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        P = park_vision.white_ground_points(bgr, self.K, self.D, self.ground, int(g("seg_roi_row")),
                                            float(g("white_contrast")), int(g("white_v_min")), int(g("white_s_max")))
        xr, yr = list(g("entry_x_range")), list(g("entry_y_range"))
        L = park_vision.entry_line(P, xr[0], xr[1], yr[0], yr[1], float(g("entry_max_angle_deg")), float(g("entry_tol")),
                                   int(g("entry_min_inliers")))
        data = [0.0] if L is None else [float(L["n"]), L["a"], L["b"], L["x_lo"], L["x_hi"], L["rms"]]
        self.pub_entry.publish(Float32MultiArray(data=data))

    def decode(self, msg):
        self.rgb_in = None
        if isinstance(msg, CompressedImage):
            return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        enc = msg.encoding.lower()
        if enc not in ("rgb8", "bgr8"):
            self.get_logger().warn(f"영상 형식 {msg.encoding} 미지원 (rgb8/bgr8만)", throttle_duration_sec=5.0)
            return None
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        if self.seg is not None:   # trt_seg는 RGB를 그대로 씀 (변환 생략)
            self.rgb_in = a if enc == "rgb8" else None
            return a if enc == "rgb8" else a.copy()
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if enc == "rgb8" else a.copy()

    def ground(self, u, v):
        return park_vision.ground_xy(self.K, self.veh, u, v)

    def undist_ground(self, u, v):
        """원본 픽셀 -> 바닥 (왜곡 보정 포함)"""
        u = np.asarray(u, float); v = np.asarray(v, float)
        if not len(u):
            return u, v
        q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
        return self.ground(q[:, 0].astype(float), q[:, 1].astype(float))

    def to_pix(self, X, Y):
        """바닥 (X 앞, Y 왼쪽, 뒷축 기준) -> 원본 픽셀 (왜곡 포함). ground_xy 의 역 (디버그 그림용)"""
        vh = self.veh; p = math.radians(vh.cam_pitch_deg); yaw = math.radians(vh.cam_yaw_deg)
        dx = np.asarray(X, float) - vh.cam_x; dy = np.asarray(Y, float) - vh.cam_y
        Xc = dx * math.cos(yaw) + dy * math.sin(yaw); Yc = -dx * math.sin(yaw) + dy * math.cos(yaw)
        h = vh.cam_h
        yo = (h * math.cos(p) - Xc * math.sin(p)) / (Xc * math.cos(p) + h * math.sin(p))
        t = h / (math.sin(p) + yo * math.cos(p)); xo = -Yc / t
        q, _ = cv2.projectPoints(np.c_[xo, yo, np.ones_like(xo)].astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.D)
        return q.reshape(-1, 2)


def main():
    rclpy.init()
    n = LanePointsNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
