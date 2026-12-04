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
from rclpy.qos import qos_profile_sensor_data
import time
from sensor_msgs.msg import CompressedImage, Image, CameraInfo, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, Float32, Float32MultiArray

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
        P("entry_line_pub", False); P("entry_line_every", 2)          # 몇 장에 한 번 (Jetson 부하)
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
            if g("lane_source") in ("area", "hybrid"):
                _AreaSeg = TrtSegFused if g("area_engine_io") == "fused" else TrtSeg
                try:
                    self.area = _AreaSeg(g("area_engine"), names=list(g("area_names")))
                    self.get_logger().info(f"area model {g('lane_source')} ({g('area_engine_io')}): {g('area_engine')}")
                except Exception as e:     # 엔진이 없거나 못 읽으면 죽지 않고 line 으로
                    self.area = None
                    self.get_logger().error(f"area 엔진을 못 읽음 -> line 으로 동작: {e}")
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
        self.create_subscription(typ, self.get_parameter("image_topic").value, self.on_img, qos_profile_sensor_data)
        self.pub = self.create_publisher(PointCloud2, "/lane/points", 1)
        self.pub_ms = self.create_publisher(Float32, "/lane/proc_ms", 10)   # 처리 시간 기록용 (부하 확인)
        self.pub_wl = self.create_publisher(Float32, "/lane/white_line_dist", 10)
        self.pub_wlc = self.create_publisher(Float32MultiArray, "/lane/white_line_cands", 10)
        self.pub_det = self.create_publisher(Float32MultiArray, "/lane/det_boxes", 10)
        self.pub_entry = self.create_publisher(Float32MultiArray, "/lane/entry_line", 10)
        self.n_img = 0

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
        if self.seg is not None:
            g = lambda n: self.get_parameter(n).value
            rgb = img[:, :, ::-1] if self.rgb_in is None else self.rgb_in
            (u, v), cnt = self.seg.infer(np.ascontiguousarray(rgb), list(g("seg_classes")), roi_row=int(g("seg_roi_row")),
                                         conf=float(g("seg_conf")), up=int(g("seg_up")))
            self.pub_n.publish(Float32(data=float(sum(v for v in cnt.values() if np.isscalar(v)))))   # 상자 배열(boxes 등)은 빼고 셈
            if "boxes" in cnt:
                self.white_line(cnt)
            if self.area is not None and g("lane_source") != "line":   # 실행 중 param set 으로 line 으로 바꿀 수 있음
                from .area_edges import area_edges, keep_inside, width_ok
                (ua, va), _c = self.area.infer(np.ascontiguousarray(rgb), list(g("area_names")), roi_row=int(g("seg_roi_row")),
                                               conf=float(g("area_conf")), up=int(g("area_up")))
                (eu, ev), am = area_edges(ua, va, roi_row=int(g("seg_roi_row")))
                use = False; wd = float("nan")
                if len(eu):
                    q = cv2.undistortPoints(np.c_[eu, ev].astype(np.float32).reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
                    EX, EY = self.ground(q[:, 0].astype(float), q[:, 1].astype(float))
                    f = np.isfinite(EX)
                    use, wd = width_ok(EX[f], EY[f], w_min=float(g("area_w_min")), w_max=float(g("area_w_max")))
                self.pub_aw.publish(Float32(data=wd))
                self.pub_src.publish(Float32(data=1.0 if use else 0.0))
                if use:
                    if g("lane_source") == "area":
                        u, v = eu, ev                               # 영역 경계 = 노란 선 안쪽 가장자리
                    else:                                           # hybrid: 우리 차로 안의 노란 선 점만
                        u, v = keep_inside(u, v, am, band_px=int(g("area_band_px")))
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
        X, Y = self.ground(u.astype(float), v.astype(float))
        g = lambda n: float(self.get_parameter(n).value)
        ok = np.isfinite(X) & (X - self.veh.cam_x <= g("x_max")) & (np.abs(Y) <= g("y_max"))
        pts = np.c_[X[ok], Y[ok], np.zeros(ok.sum())].astype(np.float32)
        hdr = Header(stamp=msg.header.stamp, frame_id="base_link")   # base_link = 뒷축 가운데로 가정 [TF 확인 필요]
        self.pub.publish(point_cloud2.create_cloud_xyz32(hdr, pts.tolist()))
        self.pub_ms.publish(Float32(data=float((time.perf_counter() - t0) * 1e3)))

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
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        V = self.veh
        p = math.radians(V.cam_pitch_deg); yaw = math.radians(V.cam_yaw_deg)
        xo = (u - cx) / fx; yo = (v - cy) / fy            # 광학 좌표 (오른쪽, 아래, 앞=1)
        fwd = math.cos(p) - yo * math.sin(p)               # 차 기준 앞 성분
        down = math.sin(p) + yo * math.cos(p)              # 아래 성분
        left = -xo
        t = np.where(down > 1e-3, V.cam_h / np.maximum(down, 1e-3), np.nan)
        Xc, Yc = t * fwd, t * left
        cs, sn = math.cos(yaw), math.sin(yaw)
        return V.cam_x + Xc * cs - Yc * sn, V.cam_y + Xc * sn + Yc * cs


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
