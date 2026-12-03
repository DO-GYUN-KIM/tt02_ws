"""영상 -> 노란 선 마스크 -> 바닥 점(뒷축 기준) -> /lane/points (PointCloud2). 초안, 실차 미시험.

방식(method 파라미터)
  classical : 검출 스레드의 05_lane_classical.py와 같은 HSV 노랑 규칙 (label_1124/lanes/classical_params.json 값)
  yolo_seg  : YOLO11n-seg 가중치(pt 또는 Jetson에서 만든 TensorRT engine). yellow_class 이름의 마스크만 씀
              (가중치·클래스 이름은 검출 스레드 결과로 정함 [미정])
바닥 투영: 카메라 높이 h, 아래로 pitch, 뒷축->카메라 x_cam (모두 파라미터). 내일 카메라 각도를 바꾸면 이 값만 바꾼다.
  - 11-24 bag 기준 [추정]: pitch 20.7°, h 0.218 m, x_cam 0.30 m. 왜곡 보정은 camera_info(plumb_bob)로.
  - 예전 bev_src_px/bev_dst_cm 호모그래피 대신 이 방식을 쓰는 이유: 카메라를 다시 달아도 각도·높이만 재면 됨.
header.stamp는 입력 영상의 stamp를 그대로 넘긴다 (lane_follow의 지연 보상이 이 값을 씀).
"""
import math
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, CameraInfo, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header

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
        P("method", "classical")
        P("image_topic", "/camera/image_raw/compressed")
        P("info_topic", "/camera/camera_info")
        P("h", 0.218); P("pitch_deg", 20.7); P("x_cam", 0.30); P("y_cam", 0.0); P("yaw_deg", 0.0)
        P("x_max", 1.30); P("y_max", 0.60)     # 카메라 앞 최대 거리, 좌우 최대
        P("max_points", 600)
        P("yolo_weights", ""); P("yellow_class", "yellow_lane"); P("yolo_conf", 0.3)
        self.K = None; self.D = None; self.maps = None
        self.model = None
        if self.get_parameter("method").value == "yolo_seg":
            from ultralytics import YOLO   # Jetson: TensorRT engine 권장 (엔진은 Jetson에서 직접 만들어야 함)
            self.model = YOLO(self.get_parameter("yolo_weights").value, task="segment")
        self.create_subscription(CameraInfo, self.get_parameter("info_topic").value, self.on_info, 10)
        self.create_subscription(CompressedImage, self.get_parameter("image_topic").value, self.on_img, qos_profile_sensor_data)
        self.pub = self.create_publisher(PointCloud2, "/lane/points", 1)

    def on_info(self, m):
        if self.K is None:
            self.K = np.array(m.k, float).reshape(3, 3); self.D = np.array(m.d, float)
            self.get_logger().info(f"camera_info 받음: fx {self.K[0,0]:.1f} fy {self.K[1,1]:.1f} (fx·fy 차이가 크면 보정 재확인)")

    def mask(self, img):
        if self.model is None:
            return yellow_mask_classical(img)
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
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if self.maps is None:
            h, w = img.shape[:2]
            self.maps = cv2.initUndistortRectifyMap(self.K, self.D, None, self.K, (w, h), cv2.CV_16SC2)
        und = cv2.remap(img, *self.maps, cv2.INTER_LINEAR)
        m = self.mask(und)
        v, u = np.nonzero(m)
        nmax = int(self.get_parameter("max_points").value)
        if len(u) > nmax:
            idx = np.linspace(0, len(u) - 1, nmax).astype(int); u, v = u[idx], v[idx]
        X, Y = self.ground(u.astype(float), v.astype(float))
        g = lambda n: float(self.get_parameter(n).value)
        ok = np.isfinite(X) & (X - g("x_cam") <= g("x_max")) & (np.abs(Y) <= g("y_max"))
        pts = np.c_[X[ok], Y[ok], np.zeros(ok.sum())].astype(np.float32)
        hdr = Header(stamp=msg.header.stamp, frame_id="base_link")   # base_link = 뒷축 가운데로 가정 [TF 확인 필요]
        self.pub.publish(point_cloud2.create_cloud_xyz32(hdr, pts.tolist()))

    def ground(self, u, v):
        g = lambda n: float(self.get_parameter(n).value)
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        p = math.radians(g("pitch_deg")); yaw = math.radians(g("yaw_deg"))
        xo = (u - cx) / fx; yo = (v - cy) / fy            # 광학 좌표 (오른쪽, 아래, 앞=1)
        fwd = math.cos(p) - yo * math.sin(p)               # 차 기준 앞 성분
        down = math.sin(p) + yo * math.cos(p)              # 아래 성분
        left = -xo
        t = np.where(down > 1e-3, g("h") / np.maximum(down, 1e-3), np.nan)
        Xc, Yc = t * fwd, t * left
        cs, sn = math.cos(yaw), math.sin(yaw)
        return g("x_cam") + Xc * cs - Yc * sn, g("y_cam") + Xc * sn + Yc * cs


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
