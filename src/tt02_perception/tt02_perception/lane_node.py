"""BEV + HSV + 슬라이딩 윈도우로 '목표 흰선 하나'를 추적해 LaneInfo 발행.

target_line 파라미터/토픽으로 기본선 기준 몇 번째 흰선을 따를지 바꾼다(차선 변경).
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Int8
from cv_bridge import CvBridge
from tt02_interfaces.msg import LaneInfo

from .bev import Bev
from .undistort import Undistorter


class LaneNode(Node):
    def __init__(self):
        super().__init__('lane')
        p = self.declare_parameter
        src = p('bev_src_px', [0.0] * 8).value
        dst = p('bev_dst_cm', [0.0] * 8).value
        if not any(src):
            raise RuntimeError('BEV 미보정: tt02_tools bev_board(또는 bev_calib)로 bev_src_px/bev_dst_cm을 먼저 채운다')
        self.bev = Bev(np.reshape(src, (4, 2)).tolist(), np.reshape(dst, (4, 2)).tolist(),
                       p('px_per_cm', 1.0).value)
        self.white_s_max = p('white_s_max', 60).value
        self.white_v_pct = p('white_v_percentile', 97.0).value   # 고정 임계 대신 상위 % 밝기
        self.n_windows = p('n_windows', 10).value
        self.win_half_cm = p('window_half_width_cm', 10.0).value  # 흰선 간격 30 cm보다 충분히 작게
        self.lookahead_m = p('lookahead_m', 0.5).value
        self.line_gap_cm = p('line_gap_cm', 30.0).value
        self.base_y_cm = p('initial_line_y_cm', 0.0).value       # 목표선 초기 횡위치
        self.track_y_cm = self.base_y_cm
        self.bridge = CvBridge()
        # BEV 4점은 왜곡 보정된 영상 기준이므로 camera_info를 받기 전 프레임은 버린다
        self.undistort = None
        self.info_seen = False
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, 1)
        self.create_subscription(Image, 'camera/image_raw', self.on_image, 1)
        self.create_subscription(Int8, 'mission/target_line', self.on_target, 10)
        self.pub = self.create_publisher(LaneInfo, 'perception/lane', 10)
        self.dbg = self.create_publisher(Image, 'perception/lane_debug', 1)

    def on_info(self, msg):
        if self.info_seen:
            return
        self.info_seen = True
        self.undistort = Undistorter.from_camera_info(msg)
        if self.undistort is None:
            self.get_logger().warn('camera_info가 미보정(K=0): 왜곡 보정 없이 진행. BEV도 같은 조건에서 맞췄는지 확인')
        else:
            self.get_logger().info('왜곡 보정 적용 (HFOV %.1f°, VFOV %.1f°)' % self.undistort.fov_deg())

    def on_target(self, msg):
        # 차선 변경: 추적 기준을 옆 흰선으로 옮긴다 (+ 좌측)
        self.track_y_cm = self.base_y_cm + msg.data * self.line_gap_cm  # TODO 램프 처리

    def white_mask(self, bev_bgr):
        hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        v_thr = np.percentile(hsv[..., 2], self.white_v_pct)
        return ((hsv[..., 1] < self.white_s_max) & (hsv[..., 2] >= v_thr)).astype(np.uint8) * 255

    def on_image(self, msg):
        if not self.info_seen:
            return
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        if self.undistort is not None:
            img = self.undistort(img)
        bev = self.bev.warp(img)
        mask = self.white_mask(bev)
        h, wdt = mask.shape
        ppc = self.bev.ppc
        u = int(self.bev.cm_to_px(0, self.track_y_cm)[0])
        half = int(self.win_half_cm * ppc)
        win_h = h // self.n_windows
        pts = []
        branches = 1
        for i in range(self.n_windows):
            v1, v0 = h - i * win_h, h - (i + 1) * win_h
            lo, hi = max(0, u - half), min(wdt, u + half)
            cols = mask[v0:v1, lo:hi].sum(axis=0)
            if cols.sum() < 255 * 10:
                continue
            u = lo + int(np.average(np.arange(hi - lo), weights=cols))
            pts.append((u, (v0 + v1) / 2))
            # TODO 분기 감지: 윈도우 안 연결 성분이 2개 이상이면 branches 증가
        info = LaneInfo()
        info.header = msg.header
        info.valid = len(pts) >= 3
        if info.valid:
            xs_m, ys_m = zip(*[self.bev.px_to_m(pu, pv) for pu, pv in pts])
            coef = np.polyfit(xs_m, ys_m, 2)               # y = a x^2 + b x + c
            la = self.lookahead_m
            info.lateral_m = float(np.polyval(coef, la))
            info.heading_rad = float(np.arctan(2 * coef[0] * la + coef[1]))
            info.curvature = float(2 * coef[0])
            info.lookahead_m = la
            self.track_y_cm = float(np.polyval(coef, 0.0)) * 100.0  # 다음 프레임 시작점
        info.lines_seen = len(pts) and 1          # TODO 다른 흰선/노란선 개수 세기
        info.branch_count = branches
        info.confidence = min(1.0, len(pts) / self.n_windows)
        self.pub.publish(info)


def main():
    rclpy.init()
    rclpy.spin(LaneNode())
