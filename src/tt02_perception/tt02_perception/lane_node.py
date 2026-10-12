"""BEV + HSV + 슬라이딩 윈도우로 좌우 흰선을 찾아 차로 중앙선을 LaneInfo로 발행.

한 선만 보이면 차로 폭(실측값 또는 두 선이 함께 보일 때 학습한 값)의 절반만큼 옮겨 중앙을 추정한다.
mission/target_line(+1 왼쪽 차로)으로 중앙선을 차로 폭만큼 옮긴다(차선 변경).
perception/lane_debug: BEV 위에 마스크, 윈도우, 경계선, 중앙선, 미리보기 점을 그린 영상 (rqt_image_view로 확인).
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
from .lane_detect import LaneDetector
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
                       p('px_per_cm', 1.0).value,
                       width_cm=p('bev_width_cm', 120.0).value,     # 좌우 ±60 cm
                       length_cm=p('bev_length_cm', 100.0).value)   # 앞바퀴 축에서 전방 거리
        self.white_s_max = p('white_s_max', 60).value
        self.white_v_pct = p('white_v_percentile', 97.0).value   # 고정 임계 대신 상위 % 밝기
        self.white_v_min = p('white_v_min', 120).value            # 어두운 화면에서 바닥을 선으로 잡지 않게
        self.detect = LaneDetector(
            self.bev,
            n_windows=p('n_windows', 10).value,
            win_half_cm=p('window_half_width_cm', 10.0).value,
            lookahead_m=p('lookahead_m', 0.5).value,
            lane_width_cm=p('lane_width_cm', 30.0).value,         # 0이면 두 선이 함께 보일 때 학습
            lane_width_range_cm=p('lane_width_range_cm', [20.0, 45.0]).value)
        self.debug = p('publish_debug', True).value
        self.target_line = 0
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
        self.target_line = msg.data   # TODO 램프 처리

    def white_mask(self, bev_bgr):
        hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        v = hsv[..., 2]
        seen = v > 0                  # BEV에서 카메라 시야 밖(검은 영역)은 임계 계산에서 뺀다
        if not seen.any():
            return np.zeros(v.shape, np.uint8)
        v_thr = max(np.percentile(v[seen], self.white_v_pct), self.white_v_min)
        return ((hsv[..., 1] < self.white_s_max) & (v >= v_thr)).astype(np.uint8) * 255

    def on_image(self, msg):
        if not self.info_seen:
            return
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        if self.undistort is not None:
            img = self.undistort(img)
        bev = self.bev.warp(img)
        mask = self.white_mask(bev)
        r = self.detect(mask, self.target_line)
        info = LaneInfo()
        info.header = msg.header
        info.valid = r.valid
        info.lateral_m = r.lateral_m
        info.heading_rad = r.heading_rad
        info.curvature = r.curvature
        info.lookahead_m = self.detect.lookahead_m
        info.lines_seen = r.lines_seen
        info.branch_count = 1                       # TODO 분기 감지 (현재 트랙엔 불필요)
        info.confidence = min(1.0, len(r.points) / (2.0 * self.detect.n_windows))
        self.pub.publish(info)
        if self.debug and self.dbg.get_subscription_count() > 0:
            self.dbg.publish(self.bridge.cv2_to_imgmsg(self.draw(bev, mask, r), 'bgr8', header=msg.header))

    def draw(self, bev, mask, r):
        out = bev.copy()
        out[mask > 0] = (0, 255, 255)
        for u0, v0, u1, v1 in r.windows:
            cv2.rectangle(out, (u0, v0), (u1, v1), (80, 80, 80), 1)
        for u, v in r.points:
            cv2.circle(out, (int(u), int(v)), 2, (0, 0, 255), -1)
        xs = np.linspace(0.0, self.bev.length_cm / 100.0, 30)
        for coef, color in ((r.left, (255, 0, 0)), (r.right, (255, 0, 0)), (r.center, (0, 255, 0))):
            if coef is None:
                continue
            pts = np.int32([self.bev.cm_to_px(x * 100, np.polyval(coef, x) * 100) for x in xs])
            cv2.polylines(out, [pts], False, color, 1)
        if r.valid:
            u, v = self.bev.cm_to_px(self.detect.lookahead_m * 100, r.lateral_m * 100)
            cv2.circle(out, (int(u), int(v)), 4, (0, 255, 0), -1)
        u_mid = out.shape[1] // 2
        cv2.line(out, (u_mid, out.shape[0] - 1), (u_mid, out.shape[0] - 15), (255, 255, 255), 1)
        return out


def main():
    rclpy.init()
    rclpy.spin(LaneNode())
