"""BEV + 흰선 마스크 + 슬라이딩 윈도우로 흰선 하나를 따라가며 LaneInfo로 발행.

차는 두 흰선 사이 중앙이 아니라 흰선 하나 위를 달린다 (사용자, 2026-10-12). 처음엔 차 중심에 가장 가까운 흰선을 잡는다
(follow_line: left/right로 고정 가능). 어느 흰선이 내 선인지는 흰/노란선 후보 전체를 트랙 단면 틀
(노랑-20-흰-30-흰-20-노랑)에 맞춰 정한다 (lane_detect.py).
mission/target_line(+1 왼쪽 흰선, -1 오른쪽 흰선, 0 유지)으로 옆 흰선으로 옮겨 탄다(차선 변경).
트랙 중앙 위치(centre_lateral_m)도 내서 controller가 두 선 사이를 부드럽게 옮겨 가게 한다.
perception/lane_debug: BEV 위에 흰 마스크(노랑 칠), 노란선 마스크(주황), 윈도우, 따라가는 선, 미리보기 점,
틀 자리(아래쪽 눈금: 흰 W / 주황 Y / 초록 = 내 선)를 그린 영상 (rqt_image_view로 확인).
"""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Int8
from cv_bridge import CvBridge
from tt02_interfaces.msg import LaneInfo

from .bev import Bev
from .lane_detect import LaneDetector
from .line_mask import LineMask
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
        ppc = self.bev.ppc
        self.mask = LineMask(
            ppc,
            line_max_width_cm=p('line_max_width_cm', 5.0).value,  # 이보다 넓게 밝은 곳은 선이 아님 (바닥, 벽)
            tophat_min=p('tophat_min', 40).value,                 # 주변보다 이만큼 밝아야 선
            v_min=p('white_v_min', 100).value,
            s_max=p('white_s_max', 60).value,
            yellow_h=p('yellow_h_range', [15, 40]).value,         # 노란선 색상 범위 (OpenCV H 0~180)
            yellow_s_min=p('yellow_s_min', 35).value,
            yellow_v_min=p('yellow_v_min', 80).value)
        self.detect = LaneDetector(
            self.bev,
            n_windows=p('n_windows', 10).value,
            win_half_cm=p('window_half_width_cm', 6.0).value,
            lookahead_m=p('lookahead_m', 0.5).value,
            line_gap_cm=p('line_gap_cm', 30.0).value,             # 흰선 간격 (차선 변경 거리)
            yellow_gap_cm=p('yellow_gap_cm', 20.0).value,         # 흰선-바깥 노란선 간격
            search_half_cm=p('search_half_width_cm', 12.0).value,
            max_jump_cm=p('max_jump_cm', 10.0).value,
            jump_accept_frames=p('jump_accept_frames', 5).value,
            lost_reset_frames=p('lost_reset_frames', 15).value,
            fit_tol_cm=p('fit_tol_cm', 4.0).value,
            fit_min_margin=p('fit_min_margin', 0.4).value,
            follow_line=p('follow_line', 'auto').value)
        self.debug = p('publish_debug', True).value
        self.target_line = 0
        self.bridge = CvBridge()
        # BEV 4점은 왜곡 보정된 영상 기준이므로 camera_info를 받기 전 프레임은 버린다
        self.undistort = None
        self.info_seen = False
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, 1)
        # 12-03 도균 규칙: 카메라는 압축 영상이 기본 (원본 0.9 MB는 CPU가 바쁘면 손실 [측정 12-03])
        self.create_subscription(CompressedImage, 'camera/image_raw/compressed', self.on_image, 1)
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
        self.target_line = msg.data   # 부드럽게 옮기는 건 controller (centre_lateral_m 기준)

    def on_image(self, msg):
        if not self.info_seen:
            return
        img = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        if self.undistort is not None:
            img = self.undistort(img)
        bev = self.bev.warp(img)
        mask, yellow = self.mask.split(bev)
        r = self.detect(mask, self.target_line, yellow)
        info = LaneInfo()
        info.header = msg.header
        info.valid = r.valid
        info.lateral_m = r.lateral_m
        info.heading_rad = r.heading_rad
        info.curvature = r.curvature
        info.lookahead_m = self.detect.lookahead_m
        info.lines_seen = r.lines_seen
        info.branch_count = 1                       # TODO 분기 감지 (현재 트랙엔 불필요)
        info.confidence = min(1.0, len(r.points) / float(self.detect.n_windows))
        info.own_line = r.own_line
        info.centre_lateral_m = float(r.centre_lateral_m)
        self.pub.publish(info)
        if self.debug and self.dbg.get_subscription_count() > 0:
            self.dbg.publish(self.bridge.cv2_to_imgmsg(self.draw(bev, mask, yellow, r), 'bgr8', header=msg.header))

    def draw(self, bev, mask, yellow, r):
        out = bev.copy()
        out[mask > 0] = (0, 255, 255)
        out[yellow > 0] = (0, 128, 255)
        v_ref = int(self.bev.cm_to_px(self.detect.X_REF * 100, 0.0)[1])
        for u, kind, own in r.slots:
            color = (0, 255, 0) if own else ((255, 255, 255) if kind == 'W' else (0, 128, 255))
            cv2.line(out, (int(u), v_ref - 8), (int(u), v_ref + 8), color, 2 if own else 1)
        for u0, v0, u1, v1 in r.windows:
            cv2.rectangle(out, (u0, v0), (u1, v1), (80, 80, 80), 1)
        for u, v in r.points:
            cv2.circle(out, (int(u), int(v)), 2, (0, 0, 255), -1)
        xs = np.linspace(0.0, self.bev.length_cm / 100.0, 30)
        if r.line is not None:
            pts = np.int32([self.bev.cm_to_px(x * 100, np.polyval(r.line, x) * 100) for x in xs])
            cv2.polylines(out, [pts], False, (0, 255, 0), 1)
        if r.rejected:
            cv2.putText(out, 'jump', (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        if r.via_partner:
            cv2.putText(out, 'partner ' + r.ref, (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
        cv2.putText(out, ('fit %.1f' if r.fit_ok else 'fit? %.1f') % r.fit_margin, (out.shape[1] - 70, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255) if r.fit_ok else (0, 0, 255), 1)
        side = self.detect.side or '?'
        cv2.putText(out, 'side ' + side, (out.shape[1] - 70, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        if r.valid:
            u, v = self.bev.cm_to_px(self.detect.lookahead_m * 100, r.lateral_m * 100)
            cv2.circle(out, (int(u), int(v)), 4, (0, 255, 0), -1)
        u_mid = out.shape[1] // 2
        cv2.line(out, (u_mid, out.shape[0] - 1), (u_mid, out.shape[0] - 15), (255, 255, 255), 1)
        return out


def main():
    rclpy.init()
    rclpy.spin(LaneNode())
