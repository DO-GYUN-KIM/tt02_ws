"""미션 트리거용 장면 정보: 밝기, 빨간 바닥 비율, 정지선, 차단기, 표지판."""
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from cv_bridge import CvBridge
from tt02_interfaces.msg import SceneInfo


class SceneNode(Node):
    def __init__(self):
        super().__init__('scene')
        p = self.declare_parameter
        self.roi = p('front_roi', [0.3, 0.6, 0.7, 1.0]).value   # x0,y0,x1,y1 비율
        self.red_s_min = p('red_s_min', 100).value
        self.red_v_min = p('red_v_min', 60).value
        self.bridge = CvBridge()
        # 12-03 도균 규칙: 카메라는 압축 영상이 기본 (원본 0.9 MB는 CPU가 바쁘면 손실 [측정 12-03])
        self.create_subscription(CompressedImage, 'camera/image_raw/compressed', self.on_image, 1)
        self.pub = self.create_publisher(SceneInfo, 'perception/scene', 10)

    def red_mask(self, hsv):
        s_ok = (hsv[..., 1] > self.red_s_min) & (hsv[..., 2] > self.red_v_min)
        h = hsv[..., 0]
        return ((h < 10) | (h > 170)) & s_ok     # 빨강은 H 0~10, 170~180 두 구간

    def on_image(self, msg):
        img = self.bridge.compressed_imgmsg_to_cv2(msg, 'bgr8')
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hh, ww = hsv.shape[:2]
        x0, y0, x1, y1 = self.roi
        roi = hsv[int(y0 * hh):int(y1 * hh), int(x0 * ww):int(x1 * ww)]
        out = SceneInfo()
        out.header = msg.header
        out.brightness = float(hsv[..., 2].mean())
        out.red_ratio = float(self.red_mask(roi).mean())
        # TODO 정지선: BEV에서 가로 방향 흰 점선 검출 후 거리 계산
        # TODO 차단기: 상단 ROI의 빨강/흰 줄무늬 막대 검출 -> barrier_closed
        # TODO 표지판: 차단기 근처 ROI에서 -> / 회전 화살표 분류 (템플릿/ORB, 필요시 CNN)
        out.sign = ''
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(SceneNode())
