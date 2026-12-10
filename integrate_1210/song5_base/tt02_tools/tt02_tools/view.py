"""카메라 원본(camera/image_raw)과 BEV 처리 결과(perception/lane_debug)를 한 창에 나란히 띄운다.

사용: ros2 run tt02_tools view   (lane_node와 카메라가 떠 있어야 함. q/ESC로 종료)
"""
import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class View(Node):
    def __init__(self):
        super().__init__('view')
        self.bridge = CvBridge()
        self.raw = None
        self.bev = None
        self.create_subscription(Image, 'camera/image_raw', lambda m: self.set('raw', m), 1)
        self.create_subscription(Image, 'perception/lane_debug', lambda m: self.set('bev', m), 1)
        self.create_timer(0.033, self.show)

    def set(self, k, msg):
        setattr(self, k, self.bridge.imgmsg_to_cv2(msg, 'bgr8'))

    def show(self):
        h = 480
        tiles = []
        for img, title in ((self.raw, 'camera raw'), (self.bev, 'BEV (lane_debug)')):
            if img is None:
                img = np.zeros((h, h, 3), np.uint8)
                title += ' (no data)'
            s = h / img.shape[0]
            img = cv2.resize(img, (int(img.shape[1] * s), h))
            cv2.putText(img, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(img)
        cv2.imshow('tt02 view', np.hstack(tiles))
        if cv2.waitKey(1) in (27, ord('q')):
            rclpy.shutdown()


def main():
    rclpy.init()
    node = View()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    cv2.destroyAllWindows()
