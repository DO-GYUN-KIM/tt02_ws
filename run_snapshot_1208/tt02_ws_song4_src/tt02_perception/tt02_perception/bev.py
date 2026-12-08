"""BEV 변환. src_px: 이미지 4점, dst_cm: 같은 4점의 지면 좌표(cm, x 전방, y 좌측)."""
import cv2
import numpy as np


class Bev:
    def __init__(self, src_px, dst_cm, px_per_cm=1.0, width_cm=120, length_cm=150):
        self.ppc = px_per_cm
        self.size = (int(width_cm * px_per_cm), int(length_cm * px_per_cm))
        self.width_cm, self.length_cm = width_cm, length_cm
        # 지면 cm -> BEV 픽셀 (BEV 하단 중앙 = 차량 앞 원점)
        dst_px = [self.cm_to_px(x, y) for x, y in dst_cm]
        self.H = cv2.getPerspectiveTransform(np.float32(src_px), np.float32(dst_px))

    def cm_to_px(self, x_cm, y_cm):
        u = self.size[0] / 2 - y_cm * self.ppc
        v = self.size[1] - x_cm * self.ppc
        return [u, v]

    def px_to_m(self, u, v):
        y_cm = (self.size[0] / 2 - u) / self.ppc
        x_cm = (self.size[1] - v) / self.ppc
        return x_cm / 100.0, y_cm / 100.0

    def warp(self, img):
        return cv2.warpPerspective(img, self.H, self.size)
