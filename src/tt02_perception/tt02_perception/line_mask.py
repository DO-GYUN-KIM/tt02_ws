"""검은 바탕 위 흰선 마스크.

- 얇고 밝은 것만: 탑햇(밝기 - 열림 연산)으로 열림 커널보다 넓게 밝은 곳(트랙 밖 바닥, 벽, 책상)을 뺀다
- 흰색만: 채도가 낮아야 하고, 노란선 색상 범위는 명시적으로 뺀다
- 노란선은 버리지 않고 따로 낸다 (split): 트랙 단면 틀 맞추기에서 어느 흰선이 내 선인지 가리는 데 쓴다
"""
import cv2
import numpy as np


class LineMask:
    def __init__(self, ppc, line_max_width_cm=5.0, tophat_min=40, v_min=100, s_max=60,
                 yellow_h=(15, 40), yellow_s_min=35, yellow_v_min=80):
        k = max(3, int(round(2 * line_max_width_cm * ppc)) | 1)   # 흰선 최대 폭의 2배 정사각 커널 (홀수)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self.tophat_min = tophat_min
        self.v_min = v_min
        self.s_max = s_max
        self.yellow_h = yellow_h
        self.yellow_s_min = yellow_s_min
        self.yellow_v_min = yellow_v_min

    def split(self, bgr):
        """(흰선 마스크, 노란선 마스크). 둘 다 얇고 주변보다 밝은 것만."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        thin = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, self.kernel) >= self.tophat_min
        yellow = (h >= self.yellow_h[0]) & (h <= self.yellow_h[1]) & (s >= self.yellow_s_min)
        white = thin & (v >= self.v_min) & (s < self.s_max) & ~yellow
        yel = thin & yellow & (v >= self.yellow_v_min)
        return white.astype(np.uint8) * 255, yel.astype(np.uint8) * 255

    def __call__(self, bgr):
        return self.split(bgr)[0]
