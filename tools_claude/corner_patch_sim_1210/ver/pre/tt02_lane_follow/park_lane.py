"""주차 구간 차선 (12-08, 도균 결정): 주차 표지판(YOLO) 또는 area 폭으로 '주차 모드'로 바꾸고, 그 뒤로는
선 모델의 왼쪽 노란 선만 믿어 차로를 만든다.

왜 (12-07 녹화 142824 42.75 s, 142957 103.75 s, 결과 park_song3_1208/결과_주차_song3_1208.md):
  - area 모델은 주차 칸을 주행 영역으로 잡음 -> 폭 0.48 -> 0.9~1.04 m, 차로 방향 +22~36° 틀어짐.
  - 칸이 시작되는 곳에서 오른쪽 노란 선이 끝남 -> 선 모델 + perline 도 '왼쪽만' 모드에서 가운데 +0.10~0.17 m 틀어짐.
  - 왼쪽 노란 선 자체는 끝까지 안정 (가운데 +0.01~0.05 m, 0~10°).
그래서 주차 모드에서는 왼쪽 노란 선 점 + 그 선을 선 간격(w_line)만큼 오른쪽으로 옮긴 '가상 오른쪽 선' 점을 낸다.
lane_follow(perline)는 바꾸지 않아도 두 선을 보고 가운데 = 왼쪽 선 - w_line/2 를 만든다.

이 파일은 ROS 없이 시험할 수 있게 순수 numpy 만 쓴다.
"""
import math
import numpy as np


class ParkSwitch:
    """주차 모드 전환 (한 번 켜지면 끝까지 유지 = latch).
    trigger: sign = 주차 표지판 / width = area 폭 / sign_or_width = 둘 중 먼저 오는 것"""

    def __init__(self, trigger="sign_or_width", sign_conf=0.5, sign_n=3, width_min=0.60, width_n=3):
        self.trigger = trigger
        self.sign_conf = float(sign_conf); self.sign_n = int(sign_n)
        self.width_min = float(width_min); self.width_n = int(width_n)
        self.k_sign = 0; self.k_w = 0
        self.on = False; self.why = ""

    def on_sign(self, conf_max):
        """검출 메시지 한 번마다: 주차 표지판의 가장 높은 점수 (없으면 0)"""
        if self.on or self.trigger not in ("sign", "sign_or_width"):
            return self.on
        self.k_sign = self.k_sign + 1 if conf_max >= self.sign_conf else 0
        if self.k_sign >= self.sign_n:
            self.on = True; self.why = f"sign conf>={self.sign_conf} x{self.sign_n}"
        return self.on

    def on_width(self, w):
        """area 영상 한 장마다: 앞 0.45~0.95 m 영역 폭 [m] (nan = 못 잼)"""
        if self.on or self.trigger not in ("width", "sign_or_width"):
            return self.on
        self.k_w = self.k_w + 1 if (w is not None and np.isfinite(w) and w > self.width_min) else 0
        if self.k_w >= self.width_n:
            self.on = True; self.why = f"area width>{self.width_min} x{self.width_n}"
        return self.on


def sign_dist(X, cam_x, cam_h, sign_h):
    """box_det 의 X (상자 아래 끝을 '바닥'으로 보고 투영) -> 실제 앞 거리 [m, 뒷축 기준].
    표지판 판 아래 끝은 바닥이 아니라 sign_h 높이에 떠 있음 -> 카메라에서 나간 같은 시선이 sign_h 높이에서 만나는 점.
    시선 길이가 (cam_h - sign_h)/cam_h 배로 줄어듦 (X, Y 모두 같은 비율). sign_h = 0 이면 그대로."""
    if X is None or not np.isfinite(X) or sign_h >= cam_h:
        return float("nan")
    return cam_x + (float(X) - cam_x) * (cam_h - sign_h) / cam_h


def sign_conf_from_det(data, cls_id, d_max=0.0, cam_x=0.0, cam_h=1.0, sign_h=0.0):
    """box_det_node /det/boxes [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n] -> 그 클래스 최고 점수.
    d_max > 0 이면 실제 앞 거리(sign_dist) <= d_max 인 상자만 (12-08 도균: 8 m 밖에서 보이자마자 켜지면 안 됨)"""
    if data is None or len(data) < 2:
        return 0.0
    n = int(data[1]); best = 0.0
    for i in range(n):
        b = data[2 + 8 * i: 10 + 8 * i]
        if len(b) == 8 and int(round(b[0])) == cls_id:
            if d_max > 0:
                d = sign_dist(b[2], cam_x, cam_h, sign_h)
                if not (np.isfinite(d) and d <= d_max):
                    continue
            best = max(best, float(b[1]))
    return best


def left_line_lane(X, Y, prev=None, w_line=0.52, x_rng=(0.35, 1.60), y_rng=(0.02, 0.70), bin_dx=0.10,
                   band=0.05, gate=0.10, min_pts=12, n_out=40):
    """선 모델 바닥 점 (X 앞, Y 왼쪽, 뒷축 기준) -> 왼쪽 노란 선 + 가상 오른쪽 선 점.
    왼쪽 선 고르기: X 칸(bin_dx)마다 왼쪽 띠(y_rng) 안에서 차에 가장 가까운 점(최소 Y) 주변 band 안의 점.
      (그 바깥 +0.5 m 쯤의 옆 차로 노란 선, 오른쪽 칸 선(Y<0)은 빠짐)
    prev (지난번 맞춘 [a, b, c]) 가 있으면 그 곡선에서 gate 넘게 벗어난 점은 버림 (급점프 막기).
    반환: (pts (N,2) 또는 None, coef [a,b,c] 또는 None, info dict)"""
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    ok = np.isfinite(X) & np.isfinite(Y) & (X >= x_rng[0]) & (X <= x_rng[1]) & (Y >= y_rng[0]) & (Y <= y_rng[1])
    X, Y = X[ok], Y[ok]
    info = dict(n_in=int(ok.sum()), n_left=0, reason="")
    if prev is not None:
        a, b, c = prev
        near = np.abs(Y - (a + b * X + c * X * X)) < gate
        X, Y = X[near], Y[near]
    if len(X) < min_pts:
        info["reason"] = "few"; return None, None, info
    keep = np.zeros(len(X), bool)
    edges = np.arange(x_rng[0], x_rng[1] + bin_dx, bin_dx)
    for lo in edges[:-1]:
        m = (X >= lo) & (X < lo + bin_dx)
        if m.any():
            keep |= m & (Y <= Y[m].min() + band)
    Xl, Yl = X[keep], Y[keep]
    info["n_left"] = int(len(Xl))
    if len(Xl) < min_pts or np.ptp(Xl) < 0.25:
        info["reason"] = "short"; return None, None, info
    deg = 2 if np.ptp(Xl) >= 0.6 else 1
    co = np.polyfit(Xl, Yl, deg)
    for _ in range(2):                                  # 한 번 더: 곡선에서 3 cm 넘게 먼 점 빼고 다시
        r = np.abs(Yl - np.polyval(co, Xl)); k = r < 0.03
        if k.sum() < min_pts:
            break
        Xl, Yl = Xl[k], Yl[k]; co = np.polyfit(Xl, Yl, deg)
    coef = [float(co[-1]), float(co[-2]), float(co[0]) if deg == 2 else 0.0]
    a, b, c = coef
    xs = np.linspace(max(x_rng[0], Xl.min()), min(x_rng[1], Xl.max()), n_out)
    yl = a + b * xs + c * xs * xs
    th = np.arctan(b + 2 * c * xs)                      # 선 방향
    xr = xs + w_line * np.sin(th); yr = yl - w_line * np.cos(th)   # 선에 수직으로 오른쪽 w_line
    pts = np.r_[np.c_[xs, yl], np.c_[xr, yr]]
    info.update(a=a, psi_deg=math.degrees(math.atan(b)), centre=a - w_line / 2)
    return pts, coef, info
