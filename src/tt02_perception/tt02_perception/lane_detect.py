"""BEV 흰선 마스크에서 좌우 경계선을 찾아 차로 중앙선을 구한다. ROS/cv2 없이 numpy만 쓴다.

좌표: BEV 픽셀 (u 열, v 행), 하단 중앙 = 차량 원점. 지면 m는 x 전방, y 좌측 (Bev.px_to_m).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LaneResult:
    valid: bool = False
    lateral_m: float = 0.0       # 미리보기 지점에서 중앙선 횡위치 (+ 좌측)
    heading_rad: float = 0.0
    curvature: float = 0.0
    lines_seen: int = 0          # 0, 1, 2
    left: object = None          # 경계선 다항식 y(x) 계수 (m) 또는 None
    right: object = None
    center: object = None
    windows: list = field(default_factory=list)   # 디버그용 (u0, v0, u1, v1)
    points: list = field(default_factory=list)    # 디버그용 (u, v)


class LaneDetector:
    def __init__(self, bev, n_windows=10, win_half_cm=10.0, min_pixels=10, min_points=3,
                 lookahead_m=0.5, lane_width_cm=30.0, lane_width_range_cm=(20.0, 45.0)):
        self.bev = bev
        self.n_windows = n_windows
        self.win_half_cm = win_half_cm
        self.min_pixels = min_pixels
        self.min_points = min_points
        self.lookahead_m = lookahead_m
        # 차로 폭: 0이면 모름. 두 선이 함께 보일 때마다 갱신하고, 한 선만 보이면 이 값으로 중앙을 추정
        self.lane_width_m = lane_width_cm / 100.0
        self.width_lo, self.width_hi = (w / 100.0 for w in lane_width_range_cm)
        self.prev_base = {'left': None, 'right': None}   # 이전 프레임 시작 열

    def _start_cols(self, mask):
        """전방 50 cm 이내 열 합 히스토그램에서 차량 중심 왼쪽/오른쪽 시작 열.

        이전 프레임에서 잡은 선은 중심을 넘어가도 그 근처에서 계속 따라간다 (커브에서 좌우가 뒤바뀌지 않게).
        """
        h, w = mask.shape
        v_top = max(0, int(self.bev.cm_to_px(50.0, 0.0)[1]))   # 50 cm 이내만: 급커브에서 선이 중심을 넘기 전
        hist = (mask[v_top:] > 0).sum(axis=0)
        hist = np.convolve(hist, np.ones(5), mode='same')   # 기울어진 선은 한 열에 픽셀이 적어 옆 열과 합친다
        mid = w // 2
        half = int(self.win_half_cm * self.bev.ppc)
        thr = self.min_pixels
        starts = {}
        for side, lo, hi in (('left', 0, mid), ('right', mid, w)):
            prev = self.prev_base[side]
            if prev is not None:
                lo, hi = max(0, prev - 2 * half), min(w, prev + 2 * half)
                seg = hist[lo:hi]
                starts[side] = lo + int(np.argmax(seg)) if seg.size and seg.max() >= thr else None
                continue
            # 처음 잡을 때는 가장 밝은 열이 아니라 차량 중심에 가장 가까운 선 (옆 차로 선을 잡지 않게)
            cand = lo + np.flatnonzero(hist[lo:hi] >= thr)
            if cand.size == 0:
                starts[side] = None
                continue
            near = int(cand[np.argmin(np.abs(cand - mid))])
            a, b = max(0, near - half), min(w, near + half)
            starts[side] = a + int(np.argmax(hist[a:b]))
        # 같은 선을 양쪽에서 잡았으면 이전에 그 선을 보던 쪽만 남긴다
        if starts['left'] is not None and starts['right'] is not None and \
                abs(starts['left'] - starts['right']) < 2 * half:
            drop = 'left' if self.prev_base['left'] is None else 'right'
            starts[drop] = None
        return starts

    def _slide(self, mask, u, res):
        h, w = mask.shape
        half = int(self.win_half_cm * self.bev.ppc)
        win_h = h // self.n_windows
        pts = []
        du = 0                                   # 커브에서 윈도우가 선을 놓치지 않게 직전 이동량만큼 미리 옮긴다
        for i in range(self.n_windows):
            v1, v0 = h - i * win_h, h - (i + 1) * win_h
            lo, hi = max(0, u - half), min(w, u + half)
            if hi - lo < 2:
                break
            res.windows.append((lo, v0, hi, v1))
            cols = (mask[v0:v1, lo:hi] > 0).sum(axis=0)
            if cols.sum() < self.min_pixels:
                u += du
                continue
            u_new = lo + int(round(np.average(np.arange(hi - lo), weights=cols)))
            if pts:
                du = u_new - pts[-1][0]
            u = u_new + du
            pts.append((u_new, (v0 + v1) / 2))
        res.points.extend(pts)
        if len(pts) < self.min_points:
            return None, None
        xs, ys = zip(*[self.bev.px_to_m(pu, pv) for pu, pv in pts])
        deg = 2 if len(pts) >= 4 else 1
        coef = np.polyfit(xs, ys, deg)
        if deg == 1:
            coef = np.concatenate([[0.0], coef])
        return coef, pts[0][0]

    def __call__(self, mask, target_line=0):
        res = LaneResult()
        starts = self._start_cols(mask)
        bases = {}
        for side in ('left', 'right'):
            coef, base = (None, None) if starts[side] is None else self._slide(mask, starts[side], res)
            setattr(res, side, coef)
            bases[side] = base
        left, right = res.left, res.right
        # 두 선이 너무 가깝거나 순서가 뒤집혔으면 같은 선을 두 번 잡은 것: 이전에 보던 쪽만 남긴다
        if left is not None and right is not None:
            width = np.polyval(left, 0.3) - np.polyval(right, 0.3)
            if not (self.width_lo <= width <= self.width_hi):
                if self.prev_base['right'] is None:
                    right = res.right = None
                else:
                    left = res.left = None
            else:
                self.lane_width_m = width if self.lane_width_m <= 0 else 0.8 * self.lane_width_m + 0.2 * width
        for side in ('left', 'right'):
            self.prev_base[side] = bases[side] if getattr(res, side) is not None else None
        res.lines_seen = int(left is not None) + int(right is not None)

        half_w = np.array([0.0, 0.0, self.lane_width_m / 2])
        if left is not None and right is not None:
            center = (left + right) / 2
        elif left is not None and self.lane_width_m > 0:
            center = left - half_w
        elif right is not None and self.lane_width_m > 0:
            center = right + half_w
        else:
            return res
        # 차선 변경(mission/target_line): 중앙선을 차로 폭만큼 옆으로 옮긴다 (+ 좌측)
        center = center + np.array([0.0, 0.0, target_line * self.lane_width_m])
        la = self.lookahead_m
        res.center = center
        res.valid = True
        res.lateral_m = float(np.polyval(center, la))
        res.heading_rad = float(np.arctan(2 * center[0] * la + center[1]))
        res.curvature = float(2 * center[0])
        return res
