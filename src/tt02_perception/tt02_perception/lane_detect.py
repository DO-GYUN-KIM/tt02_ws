"""BEV 흰선 마스크에서 흰선 하나를 골라 계속 따라간다. ROS/cv2 없이 numpy만 쓴다.

차는 두 흰선 사이 중앙이 아니라 흰선 하나 위를 달린다 (사용자, 2026-10-12).
처음에는 차량 중심에 가장 가까운 흰선을 잡고, 이후에는 직전 위치 근처에서만 찾는다.
차선 변경(target_line)은 추적 위치를 흰선 간격만큼 옆으로 옮겨 옆 흰선을 잡게 한다.

좌표: BEV 픽셀 (u 열, v 행), 하단 중앙 = 차량 원점. 지면 m는 x 전방, y 좌측 (Bev.px_to_m).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LaneResult:
    valid: bool = False
    lateral_m: float = 0.0       # 미리보기 지점에서 따라가는 흰선의 횡위치 (+ 좌측)
    heading_rad: float = 0.0
    curvature: float = 0.0
    lines_seen: int = 0          # 가까운 50 cm 안에서 보인 흰선 후보 개수 (참고용)
    line: object = None          # 따라가는 흰선 다항식 y(x) 계수 (m) 또는 None
    rejected: bool = False       # 직전보다 너무 많이 튀어서 버린 프레임
    windows: list = field(default_factory=list)   # 디버그용 (u0, v0, u1, v1)
    points: list = field(default_factory=list)    # 디버그용 (u, v)


class LaneDetector:
    def __init__(self, bev, n_windows=10, win_half_cm=6.0, min_pixels=10, min_points=3,
                 lookahead_m=0.5, line_gap_cm=30.0, search_half_cm=12.0,
                 max_jump_cm=10.0, jump_accept_frames=5, lost_reset_frames=15):
        self.bev = bev
        self.n_windows = n_windows
        self.win_half_cm = win_half_cm          # 윈도우 반폭. 흰선 간격 30 cm의 절반보다 충분히 작게
        self.min_pixels = min_pixels
        self.min_points = min_points
        self.lookahead_m = lookahead_m
        self.line_gap_m = line_gap_cm / 100.0
        self.search_half_cm = search_half_cm    # 추적 중 시작점 탐색 반폭 (< 간격/2: 옆 흰선으로 안 넘어가게)
        self.max_jump_m = max_jump_cm / 100.0
        self.jump_accept_frames = jump_accept_frames   # 튄 값이 이만큼 이어지면 진짜 변화로 받아들인다
        self.lost_reset_frames = lost_reset_frames     # 이만큼 못 찾으면 추적을 풀고 중심에 가까운 선부터 다시 잡는다
        self.track_u = None        # 따라가는 선의 시작 열
        self.target = 0
        self.last_lateral = None
        self.jump_count = 0
        self.lost_count = 0

    def _peaks(self, mask):
        """전방 50 cm 이내 열 합 히스토그램의 봉우리 열들."""
        v_top = max(0, int(self.bev.cm_to_px(50.0, 0.0)[1]))
        hist = (mask[v_top:] > 0).sum(axis=0).astype(float)
        hist = np.convolve(hist, np.ones(5), mode='same')   # 기울어진 선은 한 열에 픽셀이 적어 옆 열과 합친다
        sep = max(1, int(self.line_gap_m * 100 / 2 * self.bev.ppc))
        peaks = []
        cand = np.flatnonzero(hist >= self.min_pixels)
        while cand.size:
            u = int(cand[np.argmax(hist[cand])])
            peaks.append(u)
            cand = cand[np.abs(cand - u) >= sep]
        return hist, peaks

    def _start(self, hist, peaks):
        w = hist.size
        if self.track_u is None:
            if not peaks:
                return None
            return min(peaks, key=lambda u: abs(u - w // 2))      # 차량 중심에 가장 가까운 흰선
        half = int(self.search_half_cm * self.bev.ppc)
        lo, hi = max(0, self.track_u - half), min(w, self.track_u + half)
        if hi <= lo or hist[lo:hi].max() < self.min_pixels:
            return None
        return lo + int(np.argmax(hist[lo:hi]))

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
            return None
        xs, ys = zip(*[self.bev.px_to_m(pu, pv) for pu, pv in pts])
        deg = 2 if len(pts) >= 4 else 1
        coef = np.polyfit(xs, ys, deg)
        if deg == 1:
            coef = np.concatenate([[0.0], coef])
        return coef

    def _lost(self, res):
        self.lost_count += 1
        if self.lost_count >= self.lost_reset_frames:
            self.track_u, self.last_lateral, self.jump_count = None, None, 0
        return res

    def __call__(self, mask, target_line=0):
        res = LaneResult()
        # 차선 변경: 추적 위치를 흰선 간격만큼 옮겨 옆 흰선을 잡는다 (+ 좌측 = u 감소)
        if target_line != self.target:
            if self.track_u is not None:
                self.track_u -= int((target_line - self.target) * self.line_gap_m * 100 * self.bev.ppc)
            self.target = target_line
            self.last_lateral, self.jump_count = None, 0
        hist, peaks = self._peaks(mask)
        res.lines_seen = len(peaks)
        u0 = self._start(hist, peaks)
        if u0 is None:
            return self._lost(res)
        coef = self._slide(mask, u0, res)
        if coef is None:
            return self._lost(res)
        la = self.lookahead_m
        lateral = float(np.polyval(coef, la))
        # 한 프레임에 너무 많이 옮겨졌으면 옆 선이나 잡음을 잡은 것: 버리고 직전 추적 위치를 유지한다
        if self.last_lateral is not None and abs(lateral - self.last_lateral) > self.max_jump_m:
            self.jump_count += 1
            if self.jump_count < self.jump_accept_frames:
                res.rejected = True
                return res
        self.jump_count = 0
        self.lost_count = 0
        self.track_u = u0
        self.last_lateral = lateral
        res.line = coef
        res.valid = True
        res.lateral_m = lateral
        res.heading_rad = float(np.arctan(2 * coef[0] * la + coef[1]))
        res.curvature = float(2 * coef[0])
        return res
