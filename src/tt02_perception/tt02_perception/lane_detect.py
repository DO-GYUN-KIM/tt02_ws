"""BEV 흰선 마스크에서 흰선 하나를 골라 계속 따라간다. ROS/cv2 없이 numpy만 쓴다.

차는 두 흰선 사이 중앙이 아니라 흰선 하나 위를 달린다 (사용자, 2026-10-12).
처음에는 차량 중심에 가장 가까운 흰선을 잡고, 이후에는 직전 위치 근처에서만 찾는다.
차선 변경(target_line)은 추적 위치를 흰선 간격만큼 옆으로 옮겨 옆 흰선을 잡게 한다.

두 흰선 중 어느 쪽(왼쪽/오른쪽)을 따라가는지 기억한다. 급커브에서 따라가던 선을 놓쳐도
짝 흰선이 보이면 그 선에서 간격만큼 옮긴 위치를 따라가고, 다시 잡을 때도 "차에 가까운 선"이 아니라
기억한 쪽을 고른다. 그래서 차가 바깥으로 밀려도 옆 흰선으로 갈아타지 않는다.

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
    via_partner: bool = False    # 따라가던 선 대신 짝 흰선에서 간격만큼 옮겨 구한 값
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
        self.jump_accept_frames = jump_accept_frames   # 튄 값이 이만큼 이어지면 진짜 변화로 받아들인다 (간격/2 미만만)
        self.lost_reset_frames = lost_reset_frames     # 이만큼 못 찾으면 추적을 풀고 다시 잡는다
        self.track_u = None        # 따라가는 선의 시작 열
        self.side = None           # 두 흰선 중 따라가는 쪽: 'left'(짝이 오른쪽) / 'right'(짝이 왼쪽) / None(모름)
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
            pair = self._pair(peaks)
            if pair is not None and self.side is not None:
                return pair[0] if self.side == 'left' else pair[1]   # 기억한 쪽 흰선
            if self.side is not None and pair is None and self.lost_count < 2 * self.lost_reset_frames:
                return None        # 짝 없이 한 줄만 보이면 어느 쪽 선인지 모른다: 잠시 짝이 같이 보이길 기다린다
                                   # (더 오래 못 찾으면 멈춰 서지 않게 차에 가까운 선으로 다시 잡는다)
            return min(peaks, key=lambda u: abs(u - w // 2))      # 처음: 차량 중심에 가장 가까운 흰선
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

    def _gap_px(self):
        return int(round(self.line_gap_m * 100 * self.bev.ppc))

    def _pair(self, peaks):
        """간격이 흰선 간격(±1/3)인 봉우리 쌍 (왼쪽 u, 오른쪽 u). 여러 개면 차량 중심에 가까운 쌍."""
        gap, tol = self._gap_px(), self._gap_px() / 3
        pairs = [(a, b) for a in peaks for b in peaks if a < b and abs((b - a) - gap) <= tol]
        if not pairs:
            return None
        mid = (self.bev.size[0]) / 2
        return min(pairs, key=lambda ab: abs((ab[0] + ab[1]) / 2 - mid))

    def _update_side(self, u, peaks):
        gap, tol = self._gap_px(), self._gap_px() / 3
        if any(abs(p - (u + gap)) <= tol for p in peaks):
            self.side = 'left'
        elif any(abs(p - (u - gap)) <= tol for p in peaks):
            self.side = 'right'

    def _partner(self, mask, hist, res):
        """따라가던 선을 못 찾을 때 짝 흰선을 찾아, 간격만큼 옮긴 다항식과 따라가던 선의 시작 열을 돌려준다."""
        if self.track_u is None or self.side is None:
            return None, None
        sign = 1 if self.side == 'left' else -1          # 짝의 u 방향 (왼쪽 선이면 짝은 오른쪽 = u 증가)
        expect = self.track_u + sign * self._gap_px()
        half = int(self.search_half_cm * self.bev.ppc)
        w = hist.size
        lo, hi = max(0, expect - half), min(w, expect + half)
        if hi <= lo or hist[lo:hi].max() < self.min_pixels:
            return None, None
        u_p = lo + int(np.argmax(hist[lo:hi]))
        coef = self._slide(mask, u_p, res)
        if coef is None:
            return None, None
        coef = coef + np.array([0.0, 0.0, sign * self.line_gap_m])   # 짝(+y 방향이 왼쪽)에서 간격만큼 옮김
        return coef, u_p - sign * self._gap_px()

    def _lost(self, res):
        self.lost_count += 1
        if self.lost_count >= self.lost_reset_frames:
            # 추적 위치만 푼다. 어느 쪽 흰선인지(side)는 기억해 두고 다시 잡을 때 쓴다
            self.track_u, self.last_lateral, self.jump_count = None, None, 0
        return res

    def __call__(self, mask, target_line=0):
        res = LaneResult()
        # 차선 변경: 추적 위치를 흰선 간격만큼 옮겨 옆 흰선을 잡는다 (+ 좌측 = u 감소)
        if target_line != self.target:
            if self.track_u is not None:
                self.track_u -= int((target_line - self.target) * self.line_gap_m * 100 * self.bev.ppc)
            self.target = target_line
            self.last_lateral, self.jump_count, self.side = None, 0, None
        hist, peaks = self._peaks(mask)
        res.lines_seen = len(peaks)
        u0 = self._start(hist, peaks)
        coef = None if u0 is None else self._slide(mask, u0, res)
        if coef is None:
            coef, u0 = self._partner(mask, hist, res)
            if coef is None:
                return self._lost(res)
            res.via_partner = True
        la = self.lookahead_m
        lateral = float(np.polyval(coef, la))
        # 한 프레임에 너무 많이 옮겨졌으면 옆 선이나 잡음을 잡은 것: 버리고 직전 추적 위치를 유지한다.
        # 이어져도 흰선 간격의 절반 이상 옮겨진 값은 옆 흰선이므로 받아들이지 않는다
        if self.last_lateral is not None and abs(lateral - self.last_lateral) > self.max_jump_m:
            self.jump_count += 1
            far = abs(lateral - self.last_lateral) >= self.line_gap_m / 2
            if far or self.jump_count < self.jump_accept_frames:
                res.rejected = True
                return self._lost(res) if far else res
        self.jump_count = 0
        self.lost_count = 0
        self.track_u = u0
        if not res.via_partner:
            self._update_side(u0, peaks)
        self.last_lateral = lateral
        res.line = coef
        res.valid = True
        res.lateral_m = lateral
        res.heading_rad = float(np.arctan(2 * coef[0] * la + coef[1]))
        res.curvature = float(2 * coef[0])
        return res
