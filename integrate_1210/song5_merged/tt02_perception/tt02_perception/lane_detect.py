"""BEV 흰선/노란선 마스크에서 흰선 하나를 골라 계속 따라간다. ROS/cv2 없이 numpy만 쓴다.

차는 두 흰선 사이 중앙이 아니라 흰선 하나 위를 달린다 (사용자, 2026-10-12).
트랙 단면은 왼쪽부터 노랑 -20cm- 흰 -30cm- 흰 -20cm- 노랑 (사용자, 2026-10-13).

어느 흰선이 내 선인지는 선 하나만 보고 정하지 않는다. 매 프레임 보이는 선 후보 전체(흰/노랑, 색 포함)를
트랙 단면 틀에 맞춰 트랙 중앙 위치를 구하고, 내 선(왼쪽 또는 오른쪽 흰선)은 그 중앙에서 정해진 거리에 있다.
- 간격이 다르다(흰-흰 30, 흰-노랑 20): 노란선이 하얗게 날아가 흰 마스크에 들어와도 간격으로 가려진다
- 색이 다르다: 노랑 후보가 흰 자리에 오면 크게 감점한다
- 순서가 고정이다: 노랑-흰-흰-노랑 밖의 배치는 틀에 맞지 않는다
틀이 애매하면(흰선 한 줄만 보임 등) 직전 위치 근처에서 내 선을 찾던 방식으로 돌아간다.
내 선을 놓쳐도 틀에서 다른 선(짝 흰선, 노란선)이 보이면 그 선을 따라가며 간격만큼 옮긴 값을 낸다.

좌표: BEV 픽셀 (u 열, v 행), 하단 중앙 = 차량 원점. 지면 m는 x 전방, y 좌측 (Bev.px_to_m).
"""
from dataclasses import dataclass, field

import numpy as np

# 트랙 중앙 기준 선 위치 (cm, + 좌측). 실제 값은 LaneDetector에서 간격 파라미터로 만든다
WHITE, YELLOW = 'W', 'Y'


@dataclass
class LaneResult:
    valid: bool = False
    lateral_m: float = 0.0       # 미리보기 지점에서 따라가는 흰선의 횡위치 (+ 좌측)
    heading_rad: float = 0.0
    curvature: float = 0.0
    lines_seen: int = 0          # 가까운 50 cm 안에서 보인 흰선 후보 개수 (참고용)
    line: object = None          # 따라가는 흰선 다항식 y(x) 계수 (m) 또는 None
    rejected: bool = False       # 직전보다 너무 많이 튀어서 버린 프레임
    via_partner: bool = False    # 내 선 대신 다른 선(짝 흰선/노란선)에서 간격만큼 옮겨 구한 값
    ref: str = ''                # 실제로 따라간 선: 'own' / 'W'(짝 흰선) / 'Y'(노란선)
    centre_u: object = None      # 틀로 맞춘 트랙 중앙 열 (px, 디버그용) 또는 None
    fit_margin: float = 0.0      # 틀 맞추기 1등과 2등 점수 차 (클수록 확실)
    fit_ok: bool = False         # 이번 프레임 틀 맞추기를 믿었는지
    own_line: int = 0            # 따라가는 흰선 +1 왼쪽, -1 오른쪽, 0 모름
    centre_lateral_m: float = 0.0   # 미리보기 지점의 트랙 중앙 횡위치 (own_line이 0이면 의미 없음)
    slots: list = field(default_factory=list)     # 디버그용 (u, 색, 내 선 여부)
    windows: list = field(default_factory=list)   # 디버그용 (u0, v0, u1, v1)
    points: list = field(default_factory=list)    # 디버그용 (u, v)


class LaneDetector:
    def __init__(self, bev, n_windows=10, win_half_cm=6.0, min_pixels=10, min_points=3,
                 lookahead_m=0.5, line_gap_cm=30.0, yellow_gap_cm=20.0, search_half_cm=12.0,
                 max_jump_cm=10.0, jump_accept_frames=5, lost_reset_frames=15,
                 fit_tol_cm=4.0, fit_min_margin=0.4, follow_line='auto'):
        self.bev = bev
        self.n_windows = n_windows
        self.win_half_cm = win_half_cm          # 윈도우 반폭. 선 간격(20, 30 cm)의 절반보다 충분히 작게
        self.min_pixels = min_pixels
        self.min_points = min_points
        self.lookahead_m = lookahead_m
        self.line_gap_m = line_gap_cm / 100.0
        self.search_half_cm = search_half_cm    # 시작점 탐색 반폭 (< 간격/2: 옆 선으로 안 넘어가게)
        self.max_jump_m = max_jump_cm / 100.0
        self.jump_accept_frames = jump_accept_frames   # 튄 값이 이만큼 이어지면 진짜 변화로 받아들인다
        self.lost_reset_frames = lost_reset_frames     # 이만큼 못 찾으면 추적 위치를 풀고 다시 잡는다
        self.fit_tol_cm = fit_tol_cm            # 후보가 틀의 선 자리에서 이 안에 있어야 맞은 것으로 본다
        self.fit_min_margin = fit_min_margin    # 1등이 2등보다 이만큼 높아야 틀을 믿는다
        # 트랙 단면 틀: 중앙 기준 선 위치(cm, + 좌측)와 색. 노랑-흰-흰-노랑
        hw = line_gap_cm / 2
        self.slot_y = np.array([hw + yellow_gap_cm, hw, -hw, -hw - yellow_gap_cm])
        self.slot_kind = [YELLOW, WHITE, WHITE, YELLOW]
        self.own = {'left': 1, 'right': 2}.get(follow_line)   # 내 선의 틀 자리 (1 왼쪽 흰선, 2 오른쪽 흰선, None 모름)
        self.track_u = None        # 내 선의 시작 열
        self.centre_u = None       # 트랙 중앙 열 (내 선 위치에서 역산하거나 틀에서 구함)
        self.last_coef = None
        self.target = 0
        self.last_lateral = None
        self.jump_count = 0
        self.lost_count = 0

    # 점수표: (후보 색, 자리 색) -> 맞았을 때 점수
    GAIN = {(WHITE, WHITE): 1.0, (YELLOW, YELLOW): 1.5,
            (YELLOW, WHITE): -2.0,     # 노란색으로 확실히 보인 선이 흰 자리에 오는 배치는 거의 틀림
            (WHITE, YELLOW): 0.3}      # 빛반사로 하얗게 날아간 노란선은 약하게만 인정
    UNMATCHED = 0.5                    # 틀 어느 자리에도 안 맞는 후보 (반사 덩어리 등) 감점
    PRIOR_PER_CM = 0.02                # 직전 중앙에서 1 cm 멀어질 때마다 감점

    @property
    def side(self):
        """디버그 표시용: 따라가는 흰선이 왼쪽/오른쪽 어느 쪽인지."""
        return {1: 'left', 2: 'right'}.get(self.own)

    X_REF = 0.35       # 후보 선 위치를 재는 전방 거리 (m)

    def _peaks(self, mask):
        """전방 50 cm 이내 열 합 히스토그램의 봉우리 열들 (전방 X_REF 지점의 선 위치).

        직전 프레임 선 모양대로 각 행을 옆으로 밀어 펴고 합친다. 기울어진 선이 히스토그램에서
        넓게 퍼지면(30도면 15 cm 넘게) 20 cm 간격 선끼리 섞이고 틀 맞추기 위치가 흔들리기 때문이다.
        """
        v_top = max(0, int(self.bev.cm_to_px(50.0, 0.0)[1]))
        band = mask[v_top:] > 0
        h_img, w = mask.shape
        x = (h_img - np.arange(v_top, h_img)) / self.bev.ppc / 100.0
        # 펴는 모양 후보: 직전 선 모양 + 직선 기울기 여러 개. 봉우리가 가장 뾰족한(sum hist^2 최대) 것을 쓴다.
        # 10-19: 선을 놓쳐 직전 모양이 없거나 틀렸을 때 차가 비스듬하면 선 하나가 8 cm 간격 봉우리 여러 개로 쪼개져
        # 틀 맞추기가 계속 실패했다 (1335 bag 18~25 s, 선이 보이는데 valid 0)
        shapes = [(a, np.tan(a) * (x - self.X_REF)) for a in np.radians(np.arange(-60, 61, 6))]
        if self.last_coef is not None:
            shapes.append((np.arctan(2 * self.last_coef[0] * self.X_REF + self.last_coef[1]),
                           np.polyval(self.last_coef, x) - np.polyval(self.last_coef, self.X_REF)))
        rows, cols0 = np.nonzero(band)                     # 선 픽셀만 옮겨 센다 (전체 band를 옮기면 느림)
        best = None
        for ang, dy in shapes:
            # 각 행에서 선이 X_REF 지점보다 옆으로 간 양(px)만큼 당겨 온다
            c = cols0 + np.round(dy * 100 * self.bev.ppc).astype(int)[rows]
            c = c[(c >= 0) & (c < w)]
            hist = np.bincount(c, minlength=w).astype(float)
            sharp = float((hist ** 2).sum())
            if best is None or sharp > best[0]:
                best = (sharp, hist, ang)
        hist = best[1]
        self.peak_angle = best[2]
        hist = np.convolve(hist, np.ones(5), mode='same')   # 기울어진 선은 한 열에 픽셀이 적어 옆 열과 합친다
        sep = max(1, int(self.fit_tol_cm * 2 * self.bev.ppc))   # 20 cm 간격 선도 따로 잡히게 좁게
        floor = max(self.min_pixels, 0.25 * hist.max()) if hist.size else self.min_pixels
        peaks = []
        cand = np.flatnonzero(hist >= floor)
        while cand.size:
            u = int(cand[np.argmax(hist[cand])])
            peaks.append(u)
            cand = cand[np.abs(cand - u) >= sep]
        return hist, peaks

    def _scale(self):
        """선이 기울면 BEV에서 가로로 잰 간격이 1/cos(기울기)만큼 넓어진다. 기울기는 흰선 봉우리를 편 각도."""
        h = self.white_angle
        return float(min(1.5, 1.0 / max(np.cos(h), 1e-3)))

    def _slot_u(self, centre_u, i, scale):
        return centre_u - self.slot_y[i] * self.bev.ppc * scale

    def _fit(self, peaks, ypeaks, w, scale):
        """후보 선들을 틀에 맞춰 (트랙 중앙 열, 1등-2등 점수 차)를 돌려준다. 후보가 없으면 None."""
        cands = [(u, WHITE) for u in peaks] + [(u, YELLOW) for u in ypeaks]
        if not cands:
            return None
        ppc = self.bev.ppc
        cu = np.arange(-w, 2 * w, dtype=float)                      # 트랙 중앙이 BEV 밖에 있어도 된다
        su = cu[:, None] - self.slot_y[None, :] * ppc * scale       # (N, 4) 각 배치의 선 자리
        tol = self.fit_tol_cm * ppc * scale
        score = np.zeros(cu.size)
        for u, kind in cands:
            d = np.abs(su - u)
            i = np.argmin(d, axis=1)
            dmin = d[np.arange(cu.size), i]
            gain = np.array([self.GAIN[(kind, self.slot_kind[k])] for k in range(4)])[i]
            score += np.where(dmin <= tol, gain * (1.0 - dmin / tol), -self.UNMATCHED)
        if self.centre_u is not None:
            score -= self.PRIOR_PER_CM * np.abs(cu - self.centre_u) / ppc
        b = int(np.argmax(score))
        if score[b] < 1.0:                                          # 제대로 맞은 선이 하나도 없다
            return None
        far = np.abs(cu - cu[b]) >= 10 * ppc                        # 2등은 1등과 다른 배치(10 cm 이상)에서
        second = score[far].max() if far.any() else -np.inf
        return float(cu[b]), float(score[b] - second)

    def _local(self, hist, seed):
        half = int(self.search_half_cm * self.bev.ppc)
        seed = int(round(seed))
        lo, hi = max(0, seed - half), min(hist.size, seed + half)
        if hi <= lo or hist[lo:hi].max() < self.min_pixels:
            return None
        return lo + int(np.argmax(hist[lo:hi]))

    def _start(self, hist, peaks, scale, fit_ok):
        if fit_ok and self.own is not None:
            return self._local(hist, self._slot_u(self.centre_u, self.own, scale))
        if self.track_u is not None:
            return self._local(hist, self.track_u)
        if not peaks:
            return None
        if self.own is not None and self.lost_count < 2 * self.lost_reset_frames:
            return None        # 어느 흰선이 내 선인지 아는데 틀이 애매하다: 잠시 틀이 맞길 기다린다
                               # (더 오래 못 찾으면 멈춰 서지 않게 차에 가까운 선으로 다시 잡는다)
        return min(peaks, key=lambda u: abs(u - hist.size // 2))   # 처음: 차량 중심에 가장 가까운 흰선

    def _slide(self, mask, u, res):
        h, w = mask.shape
        half = int(self.win_half_cm * self.bev.ppc)
        win_h = h // self.n_windows
        pts = []
        # u는 X_REF 지점의 열이다. 맨 아래 윈도우(차 앞)는 선 기울기만큼 옆에 있으므로 거기서 시작한다
        # (10-19: 비스듬한 선에서 첫 윈도우부터 선을 놓쳐 선이 보이는데 valid 0이던 원인)
        t = np.tan(getattr(self, 'white_angle', 0.0))
        u = int(round(u + t * (self.X_REF * 100 * self.bev.ppc - win_h / 2)))
        du = int(round(-t * win_h))              # 커브에서 윈도우가 선을 놓치지 않게 직전 이동량만큼 미리 옮긴다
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

    def _via_ref(self, mask, yellow, hist, yhist, res, scale):
        """내 선을 못 찾을 때 틀의 다른 선(가까운 순)을 따라가 간격만큼 옮긴 다항식과 내 선 시작 열을 돌려준다."""
        if self.own is None or self.centre_u is None:
            return None, None
        own_u = self._slot_u(self.centre_u, self.own, scale)
        for i in sorted(range(4), key=lambda k: abs(self.slot_y[k] - self.slot_y[self.own])):
            if i == self.own:
                continue
            kind = self.slot_kind[i]
            m, hi = (mask, hist) if kind == WHITE else (yellow, yhist)
            if m is None:
                continue
            u_r = self._local(hi, self._slot_u(self.centre_u, i, scale))
            if u_r is None:
                continue
            coef = self._slide(m, u_r, res)
            if coef is None:
                continue
            h = np.arctan(2 * coef[0] * self.X_REF + coef[1])
            dy = (self.slot_y[self.own] - self.slot_y[i]) / 100.0 / max(np.cos(h), 0.5)
            res.ref = kind
            return coef + np.array([0.0, 0.0, dy]), int(round(u_r + own_u - self._slot_u(self.centre_u, i, scale)))
        return None, None

    def _lost(self, res):
        self.lost_count += 1
        if self.lost_count >= self.lost_reset_frames:
            # 추적 위치만 푼다. 어느 흰선이 내 선인지(own)는 기억해 두고 다시 잡을 때 쓴다
            self.track_u, self.centre_u, self.last_coef = None, None, None
            self.last_lateral, self.jump_count = None, 0
        return res

    def __call__(self, mask, target_line=0, yellow=None):
        """mask: 흰선 마스크, yellow: 노란선 마스크(없으면 흰선과 간격만으로 맞춘다)."""
        res = LaneResult()
        # 차선 변경 (10-19): +1 왼쪽 흰선, -1 오른쪽 흰선으로 옮겨 탄다. 0은 요청 없음(지금 선 유지).
        # 따라가는 선은 바로 바꾸고, 부드럽게 옮겨 가는 건 controller가 트랙 중앙 기준으로 한다
        if target_line != self.target:
            self.target = target_line
            want = {1: 1, -1: 2}.get(target_line)
            if want is not None and self.own is not None and want != self.own:
                if self.track_u is not None:   # 틀이 애매한 프레임에서도 새 선 근처를 찾게 시작 열을 옮긴다
                    self.track_u += int((want - self.own) * self.line_gap_m * 100 * self.bev.ppc)
                self.own = want
                self.last_lateral, self.jump_count = None, 0
        hist, peaks = self._peaks(mask)
        self.white_angle = self.peak_angle
        yhist, ypeaks = self._peaks(yellow) if yellow is not None else (None, [])
        res.lines_seen = len(peaks)
        scale = self._scale()
        fit = self._fit(peaks, ypeaks, hist.size, scale)
        if fit is not None:
            res.fit_margin = fit[1]
        fit_ok = fit is not None and fit[1] >= self.fit_min_margin
        if fit_ok:
            self.centre_u = fit[0]
            if self.own is None:
                # 처음: 지금 따라가는 선(없으면 차량 중심)에 가까운 흰선 자리를 내 선으로 정한다
                ref = self.track_u if self.track_u is not None else hist.size / 2
                self.own = min((1, 2), key=lambda k: abs(self._slot_u(fit[0], k, scale) - ref))
        res.fit_ok = fit_ok
        u0 = self._start(hist, peaks, scale, fit_ok)
        coef = None if u0 is None else self._slide(mask, u0, res)
        res.ref = 'own'
        if coef is None:
            coef, u0 = self._via_ref(mask, yellow, hist, yhist, res, scale)
            if coef is None:
                res.ref = ''
                return self._lost(res)
            res.via_partner = True
        la = self.lookahead_m
        lateral = float(np.polyval(coef, la))
        # 한 프레임에 너무 많이 옮겨졌으면 옆 선이나 잡음을 잡은 것: 버리고 직전 추적 위치를 유지한다.
        # 흰선 간격의 절반 이상 옮겨진 값은 틀이 맞을 때만(틀이 이전 추적을 바로잡는 경우) 이어지면 받아들인다
        if self.last_lateral is not None and abs(lateral - self.last_lateral) > self.max_jump_m:
            self.jump_count += 1
            far = abs(lateral - self.last_lateral) >= self.line_gap_m / 2
            if (far and not fit_ok) or self.jump_count < self.jump_accept_frames:
                res.rejected = True
                return self._lost(res) if far and not fit_ok else res
        self.jump_count = 0
        self.lost_count = 0
        self.track_u = u0
        if self.own is not None:
            self.centre_u = u0 + self.slot_y[self.own] * self.bev.ppc * scale
        self.last_coef = coef
        self.last_lateral = lateral
        if self.centre_u is not None:
            res.centre_u = self.centre_u
            res.slots = [(self._slot_u(self.centre_u, k, scale), self.slot_kind[k], k == self.own) for k in range(4)]
        res.line = coef
        res.valid = True
        res.lateral_m = lateral
        res.heading_rad = float(np.arctan(2 * coef[0] * la + coef[1]))
        res.curvature = float(2 * coef[0])
        if self.own is not None:
            res.own_line = 1 if self.own == 1 else -1
            # 틀 자리 간격은 선에 수직으로 잰 값 -> 가로 거리로 바꿔 뺀다 (_via_ref와 같은 방식)
            res.centre_lateral_m = lateral - self.slot_y[self.own] / 100.0 / max(np.cos(res.heading_rad), 0.5)
        return res
