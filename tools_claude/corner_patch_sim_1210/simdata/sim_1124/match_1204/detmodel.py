"""sim 검출 모델 두 개 (같은 겉모양 detect(x, y, h, itr, dt) -> 차 기준 점 N x 2).
old : rl_1203 tt02_env._detect_emp 와 같은 상수 (노란 선만, B_v4 수동 141201 통계에서 손으로 정한 값). 비교용으로 다시 씀.
new : 차가 실제 받은 /lane/points(135732, v2 위치)에서 뽑은 분포를 그대로 씀 (detlib.npz, det_car.py fit 이 만듦)
      - 노랑 + 흰 점선 (fused 엔진은 두 클래스를 합침), 선별 놓침(마르코프, 구간별 비율·지속은 실측), 먼 끝 짧음(실측 표본)
      - 프레임 전체 회전·옆 밀림 AR(1) (평균·sd·lag1 은 실측 프레임 맞춤량), 점 잡음(맞춤 뒤 잔차 실측 표본)
      - 가짜 조각: 구간별 장면당 개수(포아송 평균 실측) x 실측 가짜 조각 모양 표본, 마스크 픽셀 밀도 가중 300점 솎음(노드와 같음)
하드코딩 보정값 없음: 숫자는 모두 detlib.npz 에서 읽는다."""
import math
import numpy as np
import mcommon as M


class Old:
    def __init__(self, cam, Pw, kind, side, tr, rng):
        self.cam, self.tr, self.rng = cam, tr, rng
        y = kind == 0
        self.P, self.lab = Pw[y], side[y]
        self.miss = {1: False, -1: False}; self.ar_th = 0.0; self.ar_y = 0.0

    def detect(self, x, y, h, itr, dtf):
        c = self.cam; rng = self.rng; tr = self.tr
        m = (np.abs(self.P[:, 0] - x) < 2.2) & (np.abs(self.P[:, 1] - y) < 2.2)
        Q = M.to_car(self.P[m], x, y, h); lb = self.lab[m]
        ok = c.visible(Q[:, 0], Q[:, 1]); Xr, Yr, lb = Q[ok, 0], Q[ok, 1], lb[ok]
        fork = (y < 1.9) and (1.5 < x < 8.75)
        if rng.random() < (0.037 if fork else 0.01):
            return np.zeros((0, 2))
        kap = float(np.mean(tr.k[itr:min(len(tr.k), itr + 40)])); corner = abs(kap) > 0.4
        keep = np.ones(len(Xr), bool)
        for sd in (1, -1):
            pm = (0.05 if (sd > 0) == (kap > 0) else 0.15) if corner else (0.10 if fork else 0.03)
            if self.miss[sd]:
                if rng.random() < dtf / 0.4: self.miss[sd] = False
            elif rng.random() < pm / (1 - pm) * dtf / 0.4:
                self.miss[sd] = True
            if self.miss[sd]: keep &= lb != sd
        if len(Xr):
            keep &= Xr <= Xr.max() - rng.exponential(0.12)
        keep &= rng.random(len(Xr)) < (0.75 if corner else 0.9)
        Xr, Yr = Xr[keep], Yr[keep]
        rho = 0.8 ** (dtf / 0.1)
        self.ar_th = rho * self.ar_th + math.sqrt(1 - rho * rho) * rng.normal(0, math.radians(1.5))
        self.ar_y = rho * self.ar_y + math.sqrt(1 - rho * rho) * rng.normal(0, 0.02)
        Xn = Xr + rng.normal(0, 0.018, len(Xr)); Yn = Yr + rng.normal(0, 0.012, len(Yr)) + rng.normal(0, 0.005)
        ca, sa = math.cos(self.ar_th), math.sin(self.ar_th); Xc = Xn - c.x_cam
        Xn = c.x_cam + ca * Xc - sa * Yn; Yn = sa * Xc + ca * Yn + self.ar_y
        pts = np.c_[Xn, Yn]
        for _ in range(rng.poisson(2.0 if corner else 0.9)):
            cx_, cy_ = rng.uniform(0.45, 1.55), rng.uniform(-0.55, 0.55)
            if not c.visible(np.array([cx_]), np.array([cy_]))[0]: continue
            a = rng.uniform(0, math.pi); ln = rng.uniform(0.05, 0.2); n = int(rng.integers(6, 15)); u = rng.uniform(-ln / 2, ln / 2, n)
            pts = np.r_[pts, np.c_[cx_ + u * math.cos(a) + rng.normal(0, 0.01, n), cy_ + u * math.sin(a) + rng.normal(0, 0.01, n)]]
        return pts


def pix_weight(cam, X, Y):
    """바닥 1 cm 격자 점 하나가 덮는 영상 픽셀 수 (상대값): fx*fy*h / z^3 [계산: 평면 투영 야코비안]"""
    Xc = X - cam.x_cam; z = Xc * math.cos(cam.p) + cam.h * math.sin(cam.p)
    return cam.K[0, 0] * cam.K[1, 1] * cam.h / np.maximum(z, 0.05) ** 3


class New:
    def __init__(self, cam, Pw, kind, side, tr, rng, lib=None, k=None):
        self.cam, self.tr, self.rng = cam, tr, rng
        self.L = dict(np.load(M.HERE / "out" / "detlib.npz", allow_pickle=True)) if lib is None else lib
        # 배율 k: 실측 지표와 sim 지표가 맞도록 calib_det.py 가 반복 맞춤 (detk.json). 기본 1
        import json
        f = M.HERE / "out" / "detk.json"
        self.k = k if k is not None else (json.load(open(f)) if f.exists() else {})
        self.P, self.kind, self.side = Pw, kind, side
        self.miss = {}; self.ar = np.zeros(3)                     # 선 id -> 놓침 상태, AR (th, x, y)

    def _z(self, x, y, itr):
        kap = float(np.mean(self.tr.k[itr:min(len(self.tr.k), itr + 40)]))
        return ("C" if abs(kap) > 0.4 else "S"), kap

    def detect(self, x, y, h, itr, dtf):
        c, rng, L = self.cam, self.rng, self.L
        z, kap = self._z(x, y, itr)
        m = (np.abs(self.P[:, 0] - x) < 2.2) & (np.abs(self.P[:, 1] - y) < 2.2)
        Q = M.to_car(self.P[m], x, y, h); sd = self.side[m]; kd = self.kind[m]
        ok = c.visible(Q[:, 0], Q[:, 1]); Q, sd, kd = Q[ok], sd[ok], kd[ok]
        # 선 단위 놓침: 왼/오 차선선은 구간별 실측 놓침 비율·지속, 다른 선(옆 차로 노랑, 흰 점선)은 실측 남김 비율
        keep = np.ones(len(Q), bool)
        for lid in (1, -1):
            pm = min(0.9, float(L[f"pmiss_{z}"]) * self.k.get(f"miss_{z}", 1.0)); dur = float(L["miss_dur"])
            st = self.miss.get(lid, False)
            if st:
                if rng.random() < dtf / dur: st = False
            elif pm > 0 and rng.random() < pm / (1 - pm) * dtf / dur:
                st = True
            self.miss[lid] = st
            if st: keep &= sd != lid
        oth = sd == 0
        # 다른 선은 선 조각 단위로 남김 (장면마다 한 번 뽑음)
        if rng.random() >= min(1.0, float(L[f"keep_wht_{z}"]) * self.k.get(f"wht_{z}", 1.0)): keep &= ~(oth & (kd == 1))
        if rng.random() >= min(1.0, float(L[f"keep_oth_{z}"]) * self.k.get(f"oth_{z}", 1.0)): keep &= ~(oth & (kd == 0))
        Q, sd = Q[keep], sd[keep]
        # 먼 끝 짧음 (실측 표본, 선마다). 음수만 자름 (양수 = 정답보다 멀리 = 잡음 몫)
        for lid in (1, -1, 0):
            mm = sd == lid
            if mm.any():
                s_ = float(rng.choice(L[f"short_{z}"])); xm = Q[mm, 0].max() + min(s_, 0.0)
                drop = mm & (Q[:, 0] > xm); Q, sd = Q[~drop], sd[~drop]
        # 점 잡음: 맞춤 뒤 잔차 실측 표본을 선 법선(차 기준 옆) 방향으로, 부호 무작위
        if len(Q):
            # 실측 잔차의 꼬리는 점마다 따로가 아니라 조각째 움직임(가짜 조각 수가 실측보다 3배 되는 원인) -> 점 잡음은
            # 잔차 중앙값에서 구한 정규 sd(1.4826 x 중앙 |잔차|)만, 꼬리는 프레임 흔들림이 맡음
            sg_p = 1.4826 * float(np.median(L[f"res_{z}"])) * self.k.get(f"res_{z}", 1.0)
            r = rng.normal(0, sg_p, len(Q))
            Q = Q + np.c_[np.zeros(len(Q)), r]
        # 프레임 전체 AR(1): 평균·sd·lag1 실측
        rho = float(L["ar_rho"]) ** (dtf / float(L["ar_dt"]))
        if getattr(self, "V3", False) and len(Q):
            Q = self._warp(Q, rho, z)
        # 평균은 0: 코너 실측 맞춤량 평균(회전 -4.5°)은 맞춤 미끄러짐/위치 heading 몫으로 보고 안 씀 [추정, 미맞춤 오차 1.0 cm 가 근거]
        # v2: 직선은 실측 평균 밀림(옆 +2 cm 등, 카메라 기하 계통 오차로 봄)을 넣고, 코너는 0 (맞춤 미끄러짐 몫이 커서)
        mu = L["ar_mu_S"] if (z == "S" and not getattr(self, "V3", False)) else np.zeros(3); sg = L[f"ar_sd_{z}"] * self.k.get(f"ar_{z}", 1.0)
        self.ar = mu + rho * (self.ar - mu) + np.sqrt(1 - rho * rho) * rng.normal(0, 1, 3) * sg
        th, ax, ay = self.ar
        if len(Q):    # 실측 맞춤은 정답 = R(th)·검출 + t  ->  검출 = R(-th)·(정답 - t)
            ca, sa = math.cos(th), math.sin(th); Qs = Q - [ax, ay]
            Q = np.c_[ca * Qs[:, 0] + sa * Qs[:, 1], -sa * Qs[:, 0] + ca * Qs[:, 1]]
        # 가짜 조각 (실측 모양 표본, 솎은 뒤 점 그대로) + 선 점은 남은 자리만큼 픽셀 밀도 가중 솎음
        # (노드 max_points 300: 마스크 픽셀을 행 순서로 고르게 솎음 -> 가까운 곳 점이 많음)
        lib = L[f"fp_{z}"]; F = [lib[int(rng.integers(len(lib)))] for _ in range(rng.poisson(float(L[f"fp_rate_{z}"]) * self.k.get(f"fp_{z}", 1.0)))] if len(lib) else []
        F = np.vstack(F) if F else np.zeros((0, 2))
        nl = max(0, 300 - len(F))
        if len(Q) > nl:
            w = pix_weight(c, Q[:, 0], Q[:, 1])
            Q = Q[rng.choice(len(Q), nl, replace=False, p=w / w.sum())]
        Q = np.r_[Q, F]
        return Q


class New3(New):
    """3차: 카메라 pitch·roll 흔들림(AR(1), 장면마다)으로 정답 점을 실제 투영식으로 옮김 -> 먼 곳일수록 크게 휘는 오차.
    정답 점 -> (진짜 pitch) 픽셀 -> roll 만큼 영상 회전 -> (pitch + dp) 로 바닥 역투영 (lane_points_node.ground 와 같은 식).
    직선 평균 옆 밀림은 뺌(2차 닫힌 루프에서 직선 이탈을 만든 것 확인, 위치 몫으로 봄). sd 기준 1°에 배율 pitch_{S,C} 를 calib 로 맞춤."""
    V3 = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.pr = np.zeros(2)
        if "k" not in kw or kw.get("k") is None:
            import json
            f = M.HERE / "out" / "detk3.json"
            self.k = json.load(open(f)) if f.exists() else {}

    def _warp(self, Q, rho, z):
        c = self.cam; sd = math.radians(1.0) * self.k.get(f"pitch_{z}", 1.0)
        self.pr = rho * self.pr + math.sqrt(1 - rho * rho) * self.rng.normal(0, sd, 2)
        dp, dr = self.pr
        fx, fy, cx, cy = c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]
        u, v, ok = c.project(Q[:, 0], Q[:, 1])
        du, dv = u - cx, v - cy; cr, sr = math.cos(dr), math.sin(dr)
        u2 = cx + cr * du - sr * dv; v2 = cy + sr * du + cr * dv
        p = c.p + dp; xo = (u2 - cx) / fx; yo = (v2 - cy) / fy
        fwd = math.cos(p) - yo * math.sin(p); down = math.sin(p) + yo * math.cos(p)
        ok &= down > 1e-3
        t = c.h / np.where(ok, down, 1.0)
        return np.c_[c.x_cam + t * fwd, -t * xo][ok]


def make(name, cam, Pw, kind, side, tr, rng, k=None):
    if name == "old": return Old(cam, Pw, kind, side, tr, rng)
    if name == "new3": return New3(cam, Pw, kind, side, tr, rng, k=k)
    return New(cam, Pw, kind, side, tr, rng, k=k)
