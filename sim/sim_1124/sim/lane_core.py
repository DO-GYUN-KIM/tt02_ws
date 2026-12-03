"""차선 추종 핵심 로직 (ROS 없이 순수 파이썬/numpy). 시뮬레이터와 ROS 2 노드가 같은 코드를 쓴다.

좌표: 차 기준, 원점 = 뒷축 가운데, x 앞, y 왼쪽 [m]. 조향각 delta > 0 = 왼쪽.
입력: 카메라 BEV에서 나온 노란 선 점들 (N x 2, 뒷축 기준). 방식 A(고전 마스크)든 B(YOLO 분할)든
      마스크 -> BEV 점으로 바꾸면 같은 입력이 된다.
출력: 조향각 명령, 속도 명령.

차선 모델 (v2): 차선 가운데를 "호 길이 s에 따라 방향이 변하는 곡선"으로 둔다.
    가운데 곡선: 시작점 (0, e0), 방향 psi(s) = psi0 + k0 s + k1 s^2 / 2   (s: 0 ~ 2.4 m)
    왼쪽 선 = 가운데 + 법선 방향으로 +w/2, 오른쪽 선 = -w/2
  y = f(x) 꼴(2차식)은 90° 코너에서 곡선이 세로로 서면 표현이 깨진다 (첫 시험에서 코너마다 실패).
  호 길이 모델은 코너에서도 깨지지 않고, 한쪽 선만 보여도 법선 방향으로 정확히 w/2를 옮긴다.

구성
  LaneModel     : 위 곡선 (점 샘플, 이동 변환, 곡률)
  LaneEstimator : 예측 곡선 주변 게이트로 점을 왼/오 선에 배정 -> 두 선을 한꺼번에 맞춤(가우스-뉴턴)
  CmdHistory / predict_motion : 내 조향 명령 기록으로 지연 동안 움직임 예측
  PurePursuit   : 뒷축 pure pursuit + 지연 보상 + 조향 LPF + (가) 먼 곳 곡률로 미리 꺾기·감속
  Stanley       : 비교용 (1차 프로젝트 설정과 비슷: 앞축 횡오차 + 곡률 피드포워드, 지연 보상 없음)
  LaneFollower  : 위를 한 번에 (영상 한 장 -> 조향·속도)
"""
from dataclasses import dataclass
import math
import numpy as np

S_GRID = np.linspace(0.0, 2.4, 49)   # 5 cm 간격


# ---------------------------------------------------------------- 차선 곡선
class LaneModel:
    """params = [e0, psi0, k0, k1]"""

    def __init__(self, params=(0.0, 0.0, 0.0, 0.0)):
        self.p = np.array(params, float)

    @staticmethod
    def samples(p, s=S_GRID):
        e0, psi0, k0, k1 = p
        psi = psi0 + k0 * s + 0.5 * k1 * s * s
        ds = np.diff(s)
        pm = 0.5 * (psi[1:] + psi[:-1])
        x = np.r_[0.0, np.cumsum(np.cos(pm) * ds)]
        y = e0 + np.r_[0.0, np.cumsum(np.sin(pm) * ds)]
        return np.c_[x, y], psi

    def pts(self):
        return self.samples(self.p)[0]

    def curvature(self, s):
        return self.p[2] + self.p[3] * s


def signed_dist(P, C, psi):
    """점 P(N,2)에서 폴리라인 C(M,2)까지 부호 거리 (왼쪽 +). 끝 너머는 접선 연장."""
    A = C[:-1]; B = C[1:]; AB = B - A; L2 = (AB ** 2).sum(1)
    AP = P[:, None, :] - A[None, :, :]
    t = (AP * AB[None]).sum(2) / L2[None]
    t_cl = np.clip(t, 0, 1)
    # 첫/끝 구간은 연장 허용
    t_cl[:, 0] = np.minimum(t[:, 0], 1); t_cl[:, -1] = np.maximum(t[:, -1], 0)
    Q = A[None] + t_cl[..., None] * AB[None]
    d2 = ((P[:, None, :] - Q) ** 2).sum(2)
    j = np.argmin(d2, 1)
    i = np.arange(len(P))
    ab = AB[j]; ap = P - A[j]
    cross = ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]
    return np.sign(cross) * np.sqrt(d2[i, j]), j + t_cl[i, j]


def fit_to_points(p0, P, side, w, iters=6, prior=None, prior_w=None):
    """가우스-뉴턴. side: +1(왼쪽 선 점) / -1(오른쪽) / 0(가운데 점). prior: 이전 값으로 당기는 약한 정규화."""
    p = np.array(p0, float)
    eps = np.array([1e-4, 1e-4, 1e-3, 1e-3])
    for _ in range(iters):
        def res(q):
            C, psi = LaneModel.samples(q)
            d, _ = signed_dist(P, C, psi)
            r = d - side * w / 2
            if prior is not None:
                r = np.r_[r, prior_w * (q - prior)]
            return r
        r0 = res(p)
        J = np.stack([(res(p + e) - r0) / e[k] for k, e in enumerate(np.diag(eps))], 1)
        try:
            dp = np.linalg.lstsq(J, -r0, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        dp = np.clip(dp, [-0.1, -0.3, -1.0, -2.0], [0.1, 0.3, 1.0, 2.0])
        p = p + dp
        if np.abs(dp).max() < 1e-4:
            break
    return p


def transform_model(p, dx, dy, dyaw):
    """차가 (dx,dy,dyaw) 움직인 뒤 새 차 기준으로 곡선 다시 맞춤"""
    C, _ = LaneModel.samples(p, np.linspace(0, 2.4, 25))
    C = C - [dx, dy]
    cs, sn = math.cos(dyaw), math.sin(dyaw)
    C = C @ np.array([[cs, -sn], [sn, cs]])          # 회전 -dyaw
    # 앞쪽(x>=0) 부분만 쓰고, 시작점을 x=0에 맞춤
    keep = C[:, 0] >= -0.3
    C = C[keep] if keep.sum() >= 4 else C
    q0 = np.array([np.interp(0.0, C[:, 0], C[:, 1]) if C[0, 0] <= 0 <= C[-1, 0] else C[0, 1],
                   math.atan2(C[1, 1] - C[0, 1], C[1, 0] - C[0, 0]) if len(C) > 1 else p[1], p[2], p[3]])
    return fit_to_points(q0, C, np.zeros(len(C)), 0.0, iters=3)


# ---------------------------------------------------------------- 차선 추정
@dataclass
class LaneParams:
    lane_width: float = 0.52        # 선 중심 사이 [도면 측정 0.52; 주최 500 mm는 선 안쪽 사이]
    gate: float = 0.12              # 예상 선 위치 ±gate 안의 점만 그 선으로 봄
    gate_lost: float = 0.20
    min_pts: int = 8                # 한쪽 선으로 인정할 최소 점 수
    min_span: float = 0.15          # 그 점들의 길이 범위
    ema: float = 0.6                # 새 맞춤값 반영 비율 (1 = 평활 없음)
    hold_s: float = 1.0             # 선을 다 놓쳐도 이 시간 동안은 이전 추정을 odom으로 옮겨 씀
    prior_w: tuple = (0.5, 0.5, 0.3, 1.0)   # 이전 추정으로 당기는 약한 무게 (점이 적을 때 튐 방지). k1은 0 쪽으로
    multi_hyp: bool = False                 # 놓쳤을 때 '곡률 0' 가설도 시험
    w_split: float = 0.62                   # 두 선 폭이 이보다 넓으면 갈림길로 봄
    k_abs_max: float = 3.0                  # 곡률 상한 [1/m]


class LaneEstimator:
    def __init__(self, p: LaneParams = LaneParams()):
        self.p = p
        self.m = LaneModel()
        self.w = p.lane_width
        self.t_last = None
        self.lost = False
        self.mode = "init"
        self.n_used = 0
        self.prefer = None        # 'L' / 'R' / None : 갈림길에서 따라갈 쪽 (임무 노드가 설정)
        self.prefer_force = False # True면 폭과 상관없이 그쪽 선만

    def propagate(self, dx, dy, dyaw):
        self.m.p = transform_model(self.m.p, dx, dy, dyaw)

    def update(self, pts, t):
        p = self.p
        gate = p.gate_lost if (self.lost or self.mode == "init") else p.gate
        mode = None
        if pts is not None and len(pts) >= p.min_pts:
            # 가설 여러 개(이전 곡선 / 곡률 변화 0 / 곧은 길) 중 게이트에 점이 가장 많이 드는 것으로 시작.
            # 코너를 빠져나올 때 이전 곡선이 계속 휘어 있다고 믿어 직선 선을 버리는 문제를 막는다.
            e0, psi0, k0, k1 = self.m.p
            best = None
            hyps = [self.m.p] + ([np.array([e0, psi0, k0, 0.0]), np.array([e0, psi0, 0.0, 0.0])] if p.multi_hyp else [])
            for hyp in hyps:
                C, psi = LaneModel.samples(hyp)
                d, sidx = signed_dist(pts, C, psi)
                ok = (np.abs(np.abs(d) - self.w / 2) < gate) & (sidx > 0.5) & (sidx < len(C) - 1.5)
                # 이전 곡선에 점이 충분히 들면 다른 가설은 보지 않음 (선 좌우가 뒤바뀌는 것 방지)
                if best is not None and best[0] >= 2 * p.min_pts:
                    break
                if best is None or ok.sum() > best[0] + 3:
                    best = (ok.sum(), hyp, d, sidx, ok)
            _, hyp, d, sidx, ok = best
            self.m.p = np.array(hyp, float)
            side = np.where(d > 0, 1.0, -1.0)
            nL = int((ok & (side > 0)).sum()); nR = int((ok & (side < 0)).sum())
            spanL = np.ptp(sidx[ok & (side > 0)]) * 0.05 if nL else 0.0
            spanR = np.ptp(sidx[ok & (side < 0)]) * 0.05 if nR else 0.0
            useL = nL >= p.min_pts and spanL >= p.min_span
            useR = nR >= p.min_pts and spanR >= p.min_span
            # 갈림길: 두 선 사이가 w_split보다 넓어지면 prefer 쪽 선만 따라감 (A/B 선택은 상위 임무 노드가 정함)
            if useL and useR and self.prefer in ("L", "R"):
                wL = np.median(d[ok & (side > 0)]); wR = -np.median(d[ok & (side < 0)])
                if wL + wR > p.w_split or self.prefer_force:
                    if self.prefer == "L": useR = False
                    else: useL = False
            if useL or useR:
                sel = ok & (((side > 0) & useL) | ((side < 0) & useR))
                P = pts[sel]; sd = side[sel]
                pr = self.m.p.copy(); pr[3] = 0.0
                newp = fit_to_points(self.m.p, P, sd, self.w, prior=pr, prior_w=np.array(p.prior_w))
                # 다듬기: 맞춘 곡선에서 4 cm 넘게 떨어진 점 빼고 한 번 더
                C2, psi2 = LaneModel.samples(newp)
                d2, _ = signed_dist(P, C2, psi2)
                k = np.abs(d2 - sd * self.w / 2) < 0.04
                if k.sum() >= p.min_pts:
                    newp = fit_to_points(newp, P[k], sd[k], self.w, iters=3, prior=pr, prior_w=np.array(p.prior_w))
                    P, sd = P[k], sd[k]
                # 두 선 다 보이면 폭도 갱신 (코너에서 넓어지는 폭은 상한으로 덜 반영)
                if useL and useR and (sd > 0).any() and (sd < 0).any():
                    C3, psi3 = LaneModel.samples(newp)
                    d3, _ = signed_dist(P, C3, psi3)
                    wl = np.median(d3[sd > 0]); wr = -np.median(d3[sd < 0])
                    self.w = 0.9 * self.w + 0.1 * float(np.clip(wl + wr, 0.46, 0.60))
                    mode = "both"
                else:
                    mode = ("left_only" if (sd > 0).all() else "right_only" if (sd < 0).all() else "both")
                newp[2] = np.clip(newp[2], -p.k_abs_max, p.k_abs_max); newp[3] = np.clip(newp[3], -3.0, 3.0)
                first = self.t_last is None
                self.m.p = newp if first else p.ema * newp + (1 - p.ema) * self.m.p
                self.n_used = len(P)
        if mode is not None:
            self.mode = mode; self.t_last = t; self.lost = False
        else:
            if self.t_last is None or t - self.t_last > p.hold_s:
                self.lost = True; self.mode = "lost"
            else:
                self.mode = "hold"
        return self.m.p.copy(), self.mode


# ---------------------------------------------------------------- 지연 보상
class CmdHistory:
    def __init__(self, horizon=1.0):
        self.t, self.d = [], []
        self.horizon = horizon

    def add(self, t, delta):
        self.t.append(t); self.d.append(delta)
        while self.t and self.t[0] < t - self.horizon:
            self.t.pop(0); self.d.pop(0)

    def at(self, t):
        d = 0.0
        for ti, di in zip(self.t, self.d):
            if ti <= t:
                d = di
            else:
                break
        return d


def predict_motion(hist: CmdHistory, t0, t1, v, L, tau_act, dt=0.01):
    """t0~t1 동안 차가 움직일 양 (뒷축, t0 차 기준). 바퀴에 걸린 조향 = tau_act 전에 보낸 명령."""
    x = y = th = 0.0
    t = t0
    while t < t1 - 1e-9:
        h = min(dt, t1 - t)
        d = hist.at(t - tau_act)
        x += v * math.cos(th) * h; y += v * math.sin(th) * h; th += v * math.tan(d) / L * h
        t += h
    return x, y, th


def move_points(C, dx, dy, dyaw):
    C = C - [dx, dy]
    cs, sn = math.cos(dyaw), math.sin(dyaw)
    return C @ np.array([[cs, -sn], [sn, cs]])


def target_on(C, d):
    """폴리라인에서 원점으로부터 직선거리 d인 첫 점 (끝 너머는 접선 연장)"""
    r = np.hypot(C[:, 0], C[:, 1])
    idx = np.nonzero((r[:-1] < d) & (r[1:] >= d))[0]
    if len(idx):
        i = idx[0]
        f = (d - r[i]) / max(r[i + 1] - r[i], 1e-9)
        return C[i] + f * (C[i + 1] - C[i])
    x0 = C[-1]; u = C[-1] - C[-2]; u = u / np.linalg.norm(u)
    b = x0 @ u; cc = x0 @ x0 - d * d
    t = -b + math.sqrt(max(b * b - cc, 0.0))
    return x0 + t * u


# ---------------------------------------------------------------- 조향
@dataclass
class PPParams:
    L: float = 0.257
    delta_max: float = math.atan(0.257 / 0.72)   # 최소 회전반경 0.72 m(뒷축) -> 약 19.6° [추정]
    Ld0: float = 0.40          # lookahead = Ld0 + kv * v, [Ld_min, Ld_max]
    kv: float = 0.30
    Ld_min: float = 0.45
    Ld_max: float = 1.10
    delay_comp: bool = True
    tau_cam: float = 0.10      # 영상 촬영 -> 결과 [가정, 파라미터]
    tau_act: float = 0.05      # 명령 -> 바퀴 [미측정, 파라미터]
    lpf_tau: float = 0.06      # 조향 1차 저역통과 시상수 [s] (0 = 끔)
    # (가) 먼 곳 곡률로 미리 꺾기·감속
    ff_on: bool = False
    ff_gain: float = 0.5
    ds_far: float = 0.5        # "먼 곳" = lookahead보다 이만큼 더 먼 곡선 위 지점 [m]
    k_lpf_tau: float = 0.10
    slow_on: bool = False
    a_lat_max: float = 1.2     # 곡률 감속: v <= sqrt(a_lat / |kappa_far|)
    v_min: float = 0.35
    decel: float = 1.5
    accel: float = 0.8


class PurePursuit:
    def __init__(self, p: PPParams = PPParams()):
        self.p = p
        self.hist = CmdHistory()
        self.delta_f = 0.0
        self.k_far = 0.0
        self.v_cmd = None
        self.t_prev = None

    def step(self, lp, t_img, t_now, v_meas, v_set):
        p = self.p
        dt = 0.0 if self.t_prev is None else t_now - self.t_prev
        self.t_prev = t_now
        C, _ = LaneModel.samples(lp)
        travel = 0.0
        if p.delay_comp:
            dx, dy, dth = predict_motion(self.hist, t_img, t_now + p.tau_act, v_meas, p.L, p.tau_act)
            C = move_points(C, dx, dy, dth)
            travel = math.hypot(dx, dy)
        v_use = max(v_meas, 0.1)
        Ld = min(max(p.Ld0 + p.kv * v_use, p.Ld_min), p.Ld_max)
        tx, ty = target_on(C, Ld)
        alpha = math.atan2(ty, tx)
        k_pp = 2 * math.sin(alpha) / Ld
        delta = math.atan(p.L * k_pp)
        # (가) 곡률 '차이'만 미리 반영: lookahead 지점 곡률(k_near)과 그보다 ds_far 더 먼 곳 곡률(k_far)
        k_near = lp[2] + lp[3] * (Ld + travel)
        k_far_raw = lp[2] + lp[3] * min(Ld + travel + p.ds_far, 2.0)
        a = 1.0 if p.k_lpf_tau <= 0 or dt <= 0 else min(1.0, dt / p.k_lpf_tau)
        self.k_far += a * (k_far_raw - self.k_far)
        if p.ff_on:
            delta += p.ff_gain * (math.atan(p.L * self.k_far) - math.atan(p.L * k_near))
        a = 1.0 if p.lpf_tau <= 0 or dt <= 0 else min(1.0, dt / p.lpf_tau)
        self.delta_f += a * (delta - self.delta_f)
        d_cmd = max(-p.delta_max, min(p.delta_max, self.delta_f))
        self.hist.add(t_now, d_cmd)
        v_t = v_set
        if p.slow_on:
            v_t = min(v_set, max(p.v_min, math.sqrt(p.a_lat_max / max(abs(self.k_far), 1e-3))))
        if self.v_cmd is None:
            self.v_cmd = v_t
        elif dt > 0:
            self.v_cmd += max(-p.decel * dt, min(p.accel * dt, v_t - self.v_cmd))
        return d_cmd, self.v_cmd, dict(Ld=Ld, tx=tx, ty=ty, k_pp=k_pp, k_far=self.k_far)


@dataclass
class StanleyParams:
    L: float = 0.257
    delta_max: float = math.atan(0.257 / 0.72)
    k: float = 1.0
    v_soft: float = 0.3
    k_curv_ff: float = 0.3      # tt02.yaml stanley_k_curv_ff 0.3과 같은 생각
    s_ff: float = 0.8
    lpf_tau: float = 0.0


class Stanley:
    def __init__(self, p: StanleyParams = StanleyParams()):
        self.p = p
        self.hist = CmdHistory()
        self.delta_f = 0.0
        self.t_prev = None

    def step(self, lp, t_img, t_now, v_meas, v_set):
        p = self.p
        dt = 0.0 if self.t_prev is None else t_now - self.t_prev
        self.t_prev = t_now
        C, psi = LaneModel.samples(lp)
        d, sidx = signed_dist(np.array([[p.L, 0.0]]), C, psi)
        e = -float(d[0])                                  # 앞축이 곡선 오른쪽에 있으면 e>0 (왼쪽으로 꺾어야)
        j = int(min(max(sidx[0], 0), len(psi) - 1))
        hd = float(psi[j])
        delta = hd + math.atan2(p.k * e, p.v_soft + max(v_meas, 0.0))
        delta += p.k_curv_ff * math.atan(p.L * (lp[2] + lp[3] * p.s_ff))
        a = 1.0 if p.lpf_tau <= 0 or dt <= 0 else min(1.0, dt / p.lpf_tau)
        self.delta_f += a * (delta - self.delta_f)
        d_cmd = max(-p.delta_max, min(p.delta_max, self.delta_f))
        self.hist.add(t_now, d_cmd)
        return d_cmd, v_set, dict(e=e, psi=hd)


# ---------------------------------------------------------------- 한 묶음 (시뮬레이터·ROS 노드 공통 진입점)
class LaneFollower:
    """영상 한 장 -> (조향, 속도). 영상 사이 움직임은 내 명령 기록 + 속도로 추정해 차선 추정을 옮긴다."""

    def __init__(self, ctrl, lane_params: LaneParams = LaneParams(), tau_act=0.05):
        self.est = LaneEstimator(lane_params)
        self.ctrl = ctrl
        self.tau_act = tau_act
        self.t_img_prev = None
        self.last = (0.0, 0.0)
        self.modifier = None

    def on_frame(self, pts, t_img, t_now, v_meas, v_set):
        L = self.ctrl.p.L
        if self.t_img_prev is not None and t_img > self.t_img_prev:
            dx, dy, dth = predict_motion(self.ctrl.hist, self.t_img_prev, t_img, v_meas, L, self.tau_act)
            self.est.propagate(dx, dy, dth)
        self.t_img_prev = t_img
        lp, mode = self.est.update(pts, t_img)
        if self.est.lost:
            d = self.last[0]
            self.ctrl.hist.add(t_now, d)
            self.last = (d, 0.0)
            return d, 0.0, dict(mode=mode, lp=lp)
        v_cap = None
        if self.modifier is not None:          # 장애물 피하기 등: 차선 곡선을 옆으로 옮기고 속도 상한
            lp, v_cap = self.modifier(lp, t_now)
        d, v, info = self.ctrl.step(lp, t_img, t_now, v_meas, v_set)
        if v_cap is not None:
            v = min(v, v_cap)
        self.last = (d, v)
        info.update(mode=mode, lp=lp)
        return d, v, info


# ---------------------------------------------------------------- 장애물 피하기 (간단판)
@dataclass
class AvoidParams:
    lane_step: float = 0.52        # 옆 차로까지 거리 (도면 차로 중심 간격)
    s_min: float = 0.10            # 차선 곡선 위에서 이 거리부터
    s_look: float = 2.0            # 이 거리까지 앞을 봄 [m] (라이다 전방)
    half_block: float = 0.24       # 목표 차로 가운데에서 이 거리 안에 점이 있으면 막힘 (차 반폭 0.09 + 상자 여유)
    min_pts: int = 3
    offsets: tuple = (0.0, 0.52, -0.52)   # 후보 (0 = 원래 차로, + = 왼쪽)
    rate: float = 1.0              # 옮기는 속도 [m/s 옆방향]
    hold_s: float = 0.6            # 다른 차로로 옮긴 뒤 최소 유지 시간
    slow_v: float = 0.5            # 앞이 다 막히면 이 속도로 (모두 막히면 정지)
    trigger_s: float = 1.3         # 지금 차로 앞 장애물이 이 거리 안이면 차로 바꾸기 검토
    stop_s: float = 0.35           # 이 거리 안에 막히면 정지
    transit_s: float = 0.55         # 이 거리 안 옆 장애물이 있으면 그쪽으로 가로지르지 않음
    min_extent: float = 0.20       # 이 크기 이상 묶음만 장애물 (콘 ~0.1 m, 상자 ~0.3 m)
    min_yellow: int = 6            # 이만큼 노란 점이 사이에 있으면 그쪽은 차로가 아님


class ObstacleAvoider:
    """라이다 점(뒷축 기준) + 차선 곡선 -> 차선 가운데를 옆으로 몇 m 옮길지(offset)와 속도 상한.
    옆 차로가 실제로 있는지는 모름(지도 없음). 아래 세 차로 구간처럼 옆 차로가 있는 곳에서만 쓰는 것을 전제로 함."""

    def __init__(self, p: AvoidParams = AvoidParams()):
        self.p = p; self.target = 0.0; self.offset = 0.0; self.t_switch = -9.0; self.t_prev = None
        self.blocked = {}

    def step(self, lidar_pts, lp, t, yellow=None):
        p = self.p
        dt = 0.0 if self.t_prev is None else t - self.t_prev; self.t_prev = t
        v_cap = None
        # 노란 실선(차로 바깥 경계)을 넘어가는 후보는 뺌: 카메라 노란 점이 '지금 목표 차로 ~ 후보 차로' 사이에 있으면 금지
        allowed = list(p.offsets)
        if yellow is not None and len(yellow):
            Cy, psy = LaneModel.samples(lp)
            dy_, sy_ = signed_dist(yellow, Cy, psy); sy_ = sy_ * (S_GRID[1] - S_GRID[0])
            near = (sy_ > 0.3) & (sy_ < 1.6)
            for o in p.offsets:
                lo_, hi_ = sorted((self.target, o))
                if o != self.target and (near & (dy_ > lo_ + 0.08) & (dy_ < hi_ - 0.08)).sum() >= p.min_yellow:
                    allowed.remove(o)
        self.allowed = allowed
        if lidar_pts is not None and len(lidar_pts):
            # 콘처럼 작은 묶음은 피할 대상이 아님 (콘 구간은 콘 따라가기 몫). 묶음 크기로만 가름
            cc, ext = cluster_points(lidar_pts, 0.05)
            big = cc[ext >= p.min_extent] if len(cc) else cc
            if len(big):
                kd = np.min(np.hypot(lidar_pts[:, None, 0] - big[None, :, 0], lidar_pts[:, None, 1] - big[None, :, 1]), 1) < 0.25
                lidar_pts = lidar_pts[kd]
            else:
                lidar_pts = lidar_pts[:0]
        if lidar_pts is not None and len(lidar_pts):
            C, psi = LaneModel.samples(lp)
            d, sidx = signed_dist(lidar_pts, C, psi)
            s = sidx * (S_GRID[1] - S_GRID[0])
            ahead = (s > p.s_min) & (s < p.s_look)
            blk = {}
            for off in p.offsets:
                cand = off
                m = ahead & (np.abs(d - cand) < p.half_block)
                blk[off] = (m.sum() >= p.min_pts, float(s[m].min()) if m.any() else 9.9)
            self.blocked = blk

            # 옮겨 가는 길(지금 위치 ~ 후보) 옆 가까이에 장애물이 있으면 그 후보는 안 됨 (상자 옆을 가로지르지 않게)
            def transit_ok(o):
                if o == self.target: return True
                lo_, hi_ = sorted((self.offset, o))
                m = (s > -0.2) & (s < p.transit_s) & (d > lo_ - p.half_block) & (d < hi_ + p.half_block)
                return m.sum() < p.min_pts
            # 차로마다 "앞이 비어 있는 거리" (첫 장애물까지). 지금 차로가 trigger_s 안에서 막히면 가장 멀리 빈 차로로.
            free_s = {o: blk[o][1] for o in p.offsets}
            cur = free_s[self.target]
            if cur < p.trigger_s and t - self.t_switch > 0.2:
                cands = [o for o in allowed if transit_ok(o)]
                best = max(cands or [self.target], key=lambda o: (free_s[o], -abs(o - self.target)))
                if best != self.target and free_s[best] > cur + 0.3:
                    self.target = best; self.t_switch = t
                # 갈 수 있는 차로가 하나도 없을 때만 정지 (옆으로 옮기려면 앞으로 움직여야 하므로)
                v_cap = 0.0 if max(free_s[o] for o in (cands or [self.target])) < p.stop_s else p.slow_v
            elif self.target != 0.0 and t - self.t_switch > p.hold_s and free_s[0.0] > p.s_look - 0.1 and transit_ok(0.0):
                self.target = 0.0; self.t_switch = t       # 원래 차로가 멀리까지 비면 돌아감
        elif self.target != 0.0 and t - self.t_switch > self.p.hold_s:
            self.target = 0.0; self.t_switch = t           # 아무것도 안 보이면 원래 차로로
        # 옆으로 옮기는 속도 제한
        if dt > 0:
            self.offset += max(-p.rate * dt, min(p.rate * dt, self.target - self.offset))
        out = np.array(lp, float)
        if abs(self.offset) > 1e-3:
            # 곡선 각 점을 법선 방향으로 offset만큼 옮긴 뒤 다시 맞춤 (코너 출구처럼 방향이 틀어진 곳에서도 옆 거리가 맞게)
            Cq, psq = LaneModel.samples(out)
            Cq = Cq + self.offset * np.c_[-np.sin(psq), np.cos(psq)]
            out = fit_to_points(out + np.array([self.offset / max(math.cos(out[1]), 0.3), 0, 0, 0]), Cq, np.zeros(len(Cq)), 0.0, iters=3)
        return out, v_cap


# ---------------------------------------------------------------- 라바콘 따라가기
@dataclass
class ConeParams:
    grid: float = 0.05             # 라이다 점 묶음 격자
    max_extent: float = 0.18       # 이보다 큰 묶음은 콘이 아님 (상자·벽·사람)
    x_min: float = 0.05; x_max: float = 1.8; y_max: float = 0.9
    n_enter: int = 2               # 좌우 각각 이만큼 보이면 콘 모드 시작
    enter_x: float = 1.3           # 그 콘들이 이 거리 안
    exit_s: float = 0.4            # 한쪽이라도 콘이 이 시간 넘게 없으면 차선 모드로
    w_init: float = 0.75           # 두 콘 줄 사이 초기값 (11-24 bag에서 약 0.75 m [계산])
    w_rng: tuple = (0.45, 1.10)


def cluster_points(P, grid=0.05):
    """점 -> 격자 연결 묶음 (중심, 크기). scipy 없이."""
    if len(P) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    ij = np.floor(P / grid).astype(int)
    keys = {}
    for k, (i, j) in enumerate(map(tuple, ij)):
        keys.setdefault((i, j), []).append(k)
    seen = set(); cents = []; ext = []
    for c in keys:
        if c in seen: continue
        stack = [c]; seen.add(c); idx = []
        while stack:
            a = stack.pop(); idx += keys[a]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    b = (a[0] + di, a[1] + dj)
                    if b in keys and b not in seen:
                        seen.add(b); stack.append(b)
        q = P[idx]; cents.append(q.mean(0)); ext.append(float(np.max(np.ptp(q, axis=0))))
    return np.array(cents), np.array(ext)


class ConeFollower:
    """라이다로 좌우 콘 줄을 찾아 그 가운데를 차선 곡선(LaneModel 형식)으로 내놓음. 진입·이탈은 '좌우 동시에 콘'이라는 증거로만."""

    def __init__(self, p: ConeParams = ConeParams()):
        self.p = p; self.active = False; self.m = np.zeros(4); self.w = p.w_init; self.t_seen = -9.0; self.cones = np.zeros((0, 2))

    def update(self, lidar_pts, lp_lane, t):
        p = self.p
        C, ext = cluster_points(lidar_pts, p.grid) if lidar_pts is not None else (np.zeros((0, 2)), np.zeros(0))
        ok = (ext <= p.max_extent) & (C[:, 0] > p.x_min) & (C[:, 0] < p.x_max) & (np.abs(C[:, 1]) < p.y_max) if len(C) else np.zeros(0, bool)
        C = C[ok]; self.cones = C
        ref = self.m if self.active else np.array(lp_lane, float)
        if len(C):
            Cm, psi = LaneModel.samples(ref)
            d, _ = signed_dist(C, Cm, psi)
            L = C[d > 0]; R = C[d < 0]
        else:
            L = R = np.zeros((0, 2)); d = np.zeros(0)
        nL = int((L[:, 0] < p.enter_x).sum()) if len(L) else 0
        nR = int((R[:, 0] < p.enter_x).sum()) if len(R) else 0
        both = len(L) >= 1 and len(R) >= 1
        if not self.active and nL >= p.n_enter and nR >= p.n_enter:
            self.active = True; self.m = np.array(lp_lane, float); ref = self.m
        if self.active:
            if both:
                self.t_seen = t
                side = np.where(d > 0, 1.0, -1.0)
                wl = np.median(d[d > 0]); wr = -np.median(d[d < 0])
                self.w = float(np.clip(0.7 * self.w + 0.3 * (wl + wr), *p.w_rng))
                self.m = fit_to_points(ref, C, side, self.w, iters=4, prior=np.r_[ref[:3], 0.0], prior_w=np.array([0.3, 0.3, 0.5, 2.0]))
            if t - self.t_seen > p.exit_s:
                self.active = False
        return self.active, self.m.copy()
