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
    delta_max: float = math.atan(0.257 / 0.72)   # 왼쪽 최대 조향 [rad]. 실차는 vehicle.yaml 값으로 덮음 (이 기본값은 시뮬용)
    delta_right: float = None                    # 오른쪽 최대 [rad, 양수]. None = delta_max 와 같음 (12-04 좌우 따로)
    Ld0: float = 0.40          # lookahead = Ld0 + kv * v, [Ld_min, Ld_max]
    steer_gain: float = 1.0    # 12-04 song3: 조향(PP + 미리 꺾기)에 곱함. 최대각에서 잘림
    ref_front: bool = False    # 12-04 song3: True = lookahead 거리를 앞축부터 잼 (목표점이 휠베이스만큼 더 앞). 조향각은 뒷축 기준 원호로 계산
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
    corner_lookahead: float = 0.0  # minimum lookahead at high curvature [m], zero disables
    # 12-10 yaml 로 뺀 코너 패치 고정값 (기본값 = 패치 원래 값, 동작 같음)
    corner_turn_k0: float = 0.45   # 이 곡률 [1/m] 부터 코너로 보고 lookahead 를 corner_lookahead 쪽으로 줄이기 시작
    corner_turn_span: float = 0.75 # k0 + span 에서 다 줄임 (클수록 천천히)
    corner_tight_k0: float = 0.45  # 이 곡률부터 '곡률대로 미리 꺾기'(nominal) 섞기 시작
    corner_tight_span: float = 0.65
    corner_nominal_gain: float = 1.0  # 미리 꺾기 세기 (0 = 안 섞음, 1 = 패치 원래)
    corner_block_k: float = 0.85   # 이 곡률 이상이면 반대 방향 조향을 0 으로 막음
    corner_lpf_tau: float = 0.06   # 코너에서 줄어드는 조향 필터 시정수 [s]


class PurePursuit:
    def __init__(self, p: PPParams = PPParams()):
        self.p = p
        self.hist = CmdHistory()
        self.delta_f = 0.0
        self.k_far = 0.0
        self.observed_k = 0.0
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
        k0, k1 = lp[2:]
        k_right = math.tan(p.delta_right or p.delta_max) / p.L
        k_left = math.tan(p.delta_max) / p.L

        def preview(s):
            k = k0 + k1 * min(max(s, 0.0), 1.3)
            if k0 * k < 0:
                return 0.0
            return float(np.clip(k, -k_right, k_left))

        k_peak = min(max(abs(k0), abs(preview(Ld + travel + p.ds_far))), max(k_right, k_left))
        k_turn = k0
        if p.corner_lookahead > 0 and self.observed_k * k0 > 0:
            if abs(self.observed_k) > abs(k0):
                k_turn = self.observed_k
            k_peak = min(max(k_peak, abs(k_turn)), max(k_right, k_left))
        turn = float(np.clip((k_peak - p.corner_turn_k0) / max(p.corner_turn_span, 1e-6), 0.0, 1.0))
        if p.corner_lookahead > 0:
            Ld += turn * (min(Ld, max(p.Ld_min, p.corner_lookahead)) - Ld)
        if p.ref_front:   # 앞축 (L, 0) 에서 Ld 떨어진 점. 원호는 뒷축 -> 그 점 (Pure Pursuit 기하 그대로)
            tx, ty = target_on(C - np.array([p.L, 0.0]), Ld) + np.array([p.L, 0.0])
            l_eff = math.hypot(tx, ty); s_tgt = Ld + p.L
        else:
            tx, ty = target_on(C, Ld)
            l_eff = Ld; s_tgt = Ld
        alpha = math.atan2(ty, tx)
        k_pp = 2 * math.sin(alpha) / l_eff
        delta = math.atan(p.L * k_pp)
        # (가) 곡률 '차이'만 미리 반영: lookahead 지점 곡률(k_near)과 그보다 ds_far 더 먼 곳 곡률(k_far)
        k_near = preview(s_tgt + travel)
        k_far_raw = preview(s_tgt + travel + p.ds_far)
        a = 1.0 if p.k_lpf_tau <= 0 or dt <= 0 else min(1.0, dt / p.k_lpf_tau)
        self.k_far += a * (k_far_raw - self.k_far)
        if self.k_far * k0 < 0:
            self.k_far = 0.0
        if p.ff_on:
            ff = p.ff_gain * (math.atan(p.L * self.k_far) - math.atan(p.L * k_near))
            if ff * self.k_far > 0:
                delta += ff
            if p.corner_lookahead > 0:
                # Blend nominal bicycle steering into PP when the target chord
                # still points outside a tight bend. Preserve stronger turn-in.
                tight = float(np.clip((abs(k_turn) - p.corner_tight_k0) / max(p.corner_tight_span, 1e-6), 0.0, 1.0)) * p.corner_nominal_gain
                nominal = math.atan(p.L * float(np.clip(k_turn, -k_right, k_left)))
                nominal /= max(p.steer_gain, 1e-6)  # nominal already is a wheel angle
                if delta * np.sign(k0) < abs(nominal):
                    delta += tight * (nominal - delta)
            if abs(k0) >= p.corner_block_k and delta * k0 < 0:
                delta = 0.0
        delta *= p.steer_gain
        a = 1.0 if p.lpf_tau <= 0 or dt <= 0 else min(1.0, dt / p.lpf_tau)
        if p.corner_lookahead > 0 and p.lpf_tau > 0 and dt > 0:
            tau = p.lpf_tau * (1.0 - turn) + min(p.corner_lpf_tau, p.lpf_tau) * turn
            a = -math.expm1(-dt / tau)
        self.delta_f += a * (delta - self.delta_f)
        if p.ff_on and abs(k0) >= p.corner_block_k and self.delta_f * k0 < 0:
            self.delta_f = 0.0
        d_cmd = max(-(p.delta_right or p.delta_max), min(p.delta_max, self.delta_f))
        self.hist.add(t_now, d_cmd)
        v_t = v_set
        if p.slow_on:
            v_t = min(v_set, max(p.v_min, math.sqrt(p.a_lat_max / max(k_peak, abs(self.k_far), 1e-3))))
        if self.v_cmd is None:
            self.v_cmd = v_t
        elif dt > 0:
            self.v_cmd += max(-p.decel * dt, min(p.accel * dt, v_t - self.v_cmd))
        return d_cmd, self.v_cmd, dict(Ld=Ld, tx=tx, ty=ty, k_pp=k_pp, k_far=self.k_far)


@dataclass
class StanleyParams:
    L: float = 0.257
    delta_max: float = math.atan(0.257 / 0.72)
    delta_right: float = None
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
        d_cmd = max(-(p.delta_right or p.delta_max), min(p.delta_max, self.delta_f))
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
        self.modifier = None   # 12-01: (lp, pts) -> 조향기에 넘길 lp (코너 길 B/F). None = 차로 가운데 그대로 (11-30 동작)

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
        lp_c = lp if self.modifier is None else self.modifier(lp, pts)
        if abs(lp[2]) >= 0.55 and lp_c[2] * lp[2] <= 0:
            lp_c = lp
        if isinstance(self.ctrl, PurePursuit):
            self.ctrl.observed_k = getattr(self.est, "observed_k", 0.0)
        d, v, info = self.ctrl.step(lp_c, t_img, t_now, v_meas, v_set)
        self.last = (d, v)
        info.update(mode=mode, lp=lp)   # lp = 차로 가운데 (debug·회피·주차가 씀). 조향기에는 lp_c
        return d, v, info
