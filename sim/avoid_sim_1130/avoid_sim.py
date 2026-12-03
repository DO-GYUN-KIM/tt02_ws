"""3차선 장애물 회피 플래너 비교 시뮬레이터 (2026-11-30) [시뮬레이션, 상대 비교용]

좌표: s = 도로 진행 방향 거리 [m], d = 왼쪽(+) 옆 위치 [m]. 가운데 차선 d = 0.
차선 가운데 d = -0.52 / 0 / +0.52 (대회 도면 선 중심 간격 0.52 m), 바깥 노란 실선 d = ±0.78.
차 기준점 = 뒷축 가운데.

플래너
  E  : 격자 경로 탐색(동적계획). 옆 5칸 × 앞 0.3 m 간격 점을 곡률 제한을 지키는 곡선으로 잇고 구간 끝까지 최소 비용 경로.
  C  : Frenet 후보 궤적. 지금 상태에서 '옆이동1 → 유지 → 옆이동2 → 가운데 복귀' 후보 수백 개 중 최소 비용.
  A  : 1차 프로젝트 방식. 내 차선 앞이 막히면 옆 차선으로 정해진 길이(1.2 m) 차선 변경, 비면 가운데 복귀.
세 플래너 모두 같은 비용 함수(E, C), 같은 속도 계획, 같은 뒷축 pure pursuit, 0.1 s마다 다시 계획.
"""
import math, time
import numpy as np
from scipy.ndimage import distance_transform_edt

# ---------------- 차·트랙 상수 ----------------
WB = 0.257                      # 휠베이스 [CAD]
R_MIN = 0.74                    # 최소 회전반경(뒷축) [bag 분석 0.71~0.77]
DELTA_MAX = math.atan(WB / R_MIN)
BODY = (-0.053, 0.3225, 0.1045)  # 뒷범퍼, 앞범퍼(뒷축 기준), 반폭 [CAD]
LANES = (-0.52, 0.0, 0.52)
YELLOW = 0.78
X_LIDAR = 0.283                 # 뒷축 앞 [CAD]
S_START, S_GOAL, S_FINISH = -2.0, 5.1, 6.0   # 출발, 가운데 복귀 완료 지점, 끝 [가정]
BOX = 0.30                      # 상자 한 변 [추정]

# 계획용 차체 근사: 원 3개(뒷축 기준 앞 0.03/0.135/0.24 m, 반경 0.13) -> 길이 -0.10~0.37, 폭 ±0.13
CIRC_OFF = np.array([0.03, 0.135, 0.24]); CIRC_R = 0.13
KAPPA_LIM = 0.85 / R_MIN         # 계획 곡률 한계 = 최소 반경의 85 % 여유 [가정]
D_LIM = YELLOW - CIRC_R - 0.0    # 원 중심이 이 안이면 차체가 노란 선 안
A_LAT = 1.5                      # 횡가속 한계 [가정, m/s^2]
A_DEC, A_ACC = 1.5, 1.0          # 감속·가속 한계 [가정]

# ---------------- 격자(거리장) ----------------
GS0, GS1, GD0, GD1, RES = -2.0, 8.0, -1.1, 1.1, 0.02
NS, ND = int(round((GS1 - GS0) / RES)) + 1, int(round((GD1 - GD0) / RES)) + 1


class Memory:
    """LiDAR 점을 추정 위치 기준 세계 좌표 격자에 누적(한 번 본 상자는 기억)."""

    def __init__(self):
        self.occ = np.zeros((NS, ND), bool); self.edt = None; self.dirty = True

    def add(self, P):
        if len(P) == 0:
            return
        i = np.round((P[:, 0] - GS0) / RES).astype(int); j = np.round((P[:, 1] - GD0) / RES).astype(int)
        ok = (i >= 0) & (i < NS) & (j >= 0) & (j < ND)
        self.occ[i[ok], j[ok]] = True; self.dirty = True

    def field(self):
        if self.dirty:
            self.edt = distance_transform_edt(~self.occ) * RES if self.occ.any() else np.full((NS, ND), 9.0)
            self.dirty = False
        return self.edt


def lookup(edt, S, D):
    i = np.clip(np.round((S - GS0) / RES).astype(int), 0, NS - 1); j = np.clip(np.round((D - GD0) / RES).astype(int), 0, ND - 1)
    return edt[i, j]


def path_clear(edt, S, D, dD):
    """경로 점마다 차체 원 3개의 장애물 여유(최소값) [m]"""
    psi = np.arctan(dD); c, s_ = np.cos(psi)[..., None], np.sin(psi)[..., None]
    CS = S[..., None] + CIRC_OFF * c; CD = D[..., None] + CIRC_OFF * s_
    return (lookup(edt, CS, CD) - CIRC_R).min(-1)


# ---------------- 비용 ----------------
W = dict(t=1.0, c=0.6, d=0.4, cons=1.5, k=0.02)
M_HARD = 0.02     # 계획상 차체 원과 장애물 최소 여유 [가정]
DIAG = {}
SOFT = False      # True = 길이 없을 때: 충돌을 '금지'가 아니라 '큰 벌점'으로 바꿔 가장 덜 부딪히는 길로 진행
W_COLL = 2000.0


def seg_cost(S, D, dD, ddD, edt, vmax, Dprev=None):
    """구간 비용(합산 가능). 불가능하면 inf. 배열 마지막 축 = 샘플."""
    ds = np.gradient(S, axis=-1) if S.shape[-1] > 1 else np.full_like(S, 0.05)
    k = np.abs(ddD) / (1 + dD ** 2) ** 1.5
    clr = path_clear(edt, S, D, dD)
    bad = (k.max(-1) > KAPPA_LIM) | (np.abs(D).max(-1) > D_LIM)
    if not SOFT:
        bad = bad | (clr.min(-1) < M_HARD)
    vlim = np.minimum(vmax, np.sqrt(A_LAT / np.maximum(k, 1e-6)))
    J = (W["t"] * ds / vlim + W["c"] * ds * np.exp(-(clr - M_HARD) / 0.05) + W["d"] * ds * D ** 2 + W["k"] * ds * k ** 2).sum(-1)
    if SOFT:
        J = J + W_COLL * (ds * np.maximum(M_HARD - clr, 0)).sum(-1)
    if Dprev is not None:
        J = J + W["cons"] * (ds * (D - Dprev) ** 2).sum(-1)
    return np.where(bad, np.inf, J)


def hermite(s0, d0, p0, s1, d1, n):
    """(s0,d0,기울기 p0) -> (s1,d1,기울기 0) 3차 곡선. 배열 브로드캐스트."""
    L = s1 - s0; t = np.linspace(0, 1, n)
    L_, d0_, d1_, p0_ = [np.asarray(a, float)[..., None] for a in (L, d0, d1, p0)]
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2
    g00 = 6 * t ** 2 - 6 * t; g10 = 3 * t ** 2 - 4 * t + 1; g01 = -6 * t ** 2 + 6 * t
    q00 = 12 * t - 6; q10 = 6 * t - 4; q01 = -12 * t + 6
    S = np.asarray(s0, float)[..., None] + L_ * t
    D = h00 * d0_ + h10 * L_ * p0_ + h01 * d1_
    dD = (g00 * d0_ + g10 * L_ * p0_ + g01 * d1_) / L_
    ddD = (q00 * d0_ + q10 * L_ * p0_ + q01 * d1_) / L_ ** 2
    return S, D, dD, ddD


def dense(knots_s, knots_d, s_from, s_to, slope0=0.0, step=0.05):
    """노드 열 (s,d, 노드 기울기 0, 첫 구간만 slope0) -> 촘촘한 경로"""
    Ss, Ds = [], []
    for a in range(len(knots_s) - 1):
        n = max(int((knots_s[a + 1] - knots_s[a]) / step) + 1, 2)
        S, D, _, _ = hermite(knots_s[a], knots_d[a], slope0 if a == 0 else 0.0, knots_s[a + 1], knots_d[a + 1], n)
        Ss.append(S[:-1]); Ds.append(D[:-1])
    Ss.append(np.arange(knots_s[-1], s_to + 2.0, step)); Ds.append(np.full(len(Ss[-1]), knots_d[-1]))
    return np.concatenate(Ss), np.concatenate(Ds)


def prev_on(prev, S):
    if prev is None:
        return None
    return np.interp(S, prev[0], prev[1], left=prev[1][0], right=prev[1][-1])


# ---------------- 플래너 E: 격자 동적계획 ----------------
DSET = np.linspace(-0.52, 0.52, 9)
DS_ST = 0.3


def plan_E(state, edt, vmax, prev, dset=DSET, ds_st=DS_ST, max_span=2.1):
    s0, d0, p0 = state
    if s0 > S_GOAL - 0.4:
        return dense([s0, max(s0 + 0.9, S_GOAL)], [d0, 0.0], s0, S_FINISH, p0)
    k0 = math.floor(s0 / ds_st) + 1
    st = np.arange(k0 * ds_st, S_GOAL + 1e-6, ds_st)
    if st[-1] < S_GOAL - 1e-6:
        st = np.append(st, S_GOAL)
    st = st[st > s0 + 0.25]
    nS, nD = len(st), len(dset)
    INF = np.inf; cost = np.full((nS, nD), INF); par = np.full((nS, nD, 2), -1, int)
    # 시작 -> 첫 노드들
    for i in range(nS):
        if st[i] - s0 > max_span:
            break
        n = max(int((st[i] - s0) / 0.05) + 1, 3)
        S, D, dD, ddD = hermite(np.full(nD, s0), np.full(nD, d0), np.full(nD, p0), np.full(nD, st[i]), dset, n)
        J = seg_cost(S, D, dD, ddD, edt, vmax, prev_on(prev, S))
        better = J < cost[i]; cost[i, better] = J[better]; par[i, better] = (-1, -1)
    # 노드 -> 노드
    for i in range(nS):
        for a in range(nD):
            if not np.isfinite(cost[i, a]):
                continue
            for j in range(i + 1, nS):
                L = st[j] - st[i]
                if L > max_span + 1e-6:
                    break
                tg = [a] if j == i + 1 else []
                tg += [b for b in range(nD) if b != a]
                tg = np.array(tg)
                n = max(int(L / 0.05) + 1, 3)
                S, D, dD, ddD = hermite(np.full(len(tg), st[i]), np.full(len(tg), dset[a]), 0.0, np.full(len(tg), st[j]), dset[tg], n)
                J = cost[i, a] + seg_cost(S, D, dD, ddD, edt, vmax, prev_on(prev, S))
                for b, jv in zip(tg, J):
                    if jv < cost[j, b]:
                        cost[j, b] = jv; par[j, b] = (i, a)
    gb = int(np.argmin(np.abs(dset)))
    if not np.isfinite(cost[-1, gb]):
        return None
    ks, kd = [], []; i, a = nS - 1, gb
    while i >= 0:
        ks.append(st[i]); kd.append(dset[a]); i, a = par[i, a]
    ks = [s0] + ks[::-1]; kd = [d0] + kd[::-1]
    return dense(ks, kd, s0, S_FINISH, p0)


# ---------------- 플래너 C: Frenet 후보 궤적 ----------------
C_L = (1.0, 1.5, 2.0); C_H = (0.0, 0.5, 1.0); C_LR = (1.0, 1.5)


def _sstep(S, a, b, da, db):
    """a~b 구간에서 da -> db (기울기 0 시작·끝 3차 곡선). 값, 1차, 2차 미분"""
    L = np.maximum(b - a, 1e-6); t = np.clip((S - a) / L, 0, 1); inside = (S > a) & (S < b)
    dd = db - da
    D = da + dd * (3 * t ** 2 - 2 * t ** 3)
    d1 = np.where(inside, dd * (6 * t - 6 * t ** 2) / L, 0.0)
    d2 = np.where(inside, dd * (6 - 12 * t) / L ** 2, 0.0)
    return D, d1, d2


def _cands(s0):
    P = []
    for d1 in DSET:
        for L1 in C_L:
            for H in C_H:
                for d2 in DSET:
                    for L2 in (C_L if d2 != d1 else (0.0,)):
                        for LR in (C_LR if d2 != 0 else (0.0,)):
                            a = s0 + L1; b = a + H; c = b + L2; r0 = S_GOAL - LR
                            if d2 != 0 and r0 < c - 1e-6:
                                continue
                            if d2 == 0 and c > S_GOAL + 1e-6:
                                continue
                            P.append((d1, a, b, d2, c, r0 if d2 != 0 else S_GOAL))
    if S_GOAL - s0 > 0.3:
        P.append((0.0, S_GOAL, S_GOAL, 0.0, S_GOAL, S_GOAL))   # 바로 가운데로
    return np.array(P)


def build_C(s0, d0, p0, P, Sg):
    d1, a, b, d2, c, r0 = [P[:, i:i + 1] for i in range(6)]
    # 구간1: 현재 상태 -> (a, d1) Hermite (시작 기울기 p0)
    L = np.maximum(a - s0, 1e-6); t = np.clip((Sg - s0) / L, 0, 1); in1 = Sg < a
    h00 = 2 * t ** 3 - 3 * t ** 2 + 1; h10 = t ** 3 - 2 * t ** 2 + t; h01 = -2 * t ** 3 + 3 * t ** 2
    g00 = 6 * t ** 2 - 6 * t; g10 = 3 * t ** 2 - 4 * t + 1; g01 = -6 * t ** 2 + 6 * t
    q00 = 12 * t - 6; q10 = 6 * t - 4; q01 = -12 * t + 6
    D1 = h00 * d0 + h10 * L * p0 + h01 * d1; dD1 = (g00 * d0 + g10 * L * p0 + g01 * d1) / L; ddD1 = (q00 * d0 + q10 * L * p0 + q01 * d1) / L ** 2
    D2, dD2, ddD2 = _sstep(Sg, b, c, d1, d2)
    D3, dD3, ddD3 = _sstep(Sg, r0, np.maximum(S_GOAL, r0 + 1e-6), d2, 0.0)
    after_c = Sg >= c
    D = np.where(in1, D1, np.where(after_c, D3, D2))
    dD = np.where(in1, dD1, np.where(after_c, dD3, dD2))
    ddD = np.where(in1, ddD1, np.where(after_c, ddD3, ddD2))
    return D, dD, ddD


def plan_C(state, edt, vmax, prev):
    s0, d0, p0 = state
    if s0 > S_GOAL - 0.4:
        return dense([s0, max(s0 + 0.9, S_GOAL)], [d0, 0.0], s0, S_FINISH, p0)
    P = _cands(s0)
    Sg = np.arange(s0, S_GOAL + 1e-9, 0.05)
    D, dD, ddD = build_C(s0, d0, p0, P, Sg)
    J = seg_cost(np.broadcast_to(Sg, D.shape), D, dD, ddD, edt, vmax, prev_on(prev, Sg))
    n = int(np.argmin(J))
    if not np.isfinite(J[n]):
        return None
    S = np.arange(s0, S_FINISH + 2.0, 0.05)
    Dn, _, _ = build_C(s0, d0, p0, P[n:n + 1], np.minimum(S, S_GOAL))
    return S, Dn[0]


# ---------------- 플래너 A: 1차 방식 차선 변경 ----------------
class PlannerA:
    TRIG, L_CH, FREE_AHEAD = 1.5, 1.2, 2.0

    def __init__(self, fallback="proceed"):
        self.T = 0.0; self.path = None; self.fallback = fallback

    def blocked(self, occ_pts, lane, s_from, s_to):
        if len(occ_pts) == 0:
            return False
        m = (np.abs(occ_pts[:, 1] - lane) < 0.26 - 0.02) & (occ_pts[:, 0] > s_from) & (occ_pts[:, 0] < s_to)
        return bool(m.any())

    def first_obs(self, occ_pts, lane, s_from):
        if len(occ_pts) == 0:
            return 99.0
        m = (np.abs(occ_pts[:, 1] - lane) < 0.24) & (occ_pts[:, 0] > s_from)
        return occ_pts[m, 0].min() if m.any() else 99.0

    def __call__(self, state, mem, vmax, prev):
        s0, d0, p0 = state
        P = np.argwhere(mem.occ) * RES + (GS0, GD0)
        front = s0 + BODY[1]
        newT = self.T
        if s0 > S_GOAL - self.L_CH:
            newT = 0.0
        elif self.blocked(P, self.T, s0 - 0.1, front + self.TRIG):
            opts = [l for l in LANES if abs(l - self.T) < 0.6 and l != self.T and not self.blocked(P, l, s0 - 0.15, front + 0.5)]
            if not opts:   # 옆 차선도 막힘: '가장 늦게 부딪히는' 차선으로 진행(평가 규칙상 정지 = 실패)
                if self.fallback == "stop":
                    return None
                opts = [l for l in LANES if abs(l - self.T) < 0.6]
            newT = max(opts, key=lambda l: (self.first_obs(P, l, s0 - 0.15), -abs(l)))
        elif self.T != 0.0:
            # 가운데 차선이 차 옆부터 앞 2 m까지 비면 복귀
            if not self.blocked(P, 0.0, s0 - 0.3, front + self.FREE_AHEAD):
                newT = 0.0
        if newT != self.T or self.path is None:
            self.T = newT
            self.path = dense([s0, s0 + self.L_CH], [d0, self.T], s0, S_FINISH, p0)
        return self.path


# ---------------- 속도 계획 ----------------
def speed_profile(S, D, vmax):
    dD = np.gradient(D, S); ddD = np.gradient(dD, S)
    k = np.abs(ddD) / (1 + dD ** 2) ** 1.5
    v = np.minimum(vmax, np.sqrt(A_LAT / np.maximum(k, 1e-6)))
    ds = np.diff(S)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * A_DEC * ds[i]))
    return v


# ---------------- 장애물·LiDAR ----------------
class World:
    def __init__(self, boxes):
        self.B = np.array(boxes, float).reshape(-1, 2)

    def ray(self, o, ang, rmax=12.0):
        dx, dy = np.cos(ang), np.sin(ang); best = np.full(len(ang), rmax); h = BOX / 2
        for cx, cy in self.B:
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (cx - h - o[0]) / dx; t2 = (cx + h - o[0]) / dx; t3 = (cy - h - o[1]) / dy; t4 = (cy + h - o[1]) / dy
                tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4)); tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < best)
            best = np.where(hit, tmin, best)
        return best

    def lidar_world(self, pose_true, pose_est, rng):
        x, y, th = pose_true
        o = np.array([x + X_LIDAR * math.cos(th), y + X_LIDAR * math.sin(th)])
        a = np.linspace(-math.pi, math.pi, 720, endpoint=False)
        r = self.ray(o, a + th); ok = r < 11.9
        r = r[ok] + rng.normal(0, 0.01, ok.sum()); a = a[ok]
        lx, ly = X_LIDAR + r * np.cos(a), r * np.sin(a)          # 차 기준 점
        xe, ye, te = pose_est
        return np.c_[xe + lx * math.cos(te) - ly * math.sin(te), ye + lx * math.sin(te) + ly * math.cos(te)]

    def all_points(self):
        """오라클: 상자 테두리 전부"""
        h = BOX / 2; t = np.linspace(-h, h, 16); P = []
        for cx, cy in self.B:
            P += [np.c_[cx + t, np.full(16, cy - h)], np.c_[cx + t, np.full(16, cy + h)], np.c_[np.full(16, cx - h), cy + t], np.c_[np.full(16, cx + h), cy + t]]
        return np.vstack(P) if P else np.zeros((0, 2))

    def clearance(self, pose):
        x, y, th = pose; cs, sn = math.cos(th), math.sin(th); h = BOX / 2
        u = np.linspace(BODY[0], BODY[1], 12); v = np.linspace(-BODY[2], BODY[2], 6)
        U, V = np.meshgrid(u, v); e = (U == u[0]) | (U == u[-1]) | (V == v[0]) | (V == v[-1])
        lx, ly = U[e], V[e]; PX = x + lx * cs - ly * sn; PY = y + lx * sn + ly * cs
        best = 9.0
        for cx, cy in self.B:
            ax_, ay_ = np.abs(PX - cx) - h, np.abs(PY - cy) - h
            dd = np.hypot(np.maximum(ax_, 0), np.maximum(ay_, 0)); dd = np.where((ax_ < 0) & (ay_ < 0), -0.01, dd)
            best = min(best, float(dd.min()))
            for qx, qy in ((cx - h, cy - h), (cx + h, cy - h), (cx - h, cy + h), (cx + h, cy + h)):
                a_ = (qx - x) * cs + (qy - y) * sn; b_ = -(qx - x) * sn + (qy - y) * cs
                if BODY[0] < a_ < BODY[1] and abs(b_) < BODY[2]:
                    best = min(best, -0.01)
        line = YELLOW - np.abs(PY).max()
        return best, line


# ---------------- 한 번 주행 ----------------
def run(boxes, planner="E", vmax=0.6, oracle=False, seed=0, record=False, fallback="proceed"):
    """fallback: 'proceed' = 길 없으면 충돌 벌점 경로로 계속(평가 기준 11-30: 충돌 -5점, 정지·미완주 = 실패), 'stop' = 정지"""
    global SOFT
    rng = np.random.default_rng(seed)
    world = World(boxes); mem = Memory()
    if oracle:
        mem.add(world.all_points())
    x, y, th, v, dl = S_START, 0.0, 0.0, vmax, 0.0
    dt, delay_n = 0.01, (max(1, int(round(DIAG.get('delay_s', 0.08) / 0.01))) if DIAG.get('delay', True) else 1)                  # 조향 지연 0.08 s [1차 시뮬 값]
    buf = [0.0] * delay_n
    e_s = rng.normal(0, 0.02) * DIAG.get('noise', 1)              # 엔코더 거리 배율 오차 [가정 2 %]
    nd, nth = 0.0, 0.0                     # 카메라 옆 위치·방향 잡음(천천히 변함) [가정]
    pA = PlannerA(fallback) if planner == "A" else None
    path, prev = None, None; t = 0.0; stop_t = 0.0
    out = dict(planner=planner, vmax=vmax, oracle=oracle, seed=seed, result="ok", t=np.nan, min_clr=9.0, min_line=9.0,
               max_drate=0.0, plan_ms=[], flips=0, n_noplan=0, n_soft=0, n_keep=0, n_coll=0, n_line=0, fallback=fallback)
    in_c = in_l = False
    traj, plans = [], []
    last_plan_t = -1.0; last_cmd = 0.0; d_ahead_prev = None
    while True:
        # 10 Hz: LiDAR + 재계획
        if t - last_plan_t >= 0.1 - 1e-9:
            last_plan_t = t
            nd = 0.9 * nd + DIAG.get('noise', 1) * rng.normal(0, 0.015 * math.sqrt(1 - 0.81)); nth = 0.9 * nth + DIAG.get('noise', 1) * rng.normal(0, 0.01 * math.sqrt(1 - 0.81))
            est = ((x - S_START) * (1 + e_s) + S_START, y + nd, th + nth)
            if not oracle:
                mem.add(world.lidar_world((x, y, th), est, rng))
            state = (est[0], est[1], math.tan(est[2]))
            t0 = time.perf_counter()
            if planner in ("E", "C"):
                fn = plan_E if planner == "E" else plan_C
                newp = fn(state, mem.field(), vmax, prev)
                if newp is None and fallback == "proceed":
                    out["n_soft"] += 1; SOFT = True
                    try:
                        newp = fn(state, mem.field(), vmax, prev)
                    finally:
                        SOFT = False
                    if newp is None and prev is not None:   # 그래도 없으면 직전 경로를 계속 따라감(멈추면 실격)
                        out["n_keep"] += 1; newp = prev
            else:
                newp = pA(state, mem, vmax, prev)
            out["plan_ms"].append((time.perf_counter() - t0) * 1000)
            if newp is None:
                out["n_noplan"] += 1
                vprof_stop = True
            else:
                vprof_stop = False
                if prev is not None:
                    da = np.interp(est[0] + 1.0, newp[0], newp[1]); db = np.interp(est[0] + 1.0, prev[0], prev[1])
                    if abs(da - db) > 0.2:
                        out["flips"] += 1
                path = newp; prev = newp
                vp = speed_profile(path[0], path[1], vmax)
            if record:
                plans.append((t, None if newp is None else (newp[0].copy(), newp[1].copy())))
            pose_est = est
        else:
            pose_est = ((x - S_START) * (1 + e_s) + S_START, y + nd, th + nth)
        # 추종: 뒷축 pure pursuit (추정 위치 기준)
        if path is not None:
            S, D = path; xe, ye, te = pose_est
            Ld = max(0.35, 0.3 + 0.5 * max(v, 0.2))
            dx, dy = S - xe, D - ye; dist = np.hypot(dx, dy)
            fwd = (dx * math.cos(te) + dy * math.sin(te)) > 0
            idx = np.where(fwd & (dist >= Ld))[0]
            k = idx[0] if len(idx) else len(S) - 1
            lx = dx[k] * math.cos(te) + dy[k] * math.sin(te); ly = -dx[k] * math.sin(te) + dy[k] * math.cos(te)
            cmd = math.atan2(2 * WB * ly, lx * lx + ly * ly)
            vcmd = 0.0 if vprof_stop else float(np.interp(xe + 0.1, S, vp))
        else:
            cmd, vcmd = 0.0, (0.0 if out["n_noplan"] else vmax)
        dmax_true = math.atan(WB / DIAG.get('R_true', R_MIN)); rate = DIAG.get('rate', 5.0)
        cmd = max(-DELTA_MAX, min(DELTA_MAX, cmd))
        out["max_drate"] = max(out["max_drate"], abs(cmd - last_cmd) / dt); last_cmd = cmd
        buf.append(cmd); dcmd = buf.pop(0)
        dl = dcmd if not DIAG.get('delay', True) else dl + max(-rate * dt, min(rate * dt, (dcmd - dl) * dt / 0.05))     # 1차 지연 0.05 s + 속도 한계 5 rad/s [가정]
        dl = max(-dmax_true, min(dmax_true, dl))
        acc = (vcmd - v) / 0.25; acc = max(-A_DEC * 1.5, min(A_ACC * 1.5, acc)); v = max(0.0, v + acc * dt)
        x += v * math.cos(th) * dt; y += v * math.sin(th) * dt; th += v / WB * math.tan(dl) * dt
        t += dt
        clr, line = world.clearance((x, y, th))
        out["min_clr"] = min(out["min_clr"], clr); out["min_line"] = min(out["min_line"], line)
        if record:
            traj.append((t, x, y, th, v, dl))
        # 평가 기준: 충돌 1회 = 새로 닿을 때마다 1회(상자는 그대로 있다고 가정, 차는 통과), 바깥선 이탈 1회 = 새로 넘을 때마다
        if clr < 0 and not in_c:
            out["n_coll"] += 1
        if line < 0 and not in_l:
            out["n_line"] += 1
        in_c, in_l = clr < 0, line < 0
        stop_t = stop_t + dt if v < 0.05 else 0.0
        if stop_t > 3.0:
            out["result"] = "stuck"; break
        if t > 40:
            out["result"] = "timeout"; break
        if x >= S_FINISH:
            out["t"] = t
            if in_l:
                out["result"] = "line_fail"
            elif abs(y) > 0.10:
                out["result"] = "not_centred"
            break
    fail = out["result"] in ("stuck", "timeout", "line_fail")
    out["score"] = np.nan if fail else max(0, 15 - 5 * out["n_coll"]) - 3 * out["n_line"]
    out["plan_ms_mean"] = float(np.mean(out["plan_ms"])); out["plan_ms_max"] = float(np.max(out["plan_ms"]))
    del out["plan_ms"]
    if record:
        out["traj"] = np.array(traj); out["plans"] = plans; out["mem"] = np.argwhere(mem.occ) * RES + (GS0, GD0)
    return out


# ---------------- 배치 ----------------
BAG = {   # sim_1124/out/obstacles/objects.json, 11-24 bag LiDAR 지도 (x, y) -> s = 8.0 - x, 가까운 차선 가운데로 붙임
    "hi_2": [(5.361, 1.211), (6.06, 0.672), (6.094, 1.656), (6.617, 0.225), (6.671, 1.275), (7.424, 0.778)],
    "hi_3": [(5.258, 1.675), (5.817, 0.495), (5.94, 1.223), (6.516, 1.663), (6.541, 0.571), (7.335, 1.102)],
    "lo_3": [(4.575, 0.225), (4.9, 0.133), (6.818, 0.096), (7.132, 0.625)],
}
MAP_LANES_Y = (0.4225, 0.9425, 1.4625)


def bag_layout(name):
    out = []
    for X, Y in BAG[name]:
        ly = min(MAP_LANES_Y, key=lambda v: abs(v - Y)); out.append((8.0 - X, ly - 0.9425))
    return out


def random_layout(rng):
    """5~7개, s 0.5~3.5 m, 차선 가운데(±3 cm). 같은 차선 상자 중심 간격 >= 0.6 m, 세 차선 동시 막힘 금지."""
    while True:
        n = rng.integers(5, 8); B = []
        for _ in range(200):
            if len(B) == n:
                break
            s = rng.uniform(0.5, 3.5); li = rng.integers(0, 3); d = LANES[li] + rng.uniform(-0.03, 0.03)
            if any(abs(b[1] - d) < 0.3 and abs(b[0] - s) < 0.6 for b in B):
                continue
            others = [b for b in B if abs(b[0] - s) < BOX + 0.25 and abs(b[1] - d) > 0.3]
            lanes_blk = {round(b[1] / 0.52) for b in others} | {li - 1}
            if len(lanes_blk) >= 3:
                continue
            B.append((s, d))
        if len(B) == n:
            return B


def feasible(B, vmax=0.6):
    """배치 자체가 이 차로 지나갈 수 있는지(모두 아는 상태, 더 촘촘한 격자 9칸×0.15 m, 곡률 여유 없음, 여유 0)."""
    global KAPPA_LIM, M_HARD
    k0, m0 = KAPPA_LIM, M_HARD
    KAPPA_LIM, M_HARD = 1.0 / R_MIN, 0.0
    try:
        mem = Memory(); mem.add(World(B).all_points())
        p = plan_E((S_START, 0.0, 0.0), mem.field(), vmax, None, dset=np.linspace(-0.52, 0.52, 17), ds_st=0.15, max_span=2.4)
    finally:
        KAPPA_LIM, M_HARD = k0, m0
    return p is not None
