"""장애물 회피 E안(격자 동적계획) 계산 코어. ROS 없이 numpy/scipy만. 2026-12-01.

원본: avoid_sim_1130/avoid_sim.py plan_E (시뮬 비교에서 E 채택, 길 없으면 '진행').
바뀐 점: numba가 Jetson에 없어서, 같은 비용식을 (출발 칸 a x 도착 칸 b) 한꺼번에 계산하도록 numpy로 묶음.
좌표: 회피를 시작한 순간 차로 기준 s = 진행 방향 [m], d = 왼쪽(+) [m], 가운데 차선 d = 0. 차 기준점 = 뒷축 가운데.
모든 숫자는 cfg(dict, config/avoid.yaml)에서 받음.
"""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt
try:                                   # 12-02: numba 판 (tools/avoid_numba, 원본 avoid_sim_1130/planE_nb.py). 없으면 python 판만
    from . import lattice_dp_nb as NB
except Exception:                      # numba 미설치 등
    NB = None
try:                                   # 12-02: 방향 3개 상태 격자 (planner_impl: sl3)
    from . import lattice_sl3_nb as SL
except Exception:
    SL = None

DEFAULT_CFG = dict(
    # 휠베이스·좌우 최소 반경은 vehicle.yaml (12-04 정리 C, 전: wb·r_min 0.74·r_left·r_right 가 여기 따로)
    kappa_frac=1.0,         # 계획 곡률 한계 = 좌우 실제 최대 곡률 x 이 값 (12-04 도균: 1.0, 전 0.80)
    lane_w=0.52,            # 차선 가운데 간격 [대회 도면]
    yellow=0.78,            # 가운데 차선 중심 -> 바깥 노란 선 [대회 도면]
    circ_off=[0.03, 0.135, 0.24],   # 차체 근사 원 3개 (뒷축 앞) [CAD 기반]
    circ_r=0.13,
    m_hard=0.02,            # 차체 원과 장애물 최소 여유 [가정]
    a_lat=1.5,              # 횡가속 한계 [가정]
    a_dec=1.5,
    w_t=1.0, w_c=0.6, w_d=0.4, w_d_fork=6.0, w_cons=1.5, w_k=0.02, w_coll=2000.0,   # 비용 가중치 (w_d_fork: 갈림길 확정 시 목표 차선 빠른 이동)
    n_lat=9,                # 옆 칸 수 (-lane_w ~ +lane_w)
    ds_st=0.3,              # 앞 간격 [m]
    max_span=2.1,           # 한 구간 최대 길이 [m]
    sample_ds=0.05,         # 곡선 표본 간격 [m]
    grid_s0=-1.0, grid_s1=9.0, grid_d=1.1, res=0.02,   # 기억 격자 (회피 시작점 기준)
    goal_d=0.0,             # 끝나고 돌아갈 차선 (0 = 가운데)
    return_len=1.6,         # 마지막 장애물 점 뒤 이만큼에서 goal_d로 복귀 완료 [가정]
    min_goal=2.0,           # 목표는 최소 회피 시작점 + 이만큼 [가정]
    edge_margin=0.05,       # 12-03 B: 차체가 바깥 노란 선에서 이만큼 안쪽까지만 [m]
    planner_impl='numba',   # 12-02: numba (못 불러오면 python 판) / python(12-01 실차 판)
    use_heading=False,      # 12-02 도균: 격자 점 방향(방향 3개 상태 격자, sl3) 켜기/끄기. numba 필요
    sl3_angles_deg=[-20.0, 0.0, 20.0],   # sl3 격자 점 방향 [deg] (회피 연구 스레드 값)
    sl3_threads=4,          # sl3 병렬 코어 수
    shadow_m=0.0,           # 12-11 상자 접촉 13번: 상자 옆면이 접촉 0.1~1.0 s 전에야 기억에 들어옴 -> 본 점 뒤(LiDAR 반대쪽)를 이만큼 막힌 것으로 기억.
                            #   상자 20 x 30 cm [도균 줄자 12-01]. 0 = 예전 (본 점만). 켜기 후보 0.25
)


class AvoidPlanner:
    def __init__(self, cfg, veh):
        """veh = tt02_common.vehicle.Vehicle (휠베이스, 좌우 최대 조향)"""
        self.c = dict(DEFAULT_CFG)
        if cfg:
            self.c.update(cfg)
        c = self.c
        self.veh = veh
        self.klim_l = c['kappa_frac'] * veh.kappa_max(+1)    # 좌우 따로 (조향 표 끝 = 실측 최소 반경)
        self.klim_r = c['kappa_frac'] * veh.kappa_max(-1)
        self.klim = max(self.klim_l, self.klim_r)
        self.dlim = c['yellow'] - c['circ_r'] - c.get('edge_margin', 0.0)   # 12-03 B: 노란 선 안쪽 여유
        self.co = np.asarray(c['circ_off'], float)
        self.dset = np.linspace(-c['lane_w'], c['lane_w'], int(c['n_lat']))
        self.NS = int(round((c['grid_s1'] - c['grid_s0']) / c['res'])) + 1
        self.ND = int(round(2 * c['grid_d'] / c['res'])) + 1
        self.reset()

    last_error = ''

    def reset(self):
        self.occ = np.zeros((self.NS, self.ND), bool)
        self.island = None                   # (s_front, s_back, half_w, tip_len) 가상 노란 육각형 섬 금지구역
        self.edt = None
        self.dirty = True

    def set_island(self, s_front, s_back, half_w=0.26, tip_len=0.20):
        """갈림길 노란 육각형 섬을 가상 장애물로 등록 (실제 LiDAR self.occ 와 분리 -> 갱신 시 잔상 없음)."""
        val = (float(s_front), float(s_back), float(half_w), float(tip_len))
        if self.island is None or any(abs(a - b) > 0.01 for a, b in zip(self.island, val)):
            self.island = val
            self.dirty = True

    def clear_island(self):
        if self.island is not None:
            self.island = None
            self.dirty = True

    def _stamp_island(self, occ):
        sf, sb, hw, tip = self.island
        c = self.c
        i0 = max(0, int(math.floor((sf - c['grid_s0']) / c['res'])))
        i1 = min(self.NS - 1, int(math.ceil((sb - c['grid_s0']) / c['res'])))
        for i in range(i0, i1 + 1):
            sv = c['grid_s0'] + i * c['res']
            if sv < sf or sv > sb:
                continue
            if tip > 1e-3 and sv < sf + tip:
                w = hw * max(0.25, (sv - sf) / tip)
            elif tip > 1e-3 and sv > sb - tip:
                w = hw * max(0.25, (sb - sv) / tip)
            else:
                w = hw
            j0 = max(0, int(math.floor((-w + c['grid_d']) / c['res'])))
            j1 = min(self.ND - 1, int(math.ceil((w + c['grid_d']) / c['res'])))
            occ[i, j0:j1 + 1] = True

    def _island_dist(self, S, D):
        """점 (S, D) 에서 육각형 섬까지 근사 거리 [m] (안쪽은 음수)."""
        if self.island is None:
            return np.full_like(S, 9.0, dtype=float)
        sf, sb, hw, tip = self.island
        # s 별 육각형 반폭
        w = np.full_like(S, hw, dtype=float)
        if tip > 1e-3:
            m1 = (S >= sf) & (S < sf + tip)
            m2 = (S > sb - tip) & (S <= sb)
            w[m1] = hw * np.maximum(0.25, (S[m1] - sf) / tip)
            w[m2] = hw * np.maximum(0.25, (sb - S[m2]) / tip)
        dx = np.maximum(sf - S, S - sb)
        dy = np.abs(D) - w
        outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
        inside = np.minimum(np.maximum(dx, dy), 0.0)
        return outside + inside

    def detect_center_pole(self, s_min, s_max, d_half=0.18, max_w=0.16, max_len=0.28):
        """카메라 섬 정보가 없을 때 LiDAR 점 중 가운데 차선(±d_half)의 얇은 표지판 기둥(폭<=max_w)을 찾음."""
        if not self.occ.any():
            return None
        c = self.c
        i0 = max(0, int(math.floor((s_min - c['grid_s0']) / c['res'])))
        i1 = min(self.NS - 1, int(math.ceil((s_max - c['grid_s0']) / c['res'])))
        j0 = max(0, int(math.floor((-d_half + c['grid_d']) / c['res'])))
        j1 = min(self.ND - 1, int(math.ceil((d_half + c['grid_d']) / c['res'])))
        if i0 > i1 or j0 > j1:
            return None
        sub = self.occ[i0:i1 + 1, j0:j1 + 1]
        if not sub.any():
            return None
        ii, jj = np.nonzero(sub)
        ss = c['grid_s0'] + (i0 + ii) * c['res']
        dd = -c['grid_d'] + (j0 + jj) * c['res']
        # 가장 먼(갈림길 쪽) 덩어리만 검사
        s_far = float(ss.max())
        near = ss >= s_far - max_len
        if float(np.ptp(dd[near])) <= max_w and float(np.ptp(ss[near])) <= max_len:
            return float(np.median(ss[near]))
        return None

    def check_path(self, path, s_from, s_to):
        """경로 최종 안전 승인 검사: LiDAR 장애물·가상 섬·바깥 노란선 여유를 차체 3원으로 모두 확인."""
        if path is None:
            return False, dict(obs=-9.0, edge=-9.0, isl=-9.0, score=-9.0)
        self.field()
        c = self.c
        S, D = np.asarray(path[0], float), np.asarray(path[1], float)
        m = (S >= s_from - 0.02) & (S <= s_to + 0.05)
        if m.sum() < 2:
            m = np.ones(len(S), bool)
        Sm, Dm = S[m], D[m]
        dD = np.gradient(Dm, Sm) if len(Sm) >= 2 else np.zeros_like(Dm)
        psi = np.arctan(dD); cs, sn = np.cos(psi), np.sin(psi)
        obs_min = 9.0; edge_min = 9.0; isl_min = 9.0
        for off in self.co:
            sx = Sm + off * cs; dy = Dm + off * sn
            obs_min = min(obs_min, float((self._lookup(sx, dy) - c['circ_r']).min()))
            edge_min = min(edge_min, float((c['yellow'] - np.abs(dy) - c['circ_r']).min()))
            if self.island is not None:
                isl_min = min(isl_min, float((self._island_dist(sx, dy) - c['circ_r']).min()))
        em = float(c.get('edge_margin', 0.0))
        mh = float(c['m_hard'])
        ok = (obs_min >= mh - 1e-4) and (edge_min >= em - 1e-3) and (isl_min >= mh - 1e-4)
        score = min(obs_min - mh, edge_min - em, isl_min - mh)
        return ok, dict(obs=obs_min, edge=edge_min, isl=isl_min, score=score)

    # ---------------- 기억 격자 ----------------
    def add_points(self, S, D, origin=None):
        """origin = 그 스캔 때 LiDAR 위치 (s, d). shadow_m > 0 이고 origin 이 있으면 각 점 뒤를 광선 방향으로 shadow_m 만큼 더 막음"""
        c = self.c
        S = np.asarray(S, float); D = np.asarray(D, float)
        sh = float(c.get('shadow_m', 0.0) or 0.0)
        if sh > 0.0 and origin is not None and S.size:
            vs = S - float(origin[0]); vd = D - float(origin[1])
            n = np.hypot(vs, vd); n[n < 1e-6] = 1.0
            us, ud = vs / n, vd / n
            k = np.arange(1, int(math.ceil(sh / (0.5 * c['res']))) + 1) * (0.5 * c['res'])   # 반 칸 간격 (빈칸 없이)
            S = np.concatenate([S, (S[:, None] + us[:, None] * k[None, :]).ravel()])
            D = np.concatenate([D, (D[:, None] + ud[:, None] * k[None, :]).ravel()])
        i = np.round((S - c['grid_s0']) / c['res']).astype(int)
        j = np.round((D + c['grid_d']) / c['res']).astype(int)
        ok = (i >= 0) & (i < self.NS) & (j >= 0) & (j < self.ND)
        if ok.any():
            self.occ[i[ok], j[ok]] = True
            self.dirty = True

    def shift_d(self, dd):
        """12-11 섬 기둥 0점 맞추기: 기억 격자를 옆(d)으로 dd [m] 옮김 (칸 단위, 남는 칸은 빈칸). 섬은 d=0 기준이라 그대로."""
        k = int(round(float(dd) / self.c['res']))
        if k == 0:
            return
        occ = np.zeros_like(self.occ)
        if k > 0:
            occ[:, k:] = self.occ[:, :-k]
        else:
            occ[:, :k] = self.occ[:, -k:]
        self.occ = occ
        self.dirty = True

    def field(self):
        if self.dirty:
            occ = self.occ
            if self.island is not None:
                occ = self.occ.copy()
                self._stamp_island(occ)
            self.edt = distance_transform_edt(~occ) * self.c['res'] if occ.any() else np.full((self.NS, self.ND), 9.0)
            self.dirty = False
        return self.edt

    def n_occ(self):
        return int(self.occ.sum())

    def last_obstacle_s(self):
        if not self.occ.any():
            return None
        return float(np.nonzero(self.occ.any(1))[0].max() * self.c['res'] + self.c['grid_s0'])

    def goal_s(self, s_start):
        c = self.c
        g = s_start + c['min_goal']
        lo = self.last_obstacle_s()
        if lo is not None:
            g = max(g, lo + c['return_len'])
        return min(g, c['grid_s1'] - 1.0)

    def _lookup(self, S, D):
        c = self.c
        i = np.clip(np.round((S - c['grid_s0']) / c['res']).astype(int), 0, self.NS - 1)
        j = np.clip(np.round((D + c['grid_d']) / c['res']).astype(int), 0, self.ND - 1)
        return self.edt[i, j]

    # ---------------- 곡선·비용 ----------------
    @staticmethod
    def _herm(s0, d0, p0, L, d1, n):
        """(s0,d0,기울기 p0) -> (s0+L,d1,기울기 0). d0·p0·d1은 서로 브로드캐스트되는 배열, 마지막 축 = 표본."""
        t = np.linspace(0.0, 1.0, n)
        d0 = np.asarray(d0, float)[..., None]; p0 = np.asarray(p0, float)[..., None]; d1 = np.asarray(d1, float)[..., None]
        t2, t3 = t * t, t * t * t
        S = s0 + L * t
        D = (2 * t3 - 3 * t2 + 1) * d0 + (t3 - 2 * t2 + t) * L * p0 + (-2 * t3 + 3 * t2) * d1
        dD = ((6 * t2 - 6 * t) * d0 + (3 * t2 - 4 * t + 1) * L * p0 + (-6 * t2 + 6 * t) * d1) / L
        ddD = ((12 * t - 6) * d0 + (6 * t - 4) * L * p0 + (-12 * t + 6) * d1) / (L * L)
        return S, D, dD, ddD

    def _cost(self, S, D, dD, ddD, vmax, Dprev, soft):
        c = self.c
        ds = (S[-1] - S[0]) / (len(S) - 1)
        ks = ddD / (1 + dD * dD) ** 1.5     # + 왼쪽
        k = np.abs(ks)
        psi = np.arctan(dD); cs, sn = np.cos(psi), np.sin(psi)
        clr = None
        for off in self.co:
            v = self._lookup(S + off * cs, D + off * sn) - c['circ_r']
            clr = v if clr is None else np.minimum(clr, v)
        bad = (ks.max(-1) > self.klim_l) | ((-ks).max(-1) > self.klim_r) | (np.abs(D).max(-1) > self.dlim)
        if not soft:
            bad = bad | (clr.min(-1) < c['m_hard'])
        vl = np.minimum(vmax, np.sqrt(c['a_lat'] / np.maximum(k, 1e-6)))
        wd_eff = c.get('w_d_fork', c['w_d']) if abs(c['goal_d']) > 0.1 else c['w_d']
        J = (c['w_t'] * ds / vl + c['w_c'] * ds * np.exp(-np.minimum(clr - c['m_hard'], 5.0) / 0.05)
             + wd_eff * ds * (D - c['goal_d']) ** 2 + c['w_k'] * ds * k * k).sum(-1)
        if soft:
            J = J + c['w_coll'] * ds * np.maximum(c['m_hard'] - clr, 0.0).sum(-1)
        if Dprev is not None:
            J = J + c['w_cons'] * ds * ((D - Dprev) ** 2).sum(-1)
        return np.where(bad, np.inf, J)

    def _n(self, L):
        return max(int(L / self.c['sample_ds']) + 1, 3)

    def dense(self, ks, kd, s_to, slope0=0.0):
        step = self.c['sample_ds']; Ss, Ds = [], []
        for a in range(len(ks) - 1):
            n = max(int((ks[a + 1] - ks[a]) / step) + 1, 2)
            S, D, _, _ = self._herm(ks[a], kd[a], slope0 if a == 0 else 0.0, ks[a + 1] - ks[a], kd[a + 1], n)
            Ss.append(S[:-1]); Ds.append(np.asarray(D).reshape(-1)[:-1])
        tail = np.arange(ks[-1], s_to + 2.0, step)
        Ss.append(tail); Ds.append(np.full(len(tail), kd[-1]))
        return np.concatenate(Ss), np.concatenate(Ds)

    # ---------------- 플래너 E ----------------
    def plan(self, state, goal, vmax, prev=None, soft=False, impl=None):
        """state = (s, d, tan(차 방향)). goal = 복귀 완료 s. 반환 (S, D) 촘촘한 경로 또는 None(길 없음).
        impl = python / numba (None이면 cfg planner_impl). numba를 못 불러오면 python."""
        c = self.c
        self.field()
        s0, d0, p0 = state
        gd = c['goal_d']
        if s0 > goal - 0.4:
            L_tail = max(0.9, min(1.8, abs(gd - d0) * 3.5))
            s_end = max(s0 + L_tail, goal)
            return self.dense([s0, s_end], [d0, gd], s_end, p0)
        ds_st = c['ds_st']; span = c['max_span']; dset = self.dset; nD = len(dset)
        k0 = math.floor(s0 / ds_st) + 1
        st = np.arange(k0 * ds_st, goal + 1e-6, ds_st)
        if len(st) == 0 or st[-1] < goal - 1e-6:
            st = np.append(st, goal)
        st = st[st > s0 + 0.25]
        if len(st) == 0:
            return self.dense([s0, goal + 0.3], [d0, gd], goal, p0)
        impl = impl or ('sl3' if self.c.get('use_heading') else self.c.get('planner_impl', 'python'))
        if not (math.isfinite(s0) and math.isfinite(d0) and math.isfinite(p0)) or abs(p0) > 3.0:
            self.last_error = f'상태 이상 s {s0} d {d0} 기울기 {p0}: 직진 경로'
            return None if not math.isfinite(d0) else self.dense([s0, goal], [d0, d0], goal)
        if impl == 'sl3' and SL is not None:
            try:       # 12-02 14:02 sl3 numba 병렬 계산 중 오류로 노드가 죽음 -> 실패하면 E(numba) 로 계산
                return self._plan_sl3(s0, d0, p0, st, goal, vmax, prev, soft)
            except Exception as e:
                self.last_error = f'sl3 오류 -> E: {type(e).__name__}: {e}'
                impl = 'numba'
        if impl in ('numba', 'sl3') and NB is not None:     # sl3를 못 불러오면 numba E
            try:
                cost, pi, pa = self._dp_numba(s0, d0, p0, st, vmax, prev, soft)
            except Exception as e:
                self.last_error = f'numba 오류 -> python: {type(e).__name__}: {e}'
                cost, pi, pa = self._dp_python(s0, d0, p0, st, vmax, prev, soft)
        else:
            cost, pi, pa = self._dp_python(s0, d0, p0, st, vmax, prev, soft)
        gb = int(np.argmin(np.abs(dset - gd)))
        if not np.isfinite(cost[-1, gb]):
            return None
        ks, kd = [], []; i, a = len(st) - 1, gb
        while i >= 0:
            ks.append(st[i]); kd.append(dset[a]); i, a = pi[i, a], pa[i, a]
        return self.dense([s0] + ks[::-1], [d0] + kd[::-1], goal, p0)

    def _dp_numba(self, s0, d0, p0, st, vmax, prev, soft):
        """lattice_dp_nb.dp (numba). 같은 비용식, 계산 순서만 다름 (소수 끝자리)"""
        c = self.c
        up = prev is not None
        pS, pD = (np.ascontiguousarray(prev[0], float), np.ascontiguousarray(prev[1], float)) if up else (np.zeros(1), np.zeros(1))
        wd_eff = c.get('w_d_fork', c['w_d']) if abs(c['goal_d']) > 0.1 else c['w_d']
        return NB.dp(float(s0), float(d0), float(p0), np.ascontiguousarray(st, float), np.ascontiguousarray(self.dset, float),
                     float(c['max_span']), self.edt, float(c['grid_s0']), float(-c['grid_d']), float(c['res']), self.NS, self.ND,
                     pS, pD, up, float(vmax), float(self.klim_l), float(self.klim_r), float(self.dlim), float(c['m_hard']), bool(soft),
                     float(c['w_t']), float(c['w_c']), float(wd_eff), float(c['w_cons']), float(c['w_k']), float(c['w_coll']),
                     float(c['a_lat']), np.ascontiguousarray(self.co, float), float(c['circ_r']), float(c['goal_d']))

    def _plan_sl3(self, s0, d0, p0, st, goal, vmax, prev, soft):
        c = self.c
        import numba
        numba.set_num_threads(max(1, min(int(c['sl3_threads']), numba.config.NUMBA_NUM_THREADS)))
        pset = np.tan(np.radians(np.asarray(c['sl3_angles_deg'], float)))
        up = prev is not None
        pS, pD = (np.ascontiguousarray(prev[0], float), np.ascontiguousarray(prev[1], float)) if up else (np.zeros(1), np.zeros(1))
        wd_eff = c.get('w_d_fork', c['w_d']) if abs(c['goal_d']) > 0.1 else c['w_d']
        cost, pi, pa, ph = SL.dp(float(s0), float(d0), float(p0), np.ascontiguousarray(st, float), np.ascontiguousarray(self.dset, float),
                                 pset, float(c['max_span']), self.edt, float(c['grid_s0']), float(-c['grid_d']), float(c['res']),
                                 self.NS, self.ND, pS, pD, up, float(vmax), float(self.klim_l), float(self.klim_r), float(self.dlim), float(c['m_hard']),
                                 bool(soft), float(c['w_t']), float(c['w_c']), float(wd_eff), float(c['w_cons']), float(c['w_k']),
                                 float(c['w_coll']), float(c['a_lat']), np.ascontiguousarray(self.co, float), float(c['circ_r']), float(c['goal_d']))
        gb = int(np.argmin(np.abs(self.dset - c['goal_d']))); gh = int(np.argmin(np.abs(pset)))
        if not np.isfinite(cost[-1, gb, gh]):
            return None
        ks, kd, kp = [], [], []; i, a, h = len(st) - 1, gb, gh
        while i >= 0:
            ks.append(st[i]); kd.append(self.dset[a]); kp.append(pset[h]); i, a, h = pi[i, a, h], pa[i, a, h], ph[i, a, h]
        return SL.herm_dense([s0] + ks[::-1], [d0] + kd[::-1], [p0] + kp[::-1], goal, step=c['sample_ds'])

    def warmup(self):
        """numba 번역(처음 한 번 약 0.15 s~)을 주행 전에 끝냄. 반환: 걸린 ms 또는 None(numba 없음)"""
        if NB is None:
            return None
        import time
        t0 = time.perf_counter()
        occ = self.occ.copy(); self.reset()
        st = np.arange(0.3, 2.1, 0.3)
        self.field(); self._dp_numba(0.0, 0.0, 0.0, st, 0.35, None, False)
        if SL is not None:                      # 주행 중 use_heading 을 켜도 번역 지연이 없게 미리
            self._plan_sl3(0.0, 0.0, 0.0, st, 2.1, 0.35, None, False)
        self.occ = occ; self.dirty = True
        return (time.perf_counter() - t0) * 1e3

    def _dp_python(self, s0, d0, p0, st, vmax, prev, soft):
        c = self.c; span = c['max_span']; dset = self.dset; nD = len(dset)
        nS = len(st)
        pv = (lambda S: np.interp(S, prev[0], prev[1])) if prev is not None else (lambda S: None)
        cost = np.full((nS, nD), np.inf); pi = -np.ones((nS, nD), int); pa = -np.ones((nS, nD), int)
        for i in range(nS):
            L = st[i] - s0
            if L > span:
                break
            n = self._n(L)
            S, D, dD, ddD = self._herm(s0, np.full(nD, d0), np.full(nD, p0), L, dset, n)
            cost[i] = self._cost(S, D, dD, ddD, vmax, pv(S), soft)
        for i in range(nS):
            fa = np.nonzero(np.isfinite(cost[i]))[0]
            if len(fa) == 0:
                continue
            for j in range(i + 1, nS):
                L = st[j] - st[i]
                if L > span + 1e-6:
                    break
                n = self._n(L)
                S, D, dD, ddD = self._herm(st[i], dset[fa][:, None], 0.0, L, dset[None, :], n)   # (a, b, 표본)
                J = cost[i, fa][:, None] + self._cost(S, D, dD, ddD, vmax, pv(S), soft)
                if j != i + 1:      # 같은 칸 그대로 가는 길은 바로 다음 노드로만 (원본과 같음)
                    J[np.arange(len(fa)), fa] = np.inf
                ba = np.argmin(J, 0); bj = J[ba, np.arange(nD)]
                better = bj < cost[j]
                cost[j, better] = bj[better]; pi[j, better] = i; pa[j, better] = fa[ba[better]]
        return cost, pi, pa

    # ---------------- 추종 ----------------
    def speed_at(self, path, s, vmax):
        S, D = path
        i = int(np.clip(np.searchsorted(S, s), 1, len(S) - 2))
        sl = slice(max(i - 3, 0), min(i + 8, len(S)))
        dD = np.gradient(D[sl], S[sl]); ddD = np.gradient(dD, S[sl])
        k = float(np.max(np.abs(ddD) / (1 + dD ** 2) ** 1.5))
        return min(vmax, math.sqrt(self.c['a_lat'] / max(k, 1e-6)))

    def pursuit(self, path, pose, v, Ld0=0.3, kv=0.5, Ld_min=0.35):
        """뒷축 pure pursuit (시뮬과 같은 식). pose = (s, d, 방향). 반환 조향각 [rad] (+ 왼쪽)."""
        S, D = path; s, d, th = pose
        Ld = max(Ld_min, Ld0 + kv * max(v, 0.2))
        dx, dy = S - s, D - d; dist = np.hypot(dx, dy)
        fwd = (dx * math.cos(th) + dy * math.sin(th)) > 0
        idx = np.nonzero(fwd & (dist >= Ld))[0]
        k = idx[0] if len(idx) else len(S) - 1
        lx = dx[k] * math.cos(th) + dy[k] * math.sin(th); ly = -dx[k] * math.sin(th) + dy[k] * math.cos(th)
        return self.veh.clip(math.atan2(2 * self.veh.wb * ly, lx * lx + ly * ly))
