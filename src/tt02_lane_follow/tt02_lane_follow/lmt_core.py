"""선 기억 추적 + 여유 최대 경로 고르기 (코너 재설계 1205). 클라우드 검증본 lmt_final4.py 와 같은 코드 (import 경로만 다름).

입력은 지금 차와 같다: 학습 모델 점(/lane/points, 차 기준 뒷축 x 앞 y 왼쪽), 엔코더 속도, 내가 낸 조향 명령 기록.
LiDAR·도면은 쓰지 않는다.

핵심 생각 세 가지
 1) 선은 바닥에 고정된 물건이다. 차 기준 곡선을 매 장면 옮겨 다시 맞추지 않고, 차가 움직인 만큼만 내 위치를
    옮기고 선은 '바닥 좌표(odom)'에 그대로 둔다. 그래서 시야 밖으로 나간 안쪽 선(코너 안쪽 꺾임)도 기억에 남는다.
 2) 선 모양을 '곡률이 직선적으로 변하는 곡선' 한 개로 제한하지 않는다. 5 cm 간격 꺾은선(점 열)으로 두고
    본 곳만큼 늘인다. 직선 -> 원호로 갑자기 꺾이는 코너 모양을 그대로 담는다.
 3) 가운데선을 만들어 따라가지 않는다. 차가 실제로 낼 수 있는 조향(좌우 한계, 지연 포함)으로 앞으로 굴려 본
    후보 길 여러 개 중, 네 바퀴가 두 선 안에 가장 여유 있게 남는 길의 첫 조향을 낸다.
    코너에서 가운데선이 차 최소 반경보다 좁아도(첫 코너 가운데 R 0.65 < 차 0.76) 들어갈 수 있는 길을 스스로 찾는다.

좌우 ID: 새 점은 '바닥 좌표의 기억 선'에 가까운 쪽으로 붙인다. 화면 위치나 예측 폭으로 정하지 않는다.
       두 선 순서(왼선이 오른선의 왼쪽)와 폭 범위를 어기는 배정은 버린다.
"""
import math
import numpy as np

DEF = dict(
    # 차 (vehicle.yaml 값으로 덮음)
    wb=0.257, d_left=0.311, d_right=0.328, track_f=0.1738, track_r=0.1829, tire_half=0.0129,
    # 조향 응답 [측정 12-04 match_1204 12절]: 명령 -> 바퀴 순수 지연 + 1차 지연
    t_dead=0.08, t_lag=0.15, tau_cam=0.076,
    # 기억
    mem_back=0.45,           # 차 뒤로 이만큼까지 선을 남김 [m]
    node_ds=0.04,            # 꺾은선 간격 [m]
    g0=0.06, g_ext=0.30,     # 배정 창: 본 곳 안 g0, 끝 너머 연장 거리당 g_ext 만큼 넓힘
    ext_max=0.45,            # 끝 너머 이만큼까지만 연장해서 배정 [m]
    k_ext_max=3.0,           # 끝 연장에 쓰는 곡률 상한 [1/m] (테이프 안쪽 R 0.33 m 까지)
    w_min=0.36, w_max=1.0,   # 두 선 사이 허용 폭 [m]
    w0=0.52,                 # 처음 잡을 때 기대 폭 [m] (도면 선 중심 간)
    w_virt=0.50, w_lo=0.46, w_hi=0.80, w_from_end=True,             # 한 선만 알 때 다른 선을 이만큼 떨어진 곳에 있다고 봄 [m] (0.52 보다 좁게 = 안전 쪽)
    reg=True, reg_gate=0.15, reg_hub=0.03, reg_sd_t=0.05, reg_sd_th=0.06, reg_sd_pt=0.02, reg_follow=0.3, turn_node=0.85, near_take=False, env_spread=0.0, init_slope=0.6, init_len=0.15, init_res=0.05, init_par=10, gap_fill=0.8, k_unc=0.0, virt_hard=True, virt_slack=0.04, w_eff=0.0, ev_every=2, bridge=True, bridge_gap=0.25, w_hard=0.40, env=True, env_win=0.08, env_q=0.75, ext_curv=True, nt_min_pts=12, nt_len=0.25, nt_gap=0.10, turn_win=0.9, reinit_hold=0.25, turn_total=2.6,
    min_pts_line=6, blend=0.5, clu_eps=0.05, clu_eps_far=0.10, ext_step=0.06, branch_tol=0.35, end_join=0.12, turn_max=1.2,
    # 후보 길
    n_d1=11, n_d2=9, t1=0.3, h_dist=1.5, dt=0.06,
    m_cap=0.07,              # 이 여유보다 크면 더 좋다고 보지 않음 [m]
    w_prog=4.0, w_centre=0.25, w_smooth=0.08, w_end=0.15,
    v_set=0.40,
)


def _poly_s(C):
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]


def _resample(C, ds):
    s = _poly_s(C)
    if s[-1] < 1e-6:
        return C[:1]
    n = max(2, int(round(s[-1] / ds)) + 1)
    si = np.linspace(0, s[-1], n)
    return np.c_[np.interp(si, s, C[:, 0]), np.interp(si, s, C[:, 1])]


def _smooth(C, it=2):
    """끝점은 두고 3점 평균 (5 cm 간격에서 반경 0.3 m 원호는 거의 안 줄어듦)"""
    C = C.copy()
    for _ in range(it):
        if len(C) >= 3:
            C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
    return C


def _end_curv(C, span=0.25):
    """끝 쪽 span 구간의 평균 곡률 (부호: 왼쪽 +)"""
    s = _poly_s(C)
    if s[-1] < 0.1 or len(C) < 4:
        return 0.0
    j = np.searchsorted(s, s[-1] - span)
    j = max(0, min(j, len(C) - 3))
    a = C[j + 1] - C[j]; b = C[-1] - C[-2]
    th = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)
    return th / max(s[-1] - s[j], 1e-3)


def _extend(C, L, k):
    """꺾은선 끝을 끝 방향·곡률로 L 만큼 연장한 점들 (5 cm 간격)"""
    d = C[-1] - C[-2]; th = math.atan2(d[1], d[0])
    n = max(1, int(L / 0.05)); out = []; p = C[-1].copy()
    for _ in range(n):
        th += k * 0.05; p = p + 0.05 * np.array([math.cos(th), math.sin(th)]); out.append(p.copy())
    return np.array(out)


def proj(P, C):
    from tt02_lane_follow.lmt_fast import proj_nb
    if len(C) >= 2 and len(P):
        return proj_nb(np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(C, dtype=np.float64))
    return proj_np(P, C)


def proj_np(P, C):
    """점 P(N,2) -> 꺾은선 C(M,2): 부호 거리(왼쪽 +), 호 길이 s, 끝 너머 거리(앞 끝 넘으면 +, 뒤 끝 넘으면 -)"""
    A = C[:-1]; B = C[1:]; AB = B - A; L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    AP = P[:, None, :] - A[None]
    t = (AP * AB[None]).sum(2) / L2[None]
    tc = np.clip(t, 0, 1)
    tc[:, 0] = np.minimum(t[:, 0], 1); tc[:, -1] = np.maximum(t[:, -1], 0)
    Q = A[None] + tc[..., None] * AB[None]
    d2 = ((P[:, None, :] - Q) ** 2).sum(2)
    j = np.argmin(d2, 1); i = np.arange(len(P))
    ab = AB[j]; ap = P - A[j]
    cr = ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]
    seg = np.sqrt(L2)
    s0 = np.r_[0.0, np.cumsum(seg)]
    s = s0[j] + tc[i, j] * seg[j]
    beyond = np.where(tc[i, j] > 1, (tc[i, j] - 1) * seg[j], np.where(tc[i, j] < 0, tc[i, j] * seg[j], 0.0))
    return np.sign(cr) * np.sqrt(d2[i, j]), s, beyond


class Line:
    def __init__(self, C):
        self.C = _resample(np.asarray(C, float), DEF["node_ds"])
        self.n_seen = 0

    def get(self):
        return self.C.copy()

    def set(self, C):
        self.C = C


class LMT:
    """같은 겉모양: step(pts_car, t_img, t_now, v_meas) -> (steer_rad, speed, info)"""

    def __init__(self, q=None):
        self.q = dict(DEF); self.q.update(q or {})
        self.pose = np.zeros(3)             # 지금(마지막 계산 시각) 바닥 좌표 위치 (뒷축)
        self.t_pose = None
        self.hist_t = []; self.hist_pose = []   # 위치 기록 (영상 시각 위치 보간용)
        self.cmd_t = []; self.cmd_d = []        # 조향 명령 기록
        self.d_act = 0.0                        # 바퀴 실제 각 추정
        self.L = None; self.R = None
        self.last = 0.0; self.mode = "init"; self.t_seen = None
        self.dbg = {}; self.nt_log = []

    # ---------------------------------------------------------------- 조향 응답 모델 / 위치
    def _cmd_at(self, t):
        if not self.cmd_t:
            return 0.0
        i = np.searchsorted(self.cmd_t, t, side="right") - 1
        return self.cmd_d[i] if i >= 0 else 0.0

    def _advance(self, t_to, v):
        """t_pose -> t_to 까지 내 위치 적분 (명령 기록 -> 지연 -> 1차 -> 자전거 모델)"""
        q = self.q
        if self.t_pose is None:
            self.t_pose = t_to; self.hist_t.append(t_to); self.hist_pose.append(self.pose.copy()); return
        t = self.t_pose; dt = 0.01
        x, y, h = self.pose; d = self.d_act
        while t < t_to - 1e-9:
            hh = min(dt, t_to - t)
            dc = self._cmd_at(t - q["t_dead"])
            d += min(1.0, hh / q["t_lag"]) * (dc - d)
            x += v * math.cos(h) * hh; y += v * math.sin(h) * hh; h += v * math.tan(d) / q["wb"] * hh
            t += hh
        self.pose = np.array([x, y, h]); self.d_act = d; self.t_pose = t_to
        self.hist_t.append(t_to); self.hist_pose.append(self.pose.copy())
        while len(self.hist_t) > 2 and self.hist_t[1] < t_to - 2.0:
            self.hist_t.pop(0); self.hist_pose.pop(0)

    def _pose_at(self, t):
        T = np.array(self.hist_t)
        if len(T) == 0:
            return self.pose.copy()
        if t >= T[-1]:
            return self.hist_pose[-1].copy()
        if t <= T[0]:
            return self.hist_pose[0].copy()
        i = np.searchsorted(T, t) - 1; f = (t - T[i]) / max(T[i + 1] - T[i], 1e-9)
        a, b = self.hist_pose[i], self.hist_pose[i + 1]
        return a + f * (b - a)

    @staticmethod
    def _to_world(P, pose):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.c_[pose[0] + c * P[:, 0] - s * P[:, 1], pose[1] + s * P[:, 0] + c * P[:, 1]]

    @staticmethod
    def _to_car(P, pose):
        Q = P - pose[:2]; c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.c_[c * Q[:, 0] + s * Q[:, 1], -s * Q[:, 0] + c * Q[:, 1]]

    # ---------------------------------------------------------------- 선 기억
    def _init_lines(self, Pc, pose, strict=False):
        """처음(또는 둘 다 잃음): 차 기준 0.35~0.9 m 앞 점을 왼/오로 나눠 방향 따라 잇기. 폭이 w0 근처일 때만."""
        q = self.q
        near = Pc[(Pc[:, 0] > 0.3) & (Pc[:, 0] < 1.0)]
        if len(near) < 2 * q["min_pts_line"]:
            return False
        out = {}; slopes = []
        for side in (1, -1):
            m = near[(near[:, 1] * side > 0.12) & (near[:, 1] * side < 0.45)]
            if len(m) < q["min_pts_line"]:
                return False
            yc = np.median(m[:, 1]); m = m[np.abs(m[:, 1] - yc) < 0.06]
            if len(m) < q["min_pts_line"]:
                return False
            # 직선 맞춤 (짧은 구간)
            A = np.c_[m[:, 0], np.ones(len(m))]; a, b = np.linalg.lstsq(A, m[:, 1], rcond=None)[0]
            res = m[:, 1] - (a * m[:, 0] + b)
            if abs(a) > 0.6 or np.ptp(m[:, 0]) < 0.15 or (strict and (abs(a) > q["init_slope"] or np.ptp(m[:, 0]) < q["init_len"] or res.std() > q["init_res"])):   # 비스듬한 선·짧은 조각·흩어진 점은 차로 선으로 안 봄
                return False
            slopes.append(a)
            xs = np.linspace(m[:, 0].min(), m[:, 0].max(), 8)
            out[side] = np.c_[xs, a * xs + b]
        w = np.median(out[1][:, 1] - out[-1][:, 1])
        if strict and abs(math.atan(slopes[0]) - math.atan(slopes[1])) > math.radians(q["init_par"]):     # 두 선이 나란해야 (코너·갈림 안에서 잘못 잡기 방지)
            return False
        w_hi = (q["w0"] + 0.15) if strict else q["w_hi"]          # 처음 잡을 때는 도면 최대 폭(출발 구역·코너 넓어짐 0.78)까지 허용
        if not (q["w0"] - 0.12 < w < w_hi):
            return False
        self.L = Line(self._to_world(out[1], pose)); self.R = Line(self._to_world(out[-1], pose))
        return True

    def _assign(self, Pw, pose=None, prov_s0=None):
        """새 점 -> 왼선(+1)/오른선(-1)/없음(0).
        1) 씨앗: 기억 선의 '아는 구간' 옆 g0 안 점만 (끝 너머는 씨앗 아님)
        2) 이어짐: 테이프는 끊기지 않은 띠다. 씨앗과 촘촘히(거리에 따라 eps) 이어진 덩어리만 그 선으로 본다.
           씨앗이 한쪽 선뿐인 덩어리 = 전체를 그 선으로. 양쪽이 섞인 덩어리 = 씨앗만. 씨앗 없는 덩어리 = 안 씀.
        멀리 떨어져 나온 조각(옆 차로 선, 가짜 조각, 다른 선의 먼 끝)은 이어지지 않아 붙지 않는다."""
        q = self.q
        lab = np.zeros(len(Pw), int); best = np.full(len(Pw), np.inf)
        for sid, ln in ((1, self.L), (-1, self.R)):
            if ln is None or len(ln.C) < 2:
                continue
            d, s, bey = proj(Pw, ln.C)
            gate = q["g0"]
            if prov_s0 and sid in prov_s0:     # 임시로 이은 부분: 끝에서 멀수록 곡률 불확실성만큼 넓힘 (0.5 k_unc ds^2)
                gate = q["g0"] + 0.5 * q["k_unc"] * np.maximum(s - prov_s0[sid], 0.0) ** 2
            ok = (np.abs(d) < gate) & (np.abs(bey) < 1e-6)
            upd = ok & (np.abs(d) < best)
            lab[upd] = sid; best[upd] = np.abs(d[upd])
        if len(Pw) >= 3:
            from scipy.spatial import cKDTree
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            pr = cKDTree(Pw).query_pairs(q["clu_eps_far"], output_type="ndarray")
            if len(pr) and pose is not None:
                rr = np.hypot(*(Pw - pose[:2]).T)
                r_ = np.maximum(rr[pr[:, 0]], rr[pr[:, 1]])
                eps = q["clu_eps"] + (q["clu_eps_far"] - q["clu_eps"]) * np.clip((r_ - 0.6) / 0.8, 0, 1)
                dd = np.hypot(*(Pw[pr[:, 0]] - Pw[pr[:, 1]]).T); pr = pr[dd < eps]
            A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(Pw), len(Pw))) if len(pr) else coo_matrix((len(Pw), len(Pw)))
            nc, cl = connected_components(A, directed=False)
            lab2 = np.zeros_like(lab)
            for c in range(nc):
                m = cl == c
                nL = int((lab[m] == 1).sum()); nR = int((lab[m] == -1).sum())
                if nL >= 2 and nR <= 0.1 * nL:
                    lab2[m] = 1
                elif nR >= 2 and nL <= 0.1 * nR:
                    lab2[m] = -1
                else:
                    lab2[m] = lab[m]
            lab = lab2
            self._cl = cl
        else:
            self._cl = np.arange(len(Pw))
        return lab, {}

    def _bridge(self, sid, Pw, lab, pose):
        q = self.q
        ln = self.L if sid == 1 else self.R
        if ln is None or len(ln.C) < 3:
            return False
        un = np.nonzero(lab == 0)[0]
        if len(un) < q["nt_min_pts"]:
            return False
        cl = self._cl[un]
        end = ln.C[-1]; tg = ln.C[-1] - ln.C[-3]; tg /= max(np.linalg.norm(tg), 1e-9)
        best = None
        for c in np.unique(cl):
            idx = un[cl == c]
            if len(idx) < q["nt_min_pts"]:
                continue
            G = Pw[idx]; mu = G.mean(0); E, V = np.linalg.eigh(np.cov((G - mu).T)); ax = V[:, 1]
            if ax @ tg < 0: ax = -ax
            a = (G - mu) @ ax; ln_len = np.ptp(a)
            if ln_len < q["nt_len"] or math.sqrt(max(E[0], 0)) > 0.025 or ax @ tg < math.cos(math.radians(45)):
                continue
            g0p = mu + ax * a.min()                         # 띠의 시작(끝 쪽)
            gap = g0p - end; along = gap @ tg; lat = abs(gap @ np.array([-tg[1], tg[0]]))
            if not (-0.05 < along < q["bridge_gap"]) or lat > 0.5 * max(along, 0.05) + 0.04:
                continue
            if best is None or along < best[0]:
                best = (along, idx[np.argsort(a)])
        if best is None:
            return False
        old = ln.get()
        Gs = Pw[best[1]]
        Cn = np.r_[ln.C, Gs[::max(1, len(Gs) // 15)]]
        ln.C = _smooth(_resample(Cn, q["node_ds"]))
        if not (self._shape_ok(ln.C) and self._order_ok() and not (self.L is not None and self.R is not None and self._seg_x(self.L.C, self.R.C))):
            ln.set(old)
            return False
        lab[best[1]] = sid
        return True

    def _near_takeover(self, Pw, lab, pose):
        q = self.q
        un = lab == 0
        if un.sum() < q["nt_min_pts"]:
            return
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        U = Pw[un]; Uc = self._to_car(U, pose)
        pr = cKDTree(U).query_pairs(q["clu_eps"], output_type="ndarray")
        A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(U), len(U))) if len(pr) else coo_matrix((len(U), len(U)))
        nc, cl = connected_components(A, directed=False)
        for c in range(nc):
            m = cl == c
            if m.sum() < q["nt_min_pts"]:
                continue
            G = Uc[m]
            # 선 모양: 길이 ≥ nt_len, 주축 방향이 차 진행과 35° 안, 두께(둘째 축 sd) ≤ 2.5 cm
            mu = G.mean(0); E, V = np.linalg.eigh(np.cov((G - mu).T))
            ax = V[:, 1]; ln = np.ptp((G - mu) @ ax)
            if ln < q["nt_len"] or math.sqrt(max(E[0], 0)) > 0.025:
                self.nt_log.append((self.t_pose, "shape", round(float(ln), 2), round(math.sqrt(max(E[0], 0)), 3), round(float(mu[0]), 2), round(float(mu[1]), 2))); continue
            best_side = None
            for side, ln_obj in ((1, self.L), (-1, self.R)):
                if ln_obj is None or len(ln_obj.C) < 3:
                    continue
                Gw_ = U[m]
                d, sp, bey = proj(Gw_, ln_obj.C)
                k = np.abs(bey) < 1e-6
                if k.sum() < 0.6 * len(Gw_):
                    continue
                Sn = _poly_s(ln_obj.C); sm = float(np.median(sp[k]))
                px = np.interp(sm, Sn, ln_obj.C[:, 0]); py = np.interp(sm, Sn, ln_obj.C[:, 1])
                j = int(np.clip(np.searchsorted(Sn, sm), 1, len(Sn) - 1)); tg = ln_obj.C[j] - ln_obj.C[j - 1]; tg /= max(np.linalg.norm(tg), 1e-9)
                nrm = np.array([-tg[1], tg[0]])
                d_car = float(nrm @ (pose[:2] - [px, py]))          # 차(뒷축) 의 그 선 기준 옆 위치
                dp = float(np.median(d[k]))
                # 띠가 기억 선과 나란한지 (주축 vs 접선 30° 안)
                axw = np.array([math.cos(pose[2]) * ax[0] - math.sin(pose[2]) * ax[1], math.sin(pose[2]) * ax[0] + math.cos(pose[2]) * ax[1]])
                if abs(axw @ tg) < math.cos(math.radians(30)):
                    continue
                # 차 쪽(같은 부호)으로 nt_gap 이상 안쪽, 그리고 차보다는 바깥(차 중심에서 12 cm 넘게)
                if np.sign(dp) == np.sign(d_car) and abs(dp) > q["nt_gap"] and abs(d_car) - abs(dp) > 0.12:
                    best_side = side
                    self.nt_log.append((self.t_pose, "cand", side, round(dp, 2), round(d_car, 2)))
                    break
                self.nt_log.append((self.t_pose, "gap", side, round(dp, 2), round(d_car, 2)))
            if best_side is None:
                continue
            side = best_side; ln_obj = self.L if side == 1 else self.R
            o = np.argsort(G[:, 0]); Gw = U[m][o]
            new = Line(_smooth(_resample(Gw[::max(1, len(Gw) // 15)], q["node_ds"])))
            old = ln_obj.C
            if side == 1: self.L = new
            else: self.R = new
            self.nt_log.append((self.t_pose, "take", side, round(float(mu[0]), 2), round(float(mu[1]), 2), self._order_ok(), self._shape_ok(new.C)))
            if not (self._order_ok() and self._shape_ok(new.C)):
                if side == 1: self.L.C = old
                else: self.R.C = old

    def _register(self, Pw, pose):
        """장면 맞춤: 이번 장면 점 전체를 기억 선에 맞게 작은 강체 변환(회전 + 이동)으로 옮김.
        인식 오차의 큰 몫은 장면 전체가 같이 돌고 밀리는 것(카메라 흔들림·바닥 기울기)이라 점마다가 아니라 장면째 고친다.
        기억 선과 겹치는 점만, 가까운 점에 무게, 큰 잔차는 줄임(Huber). 변환 크기에 사전 분포(0 중심)를 둬 과하게 안 움직임."""
        q = self.q
        lines = [ln.C for ln in (self.L, self.R) if ln is not None and len(ln.C) >= 3]
        if not lines:
            return Pw
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        piv = pose[:2] + np.array([c, s_]) * 0.6
        P = Pw.copy(); T = np.zeros(3)
        for it in range(3):
            best = np.full(len(P), np.inf); dd = np.zeros(len(P)); nn = np.zeros((len(P), 2)); ok = np.zeros(len(P), bool)
            for C in lines:
                d, _, bey = proj(P, C)
                dx, _, _ = proj(P + [1e-3, 0], C); dy, _, _ = proj(P + [0, 1e-3], C)
                g = np.c_[dx - d, dy - d] / 1e-3
                u = (np.abs(d) < best) & (np.abs(bey) < 1e-3) & (np.abs(d) < q["reg_gate"])
                best[u] = np.abs(d[u]); dd[u] = d[u]; nn[u] = g[u]; ok |= u
            if ok.sum() < 2 * q["min_pts_line"]:
                return Pw if it == 0 else P
            r = P[ok] - piv; perp = np.c_[-r[:, 1], r[:, 0]]
            A = np.c_[nn[ok], (nn[ok] * perp).sum(1)]
            rng_ = np.hypot(*(P[ok] - pose[:2]).T)
            w = 1.0 / (1.0 + (rng_ / 0.8) ** 2)
            hub = np.minimum(1.0, q["reg_hub"] / np.maximum(np.abs(dd[ok]), 1e-9)); w = w * hub
            sig = np.array([q["reg_sd_t"], q["reg_sd_t"], q["reg_sd_th"]])
            H = (A * w[:, None]).T @ A / q["reg_sd_pt"] ** 2 + np.diag(1 / sig ** 2)
            b = -(A * w[:, None]).T @ dd[ok] / q["reg_sd_pt"] ** 2
            x = np.linalg.solve(H, b) * (1.0 - q["reg_follow"] if it == 0 else 1.0)
            if it > 0: x *= 0.0
            T += x
            th = x[2]; ct, st = math.cos(th), math.sin(th)
            R0 = P - piv; P = piv + np.c_[ct * R0[:, 0] - st * R0[:, 1], st * R0[:, 0] + ct * R0[:, 1]] + x[:2]
            if abs(x[2]) < 1e-3 and np.hypot(*x[:2]) < 1e-3:
                break
        self.dbg_reg = T
        return P

    def _update_line(self, ln, P, pose, side=0):
        """선 꺾은선을 새 점으로 고침: 본 곳은 옆으로 당기고(blend), 끝 너머 점은 이어 붙임."""
        q = self.q
        if len(P) < q["min_pts_line"]:
            return False
        C = ln.C
        d, s, bey = proj(P, C)
        s_end = _poly_s(C)[-1]
        inside = (s <= s_end) & (s >= 0)
        # 1) 본 곳: 노드별 옆 보정 (5 cm 창 평균)
        if inside.sum() >= 3:
            Sn = _poly_s(C); dn = np.zeros(len(C)); wn = np.zeros(len(C))
            idx = np.clip(np.round(s[inside] / q["node_ds"]).astype(int), 0, len(C) - 1)
            np.add.at(dn, idx, d[inside]); np.add.at(wn, idx, 1.0)
            # 이웃 노드로 번지게 (2칸)
            ker = np.array([0.25, 0.5, 1.0, 0.5, 0.25])
            dn2 = np.convolve(dn, ker, "full")[2:2 + len(dn)]; wn2 = np.convolve(wn, ker, "full")[2:2 + len(wn)]
            off = np.where(wn2 > 0.5, dn2 / np.maximum(wn2, 1e-9), 0.0)
            if side and q["env"]:
                # 안쪽 끝(차로 가운데 쪽) 기준: 마디 앞뒤 env_win 안 점들의 옆 위치 중 차로 쪽 분위수.
                # 톱니(지그재그) 선은 톱니 끝을, 갈라지는 선은 차로에 가까운 갈래를 선으로 본다. 보통 선은 평균과 1 cm 안 차이.
                e = -side * d[inside]; si = s[inside]; o = np.argsort(si); si = si[o]; e = e[o]
                from tt02_lane_follow.lmt_fast import win_quant_nb
                a_si = np.ascontiguousarray(si, np.float64); a_e = np.ascontiguousarray(e, np.float64); a_S = np.ascontiguousarray(Sn, np.float64)
                qv = win_quant_nb(a_si, a_e, a_S, float(q["env_win"]), float(q["env_q"]), np.full(len(Sn), np.nan))
                if q["env_spread"] > 0:
                    # 톱니처럼 옆으로 넓게 퍼진 곳(10~90% 폭 > env_spread)만 안쪽 끝, 보통 선은 가운데값 (잡음이 선을 차로 안으로 끌지 않게)
                    q10 = win_quant_nb(a_si, a_e, a_S, float(q["env_win"]), 0.1, np.full(len(Sn), np.nan))
                    q90 = win_quant_nb(a_si, a_e, a_S, float(q["env_win"]), 0.9, np.full(len(Sn), np.nan))
                    q50 = win_quant_nb(a_si, a_e, a_S, float(q["env_win"]), 0.5, np.full(len(Sn), np.nan))
                    qv = np.where((q90 - q10) > q["env_spread"], qv, q50)
                ok = np.isfinite(qv); off[ok] = -side * qv[ok]
            off = off * q["blend"]
            T = np.gradient(C, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
            N = np.c_[-T[:, 1], T[:, 0]]
            C = C + N * off[:, None]
        # 2) 끝 너머: 끝에서부터 한 걸음(ext_step)씩 앞으로. 걸음마다 지금 방향 ±turn_node 안의 점 중
        #    가장 곧게 이어지는 갈래(각도가 가장 작은 무리)만 평균해 이어 붙임. 갈라지는 선(합류·옆 차로)은 안 따라감.
        ext = (s > s_end - 1e-6) & (bey > 0)
        if ext.sum() >= 2:
            Pe = P[ext]; used = np.zeros(len(Pe), bool); new = []
            last = C[-1].copy(); u0 = C[-1] - C[-2]; u0 = u0 / max(np.linalg.norm(u0), 1e-9)
            st = q["ext_step"]
            k_end = float(np.clip(_end_curv(C, 0.2), -q["k_ext_max"], q["k_ext_max"])) if q["ext_curv"] else 0.0
            for _ in range(40):
                v = Pe - last; r = np.hypot(*v.T)
                ang = np.arctan2(u0[0] * v[:, 1] - u0[1] * v[:, 0], v @ u0)
                cand = (~used) & (r > 0.3 * st) & (r < 1.6 * st) & (np.abs(ang) < q["turn_node"])
                if cand.sum() < 2:
                    break
                a_exp = 0.5 * k_end * st                                   # 끝 곡률대로 이어질 때의 각
                if side and q["env"]:
                    # 안쪽 끝: 후보 점들의 (끝 곡률대로 돈) 진행 방향 기준 옆 위치 중 차로 쪽 분위수 -> 톱니 끝·안쪽 갈래
                    ue = np.array([math.cos(a_exp) * u0[0] - math.sin(a_exp) * u0[1], math.sin(a_exp) * u0[0] + math.cos(a_exp) * u0[1]])
                    ne = np.array([-ue[1], ue[0]])
                    lat = (v[cand] @ ne); alo = (v[cand] @ ue)
                    lt = -side * np.quantile(-side * lat, q["env_q"])
                    c = last + ue * float(alo.mean()) + ne * lt
                    g = cand
                else:
                    a0 = ang[cand][np.argmin(np.abs(ang[cand] - a_exp))]
                    g = cand & (np.abs(ang - a0) < q["branch_tol"])
                    if g.sum() < 2:
                        break
                    c = Pe[g].mean(0)
                used |= g | ((r < 1.0 * st) & (~used))
                w = c - last; Lw = np.linalg.norm(w)
                if Lw < 0.3 * st:
                    break
                new.append(c); last = c; u0 = 0.5 * u0 + 0.5 * w / Lw; u0 /= np.linalg.norm(u0)
            if new:
                C = np.r_[C, np.array(new)]
        C = _smooth(_resample(C, q["node_ds"]))
        # 3) 차 뒤 오래된 부분 자르기
        Pc = self._to_car(C, pose)
        keep = Pc[:, 0] > -q["mem_back"]
        if keep.sum() >= 2:
            first = np.argmax(keep); C = C[first:]
        ln.C = C; ln.n_seen += 1
        return True

    def _prune(self, ln, pose):
        if ln is None:
            return None
        Pc = self._to_car(ln.C, pose)
        keep = Pc[:, 0] > -self.q["mem_back"]
        if keep.sum() < 2:
            return None
        ln.C = ln.C[np.argmax(keep):]
        return ln

    @staticmethod
    def _seg_x(A, B):
        """꺾은선 A 의 선분과 B 의 선분이 하나라도 교차하면 True (A is B 면 이웃 아닌 선분끼리)"""
        if len(A) < 2 or len(B) < 2:
            return False
        p = A[:-1][:, None, :]; r = (A[1:] - A[:-1])[:, None, :]
        q_ = B[:-1][None, :, :]; s = (B[1:] - B[:-1])[None, :, :]
        rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
        qp = q_ - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
            u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
        hit = (np.abs(rxs) > 1e-12) & (t > 1e-6) & (t < 1 - 1e-6) & (u > 1e-6) & (u < 1 - 1e-6)
        if A is B:
            i, j = np.indices(hit.shape); hit &= np.abs(i - j) > 1
        return bool(hit.any())

    def _shape_ok(self, C):
        """테이프 선이 될 수 있는 모양인지: 한 마디(4 cm) 꺾임 ≤ turn_node, 전체 꺾임 합 ≤ turn_total, 스스로 교차 없음"""
        q = self.q
        if len(C) < 3:
            return True
        D = np.diff(C, axis=0); a = np.unwrap(np.arctan2(D[:, 1], D[:, 0])); da = np.abs(np.diff(a))
        win = np.convolve(da, np.ones(3), "valid") if len(da) >= 3 else da
        if da.max() > q["turn_node"] or da.sum() > q["turn_total"] or win.max() > q["turn_win"]:
            return False
        return not self._seg_x(C, C)

    def _order_ok(self):
        """왼선이 오른선의 왼쪽, 폭 범위 안인지 (겹치는 곳에서)"""
        q = self.q
        if self.L is None or self.R is None:
            return True
        d, s, bey = proj(self.L.C, self.R.C)
        m = np.abs(bey) < 0.01
        if m.sum() < 3:
            return True
        w = d[m]
        return (np.median(w) > q["w_min"]) and (w.min() > q["w_hard"]) and (np.median(w) < q["w_max"] + 0.3)

    def _end_widths(self, Ls, Rs):
        """한 선이 끝난 너머의 가상 선 폭: 그 선이 끝나는 곳에서 잰 실제 폭 (두 선을 다 아는 마지막 곳).
        재지 못하면 w_virt. 범위 [w_lo, w_hi] 로 제한."""
        q = self.q
        out = []
        for A, B, sgn in ((Rs, Ls, -1.0), (Ls, Rs, 1.0)):     # (끝나는 선, 기준 선)
            d, s, bey = proj(A, B)
            ok = np.abs(bey) < 0.01
            if q.get("w_from_end", True) and ok.sum() >= 3:
                idx = np.where(ok)[0][-3:]
                w = float(np.median(sgn * d[idx]))
                out.append(min(max(w, q["w_lo"]), q["w_hi"]))
            else:
                out.append(q["w_virt"])
        return out[0], out[1]

    # ---------------------------------------------------------------- 후보 길
    def _plan(self, pose_now, v):
        q = self.q
        Ls = self._to_car(self.L.C, pose_now) if self.L is not None else None
        Rs = self._to_car(self.R.C, pose_now) if self.R is not None else None
        # 이미 낸 명령(지연 중)을 반영한 앞으로의 바퀴 각: 지금 실제 각 d_act, 지연 동안 기록 명령
        d1s = np.linspace(-q["d_right"], q["d_left"], q["n_d1"])
        d2s = np.linspace(-q["d_right"], q["d_left"], q["n_d2"])
        D1, D2 = np.meshgrid(d1s, d2s, indexing="ij"); D1 = D1.ravel(); D2 = D2.ravel()
        nC = len(D1)
        vv = max(v, 0.15)
        T = q["h_dist"] / vv; nst = int(T / q["dt"]) + 1
        x = np.zeros(nC); y = np.zeros(nC); h = np.zeros(nC); d = np.full(nC, self.d_act)
        t0 = self.t_pose
        traj = np.zeros((nst, nC, 3)); dl = np.zeros((nst, nC))
        for k in range(nst):
            t = t0 + k * q["dt"]
            ta = t - q["t_dead"]                     # 바퀴에 걸리는 명령의 발행 시각
            if ta < t0:
                dc = np.full(nC, self._cmd_at(ta))
            else:
                dc = np.where(ta - t0 < q["t1"], D1, D2)
            d = d + min(1.0, q["dt"] / q["t_lag"]) * (dc - d)
            x = x + vv * np.cos(h) * q["dt"]; y = y + vv * np.sin(h) * q["dt"]; h = h + vv * np.tan(d) / q["wb"] * q["dt"]
            traj[k, :, 0] = x; traj[k, :, 1] = y; traj[k, :, 2] = h; dl[k] = d
        # 네 바퀴 (앞 좌/우, 뒤 좌/우) 위치
        c, s = np.cos(traj[..., 2]), np.sin(traj[..., 2])
        W = []
        for fx, hy in ((q["wb"], q["track_f"] / 2), (q["wb"], -q["track_f"] / 2), (0.0, q["track_r"] / 2), (0.0, -q["track_r"] / 2)):
            W.append(np.stack([traj[..., 0] + c * fx - s * hy, traj[..., 1] + s * fx + c * hy], -1))
        W = np.stack(W, 2)                            # (nst, nC, 4, 2)
        ev = q["ev_every"]
        if ev > 1:                                    # 바퀴 판정은 ev 걸음마다 (0.4 m/s x 0.06 s x 2 = 4.8 cm 간격)
            W = W[::ev]; traj_full = traj; traj = traj[::ev]; nst = W.shape[0]
        flat = W.reshape(-1, 2)
        thr = 0.010 + q["tire_half"]                   # 테이프 반폭 + 타이어 반폭 (공식: 이 넘게 밖이면 이탈)
        big = 9.0
        mL = np.full(len(flat), big); mR = np.full(len(flat), big); knownL = np.zeros(len(flat), bool); knownR = np.zeros(len(flat), bool)
        if Ls is not None and len(Ls) >= 2:
            dL_, sL_, bL = proj(flat, Ls); knownL = np.abs(bL) < 0.02
            mL = np.where(knownL, -dL_ - thr, big)      # 왼선의 오른쪽에 있어야 (d<0)
        if Rs is not None and len(Rs) >= 2:
            dR_, sR_, bR = proj(flat, Rs); knownR = np.abs(bR) < 0.02
            mR = np.where(knownR, dR_ - thr, big)
        # 한쪽 선만 아는 곳: 다른 쪽은 그 선에서 기대 폭(w_virt, 직선 폭보다 약간 좁게 = 안전 쪽)만큼 떨어진 가상 선
        if Ls is not None and len(Ls) >= 2 and Rs is not None and len(Rs) >= 2:
            onlyL = knownL & ~knownR; onlyR = knownR & ~knownL
            wR, wL = self._end_widths(Ls, Rs)
            mR = np.where(onlyL, wR + dL_ - thr, mR)
            mL = np.where(onlyR, wL - dR_ - thr, mL)
        elif Ls is not None and len(Ls) >= 2:
            mR = np.where(knownL, q["w_virt"] + dL_ - thr, mR)
        elif Rs is not None and len(Rs) >= 2:
            mL = np.where(knownR, q["w_virt"] - dR_ - thr, mL)
        # 본 선(기억 포함)은 넘으면 안 되는 벽, 가상 선은 '될 수 있으면 지킴'(virt_slack 만큼은 넘어도 진행으로 침)
        mLr = np.where(knownL, mL, big) if not q["virt_hard"] else mL
        mRr = np.where(knownR, mR, big) if not q["virt_hard"] else mR
        mL = mL.reshape(nst, nC, 4); mR = mR.reshape(nst, nC, 4)
        mLr = mLr.reshape(nst, nC, 4); mRr = mRr.reshape(nst, nC, 4)
        kn = (knownL | knownR).reshape(nst, nC, 4).all(2)       # 이 시점 네 바퀴 모두 어느 선이든 보이는 곳
        m_all = np.minimum(mL, mR).min(2)
        m_real = np.minimum(mLr, mRr).min(2)
        m = np.minimum(m_real, m_all + (0.0 if q["virt_hard"] else q["virt_slack"]))   # 진행·이탈 판단용
        # 진행 거리: 첫 이탈 전까지 + 아는 구간 안
        step_len = vv * q["dt"] * max(1, q["ev_every"])
        bad = (m < 0) & kn
        first_bad = np.where(bad.any(0), bad.argmax(0), nst)
        known_len = kn.sum(0)
        prog = np.minimum(first_bad, nst) * step_len
        reach = np.minimum(known_len, nst) * step_len           # 알려진 길이 (대략)
        need = np.max(np.minimum(first_bad, known_len)) * step_len
        # 여유 점수: 아는 곳에서 m_cap 으로 자른 최소 여유의 거리 가중 평균 (가까운 곳 더 중요)
        wk = np.exp(-np.arange(nst) * step_len / 0.8)[:, None] * kn
        mc = np.clip(np.where(kn, m, q["m_cap"]), -0.2, q["m_cap"])
        msc = (mc * wk).sum(0) / np.maximum(wk.sum(0), 1e-9)
        mmin = np.where(kn, m, big).min(0)
        # 가운데 쪽 선호(아주 약하게): 양쪽 여유 차이
        bal = np.abs(np.where(kn, mL.min(2) - mR.min(2), 0.0)).sum(0) / np.maximum(kn.sum(0), 1)
        J = (q["w_prog"] * np.maximum(need - np.minimum(prog, need), 0.0) / max(need, 0.1)
             - msc / q["m_cap"] + q["w_centre"] * np.minimum(bal, 0.3) / 0.3
             + q["w_smooth"] * np.abs(D1 - self.last) / 0.3 + q["w_end"] * np.abs(D2 - D1) / 0.6
             + q["w_eff"] * (D1 ** 2 + D2 ** 2) / 0.33 ** 2)
        b = int(np.argmin(J))
        self.dbg = dict(need=need, prog=float(prog[b]), mmin=float(mmin[b]), d1=float(D1[b]), d2=float(D2[b]), J=float(J[b]),
                        traj=traj[:, b, :2], cand=np.c_[D1, D2, prog, mmin, msc, bal, J])
        return float(D1[b])

    # ---------------------------------------------------------------- 한 장면
    def step(self, pts, t_img, t_now, v_meas, v_set=None):
        q = self.q
        v = max(float(v_meas), 0.0)
        self._advance(t_now, v)
        pose_img = self._pose_at(t_img)
        P = np.asarray(pts, float).reshape(-1, 2)
        Pw = self._to_world(P, pose_img) if len(P) else np.zeros((0, 2))
        if self.L is None and self.R is None:
            if len(P) and self._init_lines(P, pose_img):
                self.mode = "init_ok"; self.t_seen = t_now
        elif len(Pw):
            if q.get("reg", True):
                Pw = self._register(Pw, pose_img)
            # 기억 선 끝이 카메라가 보는 곳(이번 장면 가장 가까운 점)보다 뒤에 있으면, 테이프는 끊기지 않으므로
            # 끝 곡률대로 시야 안까지 '임시로' 이어 둔다 -> 그 앞 점이 다시 이 선에 붙을 수 있다. 점이 붙지 않은 임시 부분은 아래에서 지운다.
            prov = {}
            if q.get("gap_fill", 0) > 0 and len(P):
                x_near = float(np.percentile(P[:, 0], 2))
                for sid, ln in ((1, self.L), (-1, self.R)):
                    if ln is None or len(ln.C) < 3 or _poly_s(ln.C)[-1] < 0.15:
                        continue
                    xe = self._to_car(ln.C[-1:], pose_img)[0, 0]
                    need = x_near + 0.10 - xe
                    other = self.R if sid == 1 else self.L
                    if 0.02 < need <= q["gap_fill"] and other is not None and len(other.C) >= 3:
                        # 차로 두 선은 나란하다(폭 일정). 다른 선이 더 앞까지 알려져 있으면, 이 선의 끝에서 잰 폭만큼
                        # 다른 선을 옆으로 옮긴 곡선을 이 선의 임시 연장으로 쓴다 (끝 곡률 외삽은 코너 출구에서 틀림).
                        B = other.C; dB, sB, bB = proj(ln.C[-3:], B)
                        if np.all(np.abs(bB) < 1e-6):
                            w = float(np.clip(np.median(np.abs(dB)), q["w_lo"], q["w_hi"]))
                            SB = _poly_s(B); jb = int(np.searchsorted(SB, float(sB[-1]))) + 1
                            if jb < len(B) - 1:
                                T = np.gradient(B, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
                                Nl = np.c_[-T[:, 1], T[:, 0]]                       # B 의 왼쪽 법선
                                sgn = -1.0 if sid == -1 else 1.0                      # 이 선이 오른선이면 B(왼선)의 오른쪽
                                # 다른 선의 곡률 k 에서 옆으로 w 옮긴 곡선의 반경 비 = 1 - sgn w k. 0.5 아래면(뾰족해짐) 그 앞은 안 씀
                                hB = np.unwrap(np.arctan2(T[:, 1], T[:, 0])); kB = np.gradient(hB) / np.maximum(np.gradient(SB), 1e-6)
                                okk = (1.0 - sgn * w * kB[jb:]) > 0.5
                                nb = int(np.argmin(okk)) if not okk.all() else len(okk)
                                ext = (B[jb:] + sgn * w * Nl[jb:])[:nb]
                                ext = ext[self._to_car(ext, pose_img)[:, 0] > self._to_car(ln.C[-1:], pose_img)[0, 0] + 0.02]
                                # 옆으로 옮긴 곡선은 다른 선의 굽은 반경이 폭보다 작으면 꼬인다(뾰족점) -> 모양 검사를 통과할 때만 씀
                                if len(ext) >= 2 and self._shape_ok(np.vstack([ln.C, ext])):
                                    n0 = len(ln.C); s0_ = float(_poly_s(ln.C)[-1]); ln.C = np.vstack([ln.C, ext]); prov[sid] = (n0, ln, s0_)
            lab, _ = self._assign(Pw, pose_img, {k_: v_[2] for k_, v_ in prov.items()})
            for sid, (n0, ln, _s0) in prov.items():
                Pm = Pw[lab == sid]
                s_ok = -1.0
                if len(Pm):
                    d_, s_, b_ = proj(Pm, ln.C); m_ = (np.abs(d_) < q["g0"] + 0.5 * q["k_unc"] * np.maximum(s_ - _s0, 0) ** 2) & (np.abs(b_) < 1e-6)
                    if m_.any(): s_ok = float(s_[m_].max())
                Sx = _poly_s(ln.C); keep = max(n0, int(np.searchsorted(Sx, s_ok)))
                ln.C = ln.C[:keep]
            nL = int((lab == 1).sum()); nR = int((lab == -1).sum())
            L0 = None if self.L is None else self.L.C.copy(); R0 = None if self.R is None else self.R.C.copy()
            if self.L is not None and nL:
                self._update_line(self.L, Pw[lab == 1], pose_img, 1)
                if not self._shape_ok(self.L.C): self.L.C = L0; nL = 0
            if self.R is not None and nR:
                self._update_line(self.R, Pw[lab == -1], pose_img, -1)
                if not self._shape_ok(self.R.C): self.R.C = R0; nR = 0
            if not self._order_ok() or (self.L is not None and self.R is not None and self._seg_x(self.L.C, self.R.C)):                    # 순서·폭이 깨지면 이번 고침을 버림
                if L0 is not None: self.L.C = L0
                if R0 is not None: self.R.C = R0
                nL = nR = 0
            # 끊긴 틈 잇기: 선 끝 앞 bridge_gap 안에서 시작하고, 끝 방향과 45° 안으로 나란한 긴 띠(배정 안 된 덩어리)는
            # 같은 선이 잠깐 안 보였던 것(먼 테이프 놓침)으로 보고 잇는다. 짧은 조각·굵은 덩어리·방향 다른 띠는 안 잇는다.
            if q["bridge"]:
                for sid in (1, -1):
                    if self._bridge(sid, Pw, lab, pose_img):
                        self.nt_log.append((t_now, "bridge", sid))
                        if sid == 1: nL = max(nL, 1)
                        else: nR = max(nR, 1)
            # 더 가까운 선이 먼저: 차와 기억 선 사이에 긴 노란 띠(배정 안 된 덩어리)가 있으면, 차로 선은 그것이다.
            # (차에서 옆으로 처음 만나는 노란 선이 그쪽 차로 선 — 기억이 옆 차로 선으로 잘못 옮겨 간 경우를 바로잡음)
            if q["near_take"]:
                self._near_takeover(Pw, lab, pose_img)
            # 한 선을 잃었으면 다른 선에서 기대 폭 근처의 남은 점으로 다시 잡기
            un = Pw[lab == 0]
            for sid in (1, -1):
                ln = self.L if sid == 1 else self.R; other = self.R if sid == 1 else self.L
                if (ln is None or len(ln.C) < 3) and other is not None and len(un) >= q["min_pts_line"]:
                    d, s, bey = proj(un, other.C)
                    m = (np.abs(bey) < 0.02) & (np.abs(d * sid - q["w0"]) < 0.12)
                    if m.sum() >= q["min_pts_line"]:
                        cand = un[m]; ss = s[m]; o = np.argsort(ss); cand = cand[o]
                        nl = Line(_smooth(cand[::max(1, len(cand) // 12)])); self.nt_log.append((t_now, "reacq", sid))
                        if sid == 1: self.L = nl
                        else: self.R = nl
                        if not self._order_ok():
                            if sid == 1: self.L = None
                            else: self.R = None
            if nL + nR > 0:
                self.t_seen = t_now
            elif t_now - (self.t_seen or t_now) > q["reinit_hold"] and len(P):
                # 기억과 맞는 점이 한동안 없음 = 기억이 틀렸을 수 있음 -> 이번 장면에서 두 선을 새로 잡아 봄 (잡히면 바꿈)
                Lk, Rk = self.L, self.R
                if self._init_lines(P, pose_img, strict=True):
                    nL = nR = 1; self.t_seen = t_now; self.nt_log.append((t_now, "reinit"))
                else:
                    self.L, self.R = Lk, Rk
            self.mode = "both" if (nL and nR) else ("left_only" if nL else ("right_only" if nR else "hold"))
        self.L = self._prune(self.L, self.pose); self.R = self._prune(self.R, self.pose)
        # 선이 오래(1 s) 안 보이고 기억도 없으면 멈춤
        if (self.L is None and self.R is None) or self.t_seen is None or t_now - self.t_seen > 1.0:
            self.mode = "lost"
            self.cmd_t.append(t_now); self.cmd_d.append(self.last)
            return self.last, 0.0, dict(mode=self.mode)
        d = self._plan(self.pose, v)
        d = float(np.clip(d, -q["d_right"], q["d_left"]))
        self.cmd_t.append(t_now); self.cmd_d.append(d)
        while len(self.cmd_t) > 2 and self.cmd_t[1] < t_now - 2.0:
            self.cmd_t.pop(0); self.cmd_d.pop(0)
        self.last = d
        return d, (q["v_set"] if v_set is None else v_set), dict(mode=self.mode, **self.dbg)
