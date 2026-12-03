"""새 추적기 후보 (2026-11-30). 실차 LaneEstimator 와 같은 입출력:
    propagate(dx, dy, dyaw), update(pts, t) -> (params[e0,psi0,k0,k1], mode), .w (선 사이 폭)
그래서 제어(PurePursuit)는 손대지 않고 추적기만 바꿔 끼울 수 있다.

  가 cluster : 점을 먼저 "선 덩어리"로 묶는다. 덩어리의 가까운 쪽 끝만 보고 왼/오를 정하고,
               맞출 때는 덩어리 전체(휘어 나가는 먼 부분 포함)를 쓴다.  -> 코너 입구의 휜 점을 버리지 않음
  나 multihyp: 실차 추적기는 그대로 두고, 시작 가설을 곡률 여러 개(직진/좌/우 여러 단계)로 늘려
               점이 가장 많이 맞는 가설에서 출발한다.
  다 kalman  : 가와 같은 방법으로 점을 고른 뒤, 평균 내기(EMA) 대신 칼만 필터로 합친다.
               맞춤 결과가 얼마나 믿을 만한지(점 수·길이)에 따라 새 값을 얼마나 믿을지 자동으로 정함.
숫자는 eval.yaml trackers: 에 둔다.
"""
import os
import math
import numpy as np
from scipy.spatial import cKDTree


def clusters(P, r, min_n, min_span):
    """반경 r 안으로 이어진 점끼리 한 덩어리 (union-find)"""
    n = len(P)
    if n == 0:
        return []
    par = np.arange(n)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i, j in cKDTree(P).query_pairs(r):
        a, b = find(i), find(j)
        if a != b:
            par[a] = b
    roots = np.array([find(i) for i in range(n)])
    out = []
    for rt in np.unique(roots):
        idx = np.nonzero(roots == rt)[0]
        if len(idx) < min_n:
            continue
        Q = P[idx]
        span = np.linalg.norm(Q.max(0) - Q.min(0))
        if span >= min_span:
            out.append(Q)
    return out


class ClusterTracker:
    """가 (kalman=False) / 다 (kalman=True)"""

    def __init__(self, LC, c, kalman=False):
        self.LC = LC; q = c["trackers"]; self.q = q
        self.w = c["estimator"]["lane_width"]; self.w0 = self.w
        self.p = np.zeros(4); self.t_last = None; self.lost = False; self.mode = "init"
        self.kalman = kalman
        self.Pcov = np.diag(q["kf_P0"]) ** 2
        self.t_prev = None
        self.prefer = None

    def propagate(self, dx, dy, dyaw):
        self.p = self.LC.transform_model(self.p, dx, dy, dyaw)
        if not np.all(np.isfinite(self.p)):
            self.p = np.zeros(4)
        if self.kalman:
            d = math.hypot(dx, dy)
            self.Pcov = self.Pcov + np.diag(np.array(self.q["kf_Q_per_m"]) * max(d, 1e-3)) ** 2

    def _assoc(self, cls):
        """덩어리마다 가까운 쪽 점들이 예측 가운데선에서 얼마나 떨어졌나 -> 왼/오 후보"""
        LC = self.LC; q = self.q
        C, psi = LC.LaneModel.samples(self.p)
        gate = q["gate_assoc_lost"] if (self.lost or self.mode == "init") else q["gate_assoc"]
        best = {1: None, -1: None}
        for Q in cls:
            r = np.hypot(Q[:, 0], Q[:, 1])
            near = Q[r <= np.quantile(r, q["near_frac"])]
            d, _ = LC.signed_dist(near, C, psi)
            dc = float(np.median(d))
            side = 1 if dc > 0 else -1
            err = abs(abs(dc) - self.w / 2)
            if err > gate:
                continue
            # 같은 쪽 후보가 여럿이면 예상 자리(±w/2)에 가까운 것, 비슷하면 차에 가까운 것
            key = err + q["near_weight"] * float(r.min())
            if best[side] is None or key < best[side][0]:
                best[side] = (key, Q)
        return best

    def _fit(self, P, sd, p0):
        LC = self.LC; q = self.q
        pw = np.array(q["prior_w"])
        p = LC.fit_to_points(p0, P, sd, self.w, iters=8, prior=p0.copy(), prior_w=pw)
        C, psi = LC.LaneModel.samples(p)
        d, _ = LC.signed_dist(P, C, psi)
        res = d - sd * self.w / 2
        k = np.abs(res) < q["trim_m"]
        if k.sum() >= q["min_pts"] and k.sum() < len(P):
            P, sd = P[k], sd[k]
            p = LC.fit_to_points(p, P, sd, self.w, iters=4, prior=p0.copy(), prior_w=pw)
            C, psi = LC.LaneModel.samples(p)
            d, _ = LC.signed_dist(P, C, psi)
            res = d - sd * self.w / 2
        return p, P, sd, res

    def _meas_cov(self, p, P, sd, res):
        """맞춤 결과의 불확실성 = (J^T J)^-1 * 잔차분산 (가우스-뉴턴 표준 근사)"""
        LC = self.LC
        eps = np.array([1e-4, 1e-4, 1e-3, 1e-3])
        def r(qq):
            C, psi = LC.LaneModel.samples(qq)
            d, _ = LC.signed_dist(P, C, psi)
            return d - sd * self.w / 2
        r0 = r(p)
        J = np.stack([(r(p + e) - r0) / eps[k] for k, e in enumerate(np.diag(eps))], 1)
        s2 = max(float(np.mean(res ** 2)), self.q["kf_meas_floor_m"] ** 2)
        return np.linalg.pinv(J.T @ J + 1e-6 * np.eye(4)) * s2

    def update(self, pts, t):
        LC = self.LC; q = self.q
        mode = None
        if pts is not None and len(pts) >= q["min_pts"]:
            if self.lost:
                self.p = np.zeros(4); self.w = self.w0     # 놓쳤으면 "차 앞 곧은 차로"에서 다시 시작
            cls = clusters(pts, q["cluster_r"], q["min_pts"], q["min_span"])
            best = self._assoc(cls)
            useL, useR = best[1] is not None, best[-1] is not None
            if useL or useR:
                parts = [(best[s][1], s) for s in (1, -1) if best[s] is not None]
                P = np.vstack([Q for Q, _ in parts]); sd = np.concatenate([np.full(len(Q), float(s)) for Q, s in parts])
                newp, P, sd, res = self._fit(P, sd, self.p.copy())
                if not np.all(np.isfinite(newp)):          # 맞춤 발산: 이번 장면은 측정 없음으로 처리
                    useL = useR = False
            if useL or useR:
                newp[2] = np.clip(newp[2], -q["k_abs_max"], q["k_abs_max"]); newp[3] = np.clip(newp[3], -3.0, 3.0)
                if useL and useR:
                    C3, psi3 = LC.LaneModel.samples(newp)
                    d3, _ = LC.signed_dist(P, C3, psi3)
                    wl = np.median(d3[sd > 0]); wr = -np.median(d3[sd < 0])
                    self.w = 0.9 * self.w + 0.1 * float(np.clip(wl + wr, *q["w_clip"]))
                    mode = "both"
                else:
                    mode = "left_only" if useL else "right_only"
                if self.kalman and self.t_last is not None and not self.lost:
                    try:
                        Rm = self._meas_cov(newp, P, sd, res)
                        if not np.all(np.isfinite(Rm)):
                            raise np.linalg.LinAlgError
                    except np.linalg.LinAlgError:
                        Rm = np.diag(self.q["kf_P0"]) ** 2     # 불확실성 계산 실패 -> 이번 측정은 약하게만 반영
                    Kg = self.Pcov @ np.linalg.inv(self.Pcov + Rm)
                    self.p = self.p + Kg @ (newp - self.p)
                    self.Pcov = (np.eye(4) - Kg) @ self.Pcov
                elif self.t_last is None or self.lost or self.kalman:
                    self.p = newp; self.Pcov = np.diag(q["kf_P0"]) ** 2
                else:
                    self.p = q["ema"] * newp + (1 - q["ema"]) * self.p
        if not np.all(np.isfinite(self.p)):      # 맞춤이 발산하면 놓친 것으로 보고 다시 시작
            self.p = np.zeros(4); self.Pcov = np.diag(q["kf_P0"]) ** 2; mode = None; self.t_last = None
        if mode is not None:
            self.mode = mode; self.t_last = t; self.lost = False
        else:
            if self.t_last is None or t - self.t_last > q["hold_s"]:
                self.lost = True; self.mode = "lost"
            else:
                self.mode = "hold"
        return self.p.copy(), self.mode


def make_multihyp(LC, c):
    q = c["trackers"]
    base = LC.LaneEstimator(LC.LaneParams(lane_width=c["estimator"]["lane_width"], gate=c["estimator"]["gate"],
                                          hold_s=c["estimator"]["hold_s"]))
    orig = base.update
    ks = np.array(q["mh_k_sweep"])

    def update(pts, t):
        if pts is not None and len(pts) >= base.p.min_pts:
            if base.lost:
                base.m.p = np.zeros(4)
            e0, psi0, k0, k1 = base.m.p
            gate = base.p.gate_lost if (base.lost or base.mode == "init") else base.p.gate
            best = None
            for hyp in [base.m.p] + [np.array([e0, psi0, k, 0.0]) for k in ks]:
                C, psi = LC.LaneModel.samples(hyp)
                d, sidx = LC.signed_dist(pts, C, psi)
                n = int(((np.abs(np.abs(d) - base.w / 2) < gate) & (sidx > 0.5)).sum())
                if best is None or n > best[0] + q["mh_margin"]:
                    best = (n, hyp)
            base.m.p = np.array(best[1], float)
        return orig(pts, t)
    base.update = update
    return base


def arc_offset(pts, e0, psi0, k):
    """곡률 k로 일정한 원호(또는 직선) 가운데선에서 점까지 부호 거리(왼쪽 +). 해석식이라 빠름.
    가설 고르기(점 세기)에만 쓰고, 실제 맞춤은 기존 fit_to_points 그대로."""
    x, y = pts[:, 0], pts[:, 1] - e0
    if abs(k) < 1e-6:
        return -x * math.sin(psi0) + y * math.cos(psi0)
    R = 1.0 / k
    cx, cy = -R * math.sin(psi0), R * math.cos(psi0)
    r = np.hypot(x - cx, y - cy)
    return np.sign(k) * (abs(R) - r)


def make_multihyp_fast(LC, c):
    """나와 같은 생각, 계산만 줄임: 가설 점수를 원호 해석식 + 점 일부(최대 mh_n_score개)로 계산"""
    q = c["trackers"]
    base = LC.LaneEstimator(LC.LaneParams(lane_width=c["estimator"]["lane_width"], gate=c["estimator"]["gate"],
                                          hold_s=c["estimator"]["hold_s"]))
    orig = base.update
    ks = np.array(q["mh_k_sweep"])
    nsc = int(q.get("mh_n_score", 200))

    def update(pts, t):
        if pts is not None and len(pts) >= base.p.min_pts:
            if base.lost:
                base.m.p = np.zeros(4)
            e0, psi0, k0, k1 = base.m.p
            gate = base.p.gate_lost if (base.lost or base.mode == "init") else base.p.gate
            P = pts if len(pts) <= nsc else pts[np.linspace(0, len(pts) - 1, nsc).astype(int)]
            # 지금 곡선(k1 포함)은 원래 방식으로 한 번만 계산
            C, psi = LC.LaneModel.samples(base.m.p)
            d, sidx = LC.signed_dist(P, C, psi)
            best = (int(((np.abs(np.abs(d) - base.w / 2) < gate) & (sidx > 0.5)).sum()), base.m.p)
            # 좌우 지키기: 지금 곡선 기준으로 왼쪽이던 점은 가설에서도 왼쪽이어야 셈 (바깥 선 하나만 보일 때
            # 급한 곡률 가설이 그 선을 반대쪽 선으로 착각해 차로를 통째로 옮기는 것을 막음. 시뮬 11-30 BR 코너에서 확인)
            keep = bool(q.get("mh_keep_side", True)) and not (base.lost or base.mode == "init")
            side_prev = np.sign(d)
            for k in ks:
                dk = arc_offset(P, e0, psi0, k)
                hit = np.abs(np.abs(dk) - base.w / 2) < gate
                if keep:
                    # 좌우 지키기 예외 (11-30 녹화 hi_3 8.8~11 s: 지키기 때문에 다시 보인 반대쪽 선을 못 받아 한쪽만 추적):
                    # 이 가설로 양쪽 선이 모두 충분히 맞으면 두 선 근거가 더 강하므로 좌우가 바뀌어도 받아들임.
                    mp = base.p.min_pts * len(P) / max(len(pts), 1)
                    both = ((hit & (dk > 0)).sum() >= mp) and ((hit & (dk < 0)).sum() >= mp)
                    if not (both and q.get("mh_keep_side_both_ok", True)):
                        hit &= np.sign(dk) == side_prev
                n = int(hit.sum())
                # 지금 곡선보다 확실히 나을 때만 바꿈 (비율 mh_rel + 개수 mh_margin). 옆 도로 선 같은 잡음에 끌려가는 것 방지
                if n > best[0] * (1 + q.get("mh_rel", 0.0)) + q["mh_margin"] * len(P) / max(len(pts), 1):
                    best = (n, np.array([e0, psi0, k, 0.0]))
            base.m.p = np.array(best[1], float)
        return orig(pts, t)
    base.update = update
    if q.get("dl_enable", False):
        base.update = make_one_side_pick(LC, base, update, q)
    if q.get("cx_enable", False):
        base.update = make_cross_reject(LC, base, base.update, q)
    if q.get("sf_enable", False):
        base.update = make_flip_guard(LC, base, base.update, q)
    if q.get("th_enable", False):
        base.update = make_turn_hint(LC, base, base.update, q)
    return base


def make_flip_guard(LC, base, inner_update, q):
    """12-01 후보 1 "좌우 뒤집힘 금지": 한쪽 선만 보이다가 반대쪽 선만 보이는 상태로 바뀌면서 차로 가운데가
    폭의 sf_jump 배 넘게 튀면 = 같은 선을 반대쪽 선으로 착각했을 가능성 -> 이번 장면은 받지 않고 이전 곡선(odom 으로 옮긴 것)을 씀.
    sf_frames 장면 넘게 계속되면 진짜로 바뀐 것으로 보고 받음. 시뮬 진단: 갈림 입구 s 12.66 실패가 이 모양."""
    jump = q.get("sf_jump", 0.3); nmax = int(q.get("sf_frames", 6))
    st = dict(n=0); base.sf_count = 0

    def update(pts, t):
        p_prev = base.m.p.copy(); mode_prev = base.mode
        lp, mode = inner_update(pts, t)
        flip = {mode_prev, mode} == {"left_only", "right_only"}
        if q.get("sf_any", False) and mode_prev not in ("hold", "lost", "init") and mode not in ("hold", "lost", "init"):
            flip = True     # 12-01 변형: 좌우 바뀜이 없어도 한 장면에 곡선이 크게 튀면 거부 (③ 코너: 1차로로 옮겨 붙음)
        if os.environ.get("SF_DEBUG") and mode != mode_prev:
            print(f"SF t={t:.2f} {mode_prev}->{mode} k {float(p_prev[2]):+.2f}->{float(base.m.p[2]):+.2f} w={base.w:.3f} n={st['n']}")
        # 튐 크기 = 앞 sf_s m 까지 두 곡선(이전/새) 옆 위치 차이의 최대 (12-01 진단: 갈림 입구에서는 e0 는 그대로이고
        # 곡률이 -1.19 -> +0.05 로 한 장면에 바뀜 = 앞 1 m 에서 약 0.6 m 차이)
        ss = np.array([0.0, 0.5 * q.get("sf_s", 1.0), q.get("sf_s", 1.0)])
        jmp = float(np.max(np.abs(LC.LaneModel.samples(base.m.p, ss)[0][:, 1] - LC.LaneModel.samples(p_prev, ss)[0][:, 1]))) if flip else 0.0
        if flip and jmp > jump * base.w and st["n"] < nmax:
            st["n"] += 1; base.sf_count += 1
            base.m.p = p_prev; base.mode = mode_prev
            return base.m.p.copy(), base.mode
        if not flip:
            st["n"] = 0
        return lp, mode
    return update


def make_turn_hint(LC, base, inner_update, q):
    """12-01 후보 2 "구간 힌트로 꺾는 방향 고정": 임무 노드(실차: 임무 순서 + 지도 설정)가 '이 구간은 오른쪽 코너'라고 알려 주면
    (base.turn_hint = -1 오른쪽 / +1 왼쪽 / 0 없음), 추적 결과 곡선이 앞 th_s m 평균으로 반대 방향 곡률 th_k_tol 넘게 휘면
    다른 선(1차로 선, 갈림 A 선)을 잡은 것으로 보고 이번 장면은 받지 않고 이전 곡선을 씀. th_frames 장면 넘게 계속되면 받음."""
    ktol = q.get("th_k_tol", 0.3); S = q.get("th_s", 1.0); nmax = int(q.get("th_frames", 10))
    ytol = q.get("th_y_tol", 0.30); sy = q.get("th_y_s", 0.5)
    st = dict(n=0); base.th_count = 0
    if not hasattr(base, "turn_hint"): base.turn_hint = 0

    def update(pts, t):
        p_prev = base.m.p.copy(); mode_prev = base.mode
        lp, mode = inner_update(pts, t)
        h = getattr(base, "turn_hint", 0)
        if h:
            kbar = float(base.m.p[2] + base.m.p[3] * S / 2)
            Cy, _ = LC.LaneModel.samples(base.m.p, np.array([0.0, sy]))
            ya = float(Cy[-1, 1])                    # 앞 sy m 에서 차로 가운데의 옆 위치 (왼쪽 +)
            if os.environ.get("TH_DEBUG"):
                print(f"TH t={t:.2f} h={h} mode={mode} kbar={kbar:+.2f} y{sy}={ya:+.2f} n={st['n']}")
            if (h * kbar < -ktol or h * ya < -ytol) and st["n"] < nmax:
                st["n"] += 1; base.th_count += 1
                base.m.p = p_prev; base.mode = mode_prev if mode_prev not in ("init",) else mode
                return base.m.p.copy(), base.mode
        st["n"] = 0
        return lp, mode
    return update


def make_cross_reject(LC, base, inner_update, q):
    """11-30 도균 선택 "가로지르는 선 버리기": 차선 방향과 크게 어긋난 '곧은' 선 조각은 따라갈 선이 아니므로 버림.
      시뮬 왼쪽 위 코너(③)에서 카메라 점의 60~90%가 출발 차로(1차로)의 가로선이었고, 추적기가 이를 따라 직진해 이탈.
      판단 근거는 카메라 점뿐: 점을 덩어리로 묶고(cx_r), 덩어리가 곧고(주성분 비 cx_lin_max 이하)
      지금 차선 곡선의 그 자리 방향과 cx_ang_min_deg 이상 어긋나면 버림.
      휘어 들어가는 진짜 코너 선은 한 덩어리로 이어져 '곧지' 않으므로 남음. 숫자는 설정 cx_* 값."""
    r = q.get("cx_r", 0.05); mn = int(q.get("cx_min_pts", 8)); lin_max = q.get("cx_lin_max", 0.15)
    ang_min = math.radians(q.get("cx_ang_min_deg", 55.0)); len_min = q.get("cx_min_len", 0.15)
    cross = q.get("cx_cross_frac", 0.0)
    base.cx_count = 0

    def update(pts, t):
        # 기준이 되는 차선 방향을 믿을 수 없을 때(선 놓침/버팀/시작)는 판단하지 않음.
        # 11-30 녹화 hi_3 26.3 s: 선 놓침 중 남은 점을 모두 버려 더 오래 놓친 것을 보고 추가.
        if pts is not None and len(pts) >= mn and not (base.lost or base.mode in ("hold", "lost", "init")):
            C, psi = LC.LaneModel.samples(base.m.p)
            n = len(pts)
            par = np.arange(n)

            def find(i):
                while par[i] != i:
                    par[i] = par[par[i]]; i = par[i]
                return i
            for i, j in cKDTree(pts).query_pairs(r):
                a, b = find(i), find(j)
                if a != b: par[a] = b
            roots = np.array([find(i) for i in range(n)])
            keep = np.ones(n, bool); info = []
            for rt in np.unique(roots):
                idx = np.nonzero(roots == rt)[0]
                if len(idx) < mn: continue
                Q = pts[idx]; m = Q.mean(0)
                ev, V = np.linalg.eigh(np.cov((Q - m).T))
                if ev[1] <= 0: continue
                length = 4.0 * math.sqrt(ev[1])                       # 대략 길이 (균일 분포면 약 3.5 sigma)
                if length < len_min or math.sqrt(max(ev[0], 0) / ev[1]) > lin_max: continue   # 짧거나 휜 덩어리는 둠
                d_dir = V[:, 1]
                if cross > 0:
                    # 차로를 가로질러야(지금 차로 가운데선의 양쪽에 걸쳐야) 가로선으로 봄. 코너 먼 쪽의 휜 선 조각은
                    # 한쪽에만 있으므로 남김 (11-30 녹화: 이 조건 없이 코너 조각 7장면을 잘못 버림)
                    dq, _ = LC.signed_dist(Q, C, psi)
                    if not (dq.min() < -cross * base.w and dq.max() > cross * base.w): continue
                _, sidx = LC.signed_dist(m[None, :], C, psi)
                k = int(np.clip(round(float(sidx[0])), 0, len(psi) - 1))
                ang = abs(math.atan2(d_dir[1], d_dir[0]) - float(psi[k])) % math.pi
                ang = min(ang, math.pi - ang)
                if ang >= ang_min:
                    keep[idx] = False
                    if os.environ.get("CX_DEBUG"):
                        info.append((len(idx), round(float(m[0]), 2), round(float(m[1]), 2), round(math.degrees(ang)), round(length, 2)))
            if not keep.all():
                base.cx_count += 1
                if os.environ.get("CX_DEBUG"):
                    print(f"CX t={t:.2f} drop {int((~keep).sum())}/{n} mode={base.mode} p={np.round(base.m.p, 3).tolist()} cl(n,x,y,ang,len)={info}")
                pts = pts[keep]
        return inner_update(pts, t)
    return update


def make_one_side_pick(LC, base, inner_update, q):
    """11-30 도균 선택 "1번+2번": 한쪽 선만 보이고 그쪽에 평행한 줄이 여러 개일 때 어느 줄이 우리 선인지 고름.
      2번(안쪽 우선): 그쪽 줄 중 차선 가운데에 가장 가까운 줄 = 우리 선 (바깥 겹선은 늘 더 바깥).
                      차선 폭은 기존 추적기가 두 선이 보일 때 재서 기억하는 base.w 를 씀.
      1번(이어가기):  안쪽 줄이 '선답지' 않으면(점 수/길이/방향 부족 = 정지선 조각, 반사) 바꾸지 않고
                      기존 추적기의 직전 위치 이어가기(gate)에 맡김.
    숫자는 설정 dl_* 값."""
    gap = q.get("dl_gap", 0.06); mn = int(q.get("dl_min_pts", 8)); span = q.get("dl_min_span", 0.15)
    slope_max = q.get("dl_slope_max", 0.3)
    base.dl_count = 0

    def update(pts, t):
        if pts is not None and len(pts) >= mn and not (base.lost or base.mode == "init"):
            C, psi = LC.LaneModel.samples(base.m.p)
            d, sidx = LC.signed_dist(pts, C, psi)
            pts_all = pts
            ok = (sidx > 0.5) & (sidx < len(C) - 1.5)
            nL = int((ok & (d > 0)).sum()); nR = int((ok & (d < 0)).sum())
            side = 1 if (nL >= mn and nR < mn) else (-1 if (nR >= mn and nL < mn) else 0)
            if side:
                idx = np.where(ok & (np.sign(d) == side))[0]
                o = idx[np.argsort(np.abs(d[idx]))]
                dd = np.abs(d[o]); cut = np.where(np.diff(dd) > gap)[0]
                groups = np.split(o, cut + 1)
                good = []
                for g in groups:
                    if len(g) < mn: continue
                    x = pts[g, 0]
                    if x.max() - x.min() < span: continue
                    sl = np.polyfit(x, d[g], 1)[0] if np.ptp(x) > 1e-3 else 9.9
                    if abs(sl) > slope_max: continue
                    good.append(g)
                # 1번(이어가기) 보호: 직전에 '선 놓침/버팀' 이었거나, 안쪽 줄이 바깥 줄보다 확실히 짧으면(조각·반사)
                # 바꾸지 않음. 11-30 녹화 hi_3 에서 hold 중 27 cm 짜리 조각을 잡아 차로를 21 cm 옮긴 실패를 보고 추가.
                ratio = q.get("dl_span_ratio", 0.6)
                if len(good) >= 2 and base.mode not in ("hold", "lost", "init") and \
                        np.ptp(pts[good[0], 0]) >= ratio * max(np.ptp(pts[h, 0]) for h in good[1:]):
                    g = good[0]                                    # 가장 안쪽 줄
                    shift = float(np.median(d[g])) - side * base.w / 2
                    p_ = np.array(base.m.p, float); p_[0] += shift
                    base.m.p = p_
                    keep = np.ones(len(pts), bool)
                    for h in good[1:]: keep[h] = False             # 바깥 줄 점은 이번 장면에서 뺌
                    pts = pts[keep]; base.dl_count += 1
                    if os.environ.get("DL_DEBUG"):
                        print(f"DL t={t:.2f} side={side} mode={base.mode} w={base.w:.3f} groups="
                              f"{[(round(float(np.median(d[h])), 3), len(h), round(float(np.ptp(pts_all[h, 0])), 2)) for h in good]} shift={shift:+.3f}")
        return inner_update(pts, t)
    return update


def variants(c):
    from eval_lane import yellow_mask_classical
    m = lambda und, q, t: yellow_mask_classical(und, q)
    return {
        "ga_cluster": dict(mask=m, make_est=lambda LC, c: ClusterTracker(LC, c, kalman=False),
                           desc="가: 선 덩어리로 묶고 가까운 끝으로 왼/오 결정, 덩어리 전체로 맞춤 + EMA"),
        "na_multihyp": dict(mask=m, make_est=make_multihyp,
                            desc="나: 실차 추적기 + 곡률 가설 여러 개 중 점 많이 맞는 것에서 출발"),
        "na_fast": dict(mask=m, make_est=make_multihyp_fast,
                        desc="나(가볍게): 가설 점수를 원호 해석식 + 점 200개로 계산"),
        "na_dl": dict(mask=m, make_est=lambda LC, c: make_multihyp_fast(LC, {**c, "trackers": {**c["trackers"], "dl_enable": True}}),
                      desc="나(가볍게) + 한쪽만 보일 때 안쪽 줄 우선/이어가기 (11-30 1번+2번)"),
        "na_cx": dict(mask=m, make_est=lambda LC, c: make_multihyp_fast(LC, {**c, "trackers": {**c["trackers"], "dl_enable": True, "cx_enable": True}}),
                      desc="na_dl + 차 앞을 가로지르는 곧은 선 버리기 (11-30)"),
        "da_kalman": dict(mask=m, make_est=lambda LC, c: ClusterTracker(LC, c, kalman=True),
                          desc="다: 가와 같은 점 고르기 + 칼만 필터로 합치기"),
    }
