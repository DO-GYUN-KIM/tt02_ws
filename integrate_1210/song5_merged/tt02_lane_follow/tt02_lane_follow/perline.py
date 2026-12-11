"""[12-03 Jetson 사본: 코너 스레드 lane_corner_1202/perline_1202/guard_1203/perline_guard2.py (02:38), lane_follow tracker: perline 일 때 씀] ② 선마다 따로 추적하는 차선 추정기 (12-02, 시뮬/재생 전용 — 실차 코드 아님).

기존 LaneEstimator 와 같은 겉모양(update/propagate/m.p/w/lost/mode/prefer)이라 LaneFollower 안에 그대로 끼운다.
- 왼쪽 선 L, 오른쪽 선 R 을 각자 곡선 [e0, psi0, k0, k1] 으로 따로 맞춘다 (폭 고정 없음).
- 점 묶기: 직전 선을 차 움직임만큼 옮긴 예측 곡선 주변 창(거리에 따라 넓어짐) + 맞춘 곡선으로 다시 창 씌우기(따라 자라기).
- 처음/둘 다 놓침: 방향 따라가는 슬라이딩 윈도우로 다시 잡기.
- ID 보호: 가까운 점에 배정, 왼<오 순서, 폭 0.38~0.95, 급점프 거부, 놓친 선은 본 선 + 기억 폭으로 대신.
- 가운데: 두 선이 다 보이는 곳 = 두 선의 중점, 한 선만 보이는 곳 = 그 선 + 그 지점 폭/2.
좌표: 차 기준(뒷축), x 앞, y 왼쪽 [m]."""
import math
import numpy as np

DEF = dict(
    w0=0.52, g0=0.07, g1=0.05, g_stale=0.12, min_pts=8, min_span=0.15,
    ema=0.7, hold_s=1.0, line_hold=0.6, jump=0.10, w_min=0.35, w_max=0.95,   # 12-04 song3 도균: w_min 0.38 -> 0.35 (area 경계 안쪽 폭 0.39~0.47 m)
    jump_frames=6, c_min_len=0.8, fit_nmax=80, fit_iters=5, reacq_pts=20, reacq_span=0.30, reacq_dk=1.5, dk_step=0.8, c_ema=0.6, g_grow_max=0.10, w_mem_lo=0.45, w_mem_hi=0.80, grow_iters=2, trim=0.04, extrap=0.25,
    prior_w=(0.3, 0.3, 0.15, 0.3), k_abs_max=3.0, w_split=0.62,
    sw_win=0.12, sw_lat=0.06, sw_step=0.08, sw_turn=40.0, sw_miss=2,
    guard=True, g_tol=0.005,
    obs_k_tau=0.10, obs_k_min=0.55, obs_k_reset_s=0.25,   # 12-10 yaml: 관측 곡률 필터 [s] / 이 이상이면 곡률 prior 로 씀 [1/m] / 끊기면 0 [s]
    side_tag=0,   # 12-11 area 좌우 표시: 1 이면 점마다 붙은 표시(+1 길 왼쪽 끝 = 왼쪽 선, -1 오른쪽 선, 0 모름)로 선 새로 잡기·점 배정의 좌우를 정함. 0 = 예전
    reseed=0, reseed_s=0.15,   # 12-10 코너 출구 선 바뀜: 1 이면 선을 reseed_s [s] 넘게 못 받은 뒤 다시 볼 때 예측 대신 차 가까운 선부터 다시 잡음 (0 = 예전)
)


class _M:
    def __init__(self, p):
        self.p = np.array(p, float)


class PerLineEstimator:
    def __init__(self, LC, q=None):
        self.LC = LC
        self.q = dict(DEF); self.q.update(q or {})
        self.m = _M((0.0, 0.0, 0.0, 0.0))      # 가운데 (기존 겉모양)
        self.w = self.q["w0"]                   # 기억 폭 (가까운 곳)
        self.L = None; self.R = None            # 선 곡선
        self.tL = self.tR = None                # 마지막 측정 시각
        self.endL = self.endR = 0.0             # 본 점 끝 (호 길이 s)
        self.t_last = None; self.lost = False; self.mode = "init"; self.n_used = 0
        self.prefer = None; self.prefer_force = False
        self.dbg = {}
        self._rej = {}
        self.observed_k = 0.0
        self.n_guard = dict(fit=0, offset=0, centre=0, prop=0)
        self._T = None
        self.tags = None                        # 다음 update 의 점 표시 (lane_follow_node 가 넣음, 점 순서와 같음)

    # ------------------------------------------------------------ guard (B, 12-03): 엉뚱한 fit 결과는 버림
    def _rms(self, p, P):
        C, psi = self.LC.LaneModel.samples(p)
        d, _ = self.LC.signed_dist(P, C, psi)
        return float(np.sqrt(np.mean(d * d)))

    def _better(self, new, old, P):
        """fit 결과를 쓸지: 숫자가 정상이고, 점들과의 거리(RMS)가 시작값보다 나빠지지 않을 때만"""
        if not np.all(np.isfinite(new)):
            return False
        if not self.q["guard"]:
            return True
        return self._rms(new, P) <= self._rms(old, P) + self.q["g_tol"]

    def _tm(self, p, dx, dy, dyaw):
        p = np.array(p, float)
        # Local transform around the rear axle. A 2.4 m refit folds tight
        # circles back behind the vehicle and can invent an unbounded k1.
        if abs(p[2]) > 0.45 and abs(dx) + abs(dy) < 0.30 and abs(p[1]) < 1.15:
            cs, sn = math.cos(dyaw), math.sin(dyaw)
            x = -dx * cs + (p[0] - dy) * sn
            y = dx * sn + (p[0] - dy) * cs
            psi = p[1] - dyaw
            ds = -x / max(math.cos(psi), 0.35)
            mid = psi + 0.5 * p[2] * ds
            ds = -x / max(math.cos(mid), 0.35)
            return np.array([y + ds * math.sin(mid),
                             psi + p[2] * ds + 0.5 * p[3] * ds**2,
                             p[2] + p[3] * ds, p[3]])
        new = self.LC.transform_model(p, dx, dy, dyaw)
        if not self.q["guard"] and np.all(np.isfinite(new)):
            return new
        C, _ = self.LC.LaneModel.samples(p, np.linspace(0, 2.4, 25))      # 옮긴 곡선의 점들 (차 좌표)
        C = C - np.array([dx, dy]); cs, sn = math.cos(dyaw), math.sin(dyaw)
        C = C @ np.array([[cs, -sn], [sn, cs]]); C = C[C[:, 0] >= -0.3] if (C[:, 0] >= -0.3).sum() >= 4 else C
        apx = np.array([p[0] + p[1] * dx - dy, p[1] + p[2] * dx - dyaw, p[2] + p[3] * dx, p[3]])   # 근사 이동
        if self._better(new, apx, C):
            return new
        self.n_guard["prop"] += 1
        return apx

    # ------------------------------------------------------------ 움직임
    def propagate(self, dx, dy, dyaw):
        LC = self.LC
        tr = math.hypot(dx, dy)
        if self.L is not None:
            self.L = self._tm(self.L, dx, dy, dyaw); self.endL = max(self.endL - tr, 0.0)
        if self.R is not None:
            self.R = self._tm(self.R, dx, dy, dyaw); self.endR = max(self.endR - tr, 0.0)
        self.m.p = self._tm(self.m.p, dx, dy, dyaw)

    # ------------------------------------------------------------ 슬라이딩 윈도우 (방향 따라가기)
    def _slide(self, pts, seed, d0):
        q = self.q
        pos = np.array(seed, float); d = np.array(d0, float); d /= np.linalg.norm(d)
        got = []; miss = 0; used = np.zeros(len(pts), bool)
        for _ in range(40):
            rel = pts - pos
            a = rel @ d; b = rel @ np.array([-d[1], d[0]])
            m = (a > -0.02) & (a < q["sw_win"]) & (np.abs(b) < q["sw_lat"]) & ~used
            if m.sum() >= 3:
                c = pts[m].mean(0); used |= m; got.append(pts[m])
                v = c - pos
                if np.linalg.norm(v) > 0.02:
                    nd = v / np.linalg.norm(v)
                    ang = math.degrees(math.acos(float(np.clip(nd @ d, -1, 1))))
                    if ang > q["sw_turn"]:
                        break
                    d = 0.5 * d + 0.5 * nd; d /= np.linalg.norm(d)
                pos = c + d * q["sw_step"] * 0.5; miss = 0
            else:
                pos = pos + d * q["sw_step"]; miss += 1
                if miss > q["sw_miss"]:
                    break
        return np.vstack(got) if got else np.zeros((0, 2))

    def _fit_line(self, p0, P, prior=None):
        LC = self.LC
        # Short observations cannot independently identify heading, k0 and dk/ds.
        # Penalize the derivative during the fit so heading and k0 can readjust.
        if prior is None:
            prior = np.array(p0, float)
            pw = np.array([0.02, 0.05, 0.03, 0.8])
        else:
            pw = np.array(self.q["prior_w"])
            pw[3] = max(pw[3], 0.8)
        prior = np.array(prior, float)
        prior[3] = 0.0
        # The region between axle and first camera measurement is unobserved.
        # A large heading opposing the bend is often a backwards extrapolation
        # of the arc. Weakly anchor axle heading, only on that unsupported side.
        if p0[1] * p0[2] < 0 and abs(p0[2]) > 0.65 and abs(p0[1]) > 0.25:
            prior[1] = 0.0
            pw[1] = max(pw[1], min(1.0, 1.5 * max(0.0, P[:, 0].min())))
        nmax = self.q["fit_nmax"]
        if len(P) > nmax:                                   # 점 솎기 (계산 시간)
            P = P[np.argsort(P[:, 0] + 0.001 * P[:, 1])][np.linspace(0, len(P) - 1, nmax).astype(int)]
        p0 = np.array(p0, float)
        out = self._gn(p0, P, self.q["fit_iters"], prior, pw)
        if self._better(out, p0, P):
            return out
        self.n_guard["fit"] += 1
        return p0

    _SC = np.linspace(0.0, 2.4, 25)                           # 맞춤용 거친 격자 (10 cm)

    def _gn(self, p, P, iters, prior=None, pw=None):
        """lane_core.fit_to_points 와 같은 가우스-뉴턴, 격자만 거칠게 (계산 시간)"""
        LC = self.LC; S = self._SC
        if getattr(LC, "FAST", False):
            return LC.fit_s(p, P, S, iters, prior, pw)
        eps = np.array([1e-4, 1e-4, 1e-3, 1e-3])
        def res(qq):
            C, psi = LC.LaneModel.samples(qq, S)
            d, _ = LC.signed_dist(P, C, psi)
            return d if prior is None else np.r_[d, pw * (qq - prior)]
        for _ in range(iters):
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

    def _observed_curvature(self, points, side):
        """Independent preview from a sufficiently long, coherent measured arc."""
        if len(points) < 12 or np.ptp(points[:, 0]) < 0.25:
            return 0.0
        origin = points.mean(axis=0)
        q = points - origin
        # Curvature sign from the forward-facing normal at the near end.
        coef, _, rank, _ = np.linalg.lstsq(
            np.c_[2 * q, np.ones(len(q))], (q * q).sum(1), rcond=None)
        if rank < 3:
            return 0.0
        center = coef[:2] + origin
        dist = np.linalg.norm(points - center, axis=1)
        radius = float(np.mean(dist))
        if radius < 0.32 or radius > 3.0 or np.max(abs(dist - radius)) > 0.025:
            return 0.0
        near = points[np.argmin(points[:, 0])]
        sign = np.sign(center[1] - near[1])
        # Parallel curve at half a lane width toward the centre.
        return sign / max(0.35, radius + side * sign * self.w / 2)

    def _seed_tagged(self, pts, T):
        """12-11: area 표시로 좌우를 정해 새로 잡기. 차 기준 y 부호를 안 봄 (차가 비스듬해 선이 앞을 가로질러도 맞음)"""
        q = self.q
        out = {}
        for side in (1, -1):
            P = pts[(T == side) & (pts[:, 0] > 0.12) & (pts[:, 0] < 1.6) & (np.abs(pts[:, 1]) < 0.8)]
            if len(P) < q["min_pts"] or np.ptp(P[:, 0]) + np.ptp(P[:, 1]) < q["min_span"]:
                continue
            c = P.mean(0); _, _, vt = np.linalg.svd(P - c); d = vt[0]
            if d[0] < 0:
                d = -d
            psi = float(np.clip(math.atan2(d[1], d[0]), -1.2, 1.2))
            e0 = float(c[1] - c[0] * math.tan(psi))
            out[side] = (self._fit_line((e0, psi, 0.0, 0.0), P), P)
        return out

    def _seed(self, pts):
        """처음/다시 잡기: 가까운 띠(x 0.15~0.8)에서 차 왼쪽·오른쪽으로 가장 가까운 선 무더기 -> 슬라이딩 윈도우"""
        q = self.q
        if self._T is not None:
            out = self._seed_tagged(pts, self._T)
            if out:
                return out
        near = pts[(pts[:, 0] > 0.12) & (pts[:, 0] < 0.8)]
        out = {}
        for side in (1, -1):
            c = near[(side * near[:, 1] > 0.05) & (side * near[:, 1] < 0.55)]
            if len(c) < q["min_pts"]:
                continue
            h, e = np.histogram(side * c[:, 1], bins=np.arange(0.05, 0.57, 0.02))
            pk = np.nonzero(h >= max(3, 0.3 * h.max()))[0]
            if not len(pk):
                continue
            y = side * (e[pk[0]] + 0.01)                       # 차에 가장 가까운 무더기
            sel = c[np.abs(c[:, 1] - y) < 0.04]
            x0 = sel[:, 0].min()
            P = self._slide(pts, (x0 - 0.02, y), (1.0, 0.0))
            if len(P) >= q["min_pts"] and np.ptp(P[:, 0]) + np.ptp(P[:, 1]) >= q["min_span"]:
                lp = self._fit_line((y, 0.0, 0.0, 0.0), P)
                out[side] = (lp, P)
        if self.q["reseed"] and 1 in out and -1 in out and self._width(out[1][0], out[-1][0]) < self.q["w_min"]:
            keep = 1 if abs(out[1][0][0]) > abs(out[-1][0][0]) else -1    # 한 선이 양쪽으로 잡힘 -> 차에서 먼 쪽 판단 하나만
            out = {keep: out[keep]}
        return out

    # ------------------------------------------------------------ 한 장면
    def update(self, pts, t):
        LC, q = self.LC, self.q
        S = LC.S_GRID; ds = S[1] - S[0]
        mode = None
        info = dict(nL=0, nR=0, accL=False, accR=False, swap_guard=0, seeded=0)
        T = self.tags; self.tags = None
        self._T = None
        if pts is not None and len(pts) >= q["min_pts"]:
            pts = np.asarray(pts, float)[:, :2]
            if q["side_tag"] and T is not None and len(T) == len(pts) and (T != 0).any():
                self._T = np.asarray(T, float)
            staleL = self.L is None or self.tL is None or t - self.tL > q["line_hold"]
            staleR = self.R is None or self.tR is None or t - self.tR > q["line_hold"]
            gap = q["reseed"] and self.t_last is not None and t - self.t_last > q["reseed_s"]
            if (staleL and staleR) or self.mode in ("init", "lost") or gap:
                sd = self._seed(pts); info["seeded"] = len(sd)
                if 1 in sd:
                    self.L = sd[1][0]; self.tL = t; self.endL = float(np.hypot(*sd[1][1].T).max())
                if -1 in sd:
                    self.R = sd[-1][0]; self.tR = t; self.endR = float(np.hypot(*sd[-1][1].T).max())
                if sd and (1 not in sd or -1 not in sd):        # 한쪽만 -> 다른 쪽은 기억 폭으로
                    have = 1 if 1 in sd else -1
                    self._virtual(-have)
            # 예측 곡선
            if self.L is None and self.R is not None: self._virtual(1)
            if self.R is None and self.L is not None: self._virtual(-1)
            if self.L is not None and self.R is not None:
                acc = {}
                CL, psL = LC.LaneModel.samples(self.L); CR, psR = LC.LaneModel.samples(self.R)
                dL, iL = LC.signed_dist(pts, CL, psL); dR, iR = LC.signed_dist(pts, CR, psR)
                gL = (q["g_stale"] if staleL else q["g0"]) + q["g1"] * iL * ds
                gR = (q["g_stale"] if staleR else q["g0"]) + q["g1"] * iR * ds
                cL = np.abs(dL) < gL; cR = np.abs(dR) < gR
                both = cL & cR                                    # 겹치면 가까운 쪽
                rL = np.abs(dL) / gL; rR = np.abs(dR) / gR
                cL = cL & ~(both & (rR < rL)); cR = cR & ~(both & (rL <= rR))
                cL &= dR > 0.05                                   # 왼쪽 선 점은 오른쪽 선보다 왼쪽
                cR &= dL < -0.05
                if self._T is not None:                           # 12-11 area 표시와 반대 선에는 배정 안 함
                    cL &= self._T != -1; cR &= self._T != 1
                for side, P0, C0, sel, stale in ((1, self.L, CL, cL, staleL), (-1, self.R, CR, cR, staleR)):
                    P = pts[sel]
                    if len(P) < q["min_pts"]:
                        continue
                    prior = P0.copy(); prior[3] = 0.0
                    lp = self._fit_line(P0, P, prior)
                    for _ in range(q["grow_iters"]):              # 맞춘 곡선으로 다시 창 -> 먼 휨까지 따라 자람
                        C1, ps1 = LC.LaneModel.samples(lp)
                        d1, i1 = LC.signed_dist(pts, C1, ps1)
                        g1 = np.minimum(q["g0"] + q["g1"] * i1 * ds, q["g_grow_max"])
                        other = dR if side == 1 else dL
                        s2 = (np.abs(d1) < g1) & ((other > 0.05) if side == 1 else (other < -0.05))
                        if self._T is not None:
                            s2 &= self._T != -side
                        if s2.sum() < q["min_pts"]:
                            break
                        P = pts[s2]
                        lp = self._fit_line(lp, P, prior)
                    C1, ps1 = LC.LaneModel.samples(lp)
                    d1, i1 = LC.signed_dist(P, C1, ps1)
                    k = np.abs(d1) < q["trim"]
                    if k.sum() >= q["min_pts"]:
                        P = P[k]; lp = self._fit_line(lp, P, prior); i1 = i1[k]
                    span = np.ptp(i1) * ds
                    if span < q["min_span"]:
                        continue
                    # 대신 쓰던(가상) 선을 다시 잡을 때는 더 엄격히: 점 수·길이, 반대 선과 곡률 방향이 맞아야
                    was_virtual = (self.endL if side == 1 else self.endR) <= 0.0
                    if was_virtual:
                        Oth = self.R if side == 1 else self.L
                        if len(P) < q["reacq_pts"] or span < q["reacq_span"] or abs(lp[2] - Oth[2]) > q["reacq_dk"]:
                            info["swap_guard"] += 1
                            continue
                    # 급점프 거부 (가까운 곳 0.2~0.8 m 옆 위치 차이)
                    ss = np.array([0.2, 0.4, 0.6])
                    Pn = LC.LaneModel.samples(lp, ss)[0]
                    Oth = self.R if side == 1 else self.L
                    Co, pso = LC.LaneModel.samples(Oth)
                    do, _ = LC.signed_dist(Pn, Co, pso)
                    Cs, pss = LC.LaneModel.samples(P0)
                    dsf, _ = LC.signed_dist(Pn, Cs, pss)
                    jmp = float(np.median(np.abs(dsf)))
                    # 뒤바뀜 신호: 새 선이 '반대 선 예측' 쪽에 더 가깝고, 자기 예측에서 jump 넘게 벗어남
                    swap = jmp > q["jump"] and float(np.median(np.abs(do))) < jmp
                    nrej = self._rej.get(side, 0)
                    if not stale and (swap or (jmp > q["jump"] and nrej < q["jump_frames"])):
                        self._rej[side] = nrej + 1
                        info["swap_guard"] += 1
                        continue
                    self._rej[side] = 0
                    lp[2] = np.clip(lp[2], -q["k_abs_max"], q["k_abs_max"]); lp[3] = np.clip(lp[3], -4.0, 4.0)
                    acc[side] = (lp, len(P), float(i1.max() * ds), jmp, self._observed_curvature(P, side))
                # 두 선 사이 폭 검사 (뒤바뀜/엉뚱한 선)
                if 1 in acc and -1 in acc:
                    wn = self._width(acc[1][0], acc[-1][0])
                    if not (q["w_min"] < wn < q["w_max"]):
                        drop = 1 if acc[1][3] > acc[-1][3] else -1
                        acc.pop(drop); info["swap_guard"] += 1
                    else:
                        self.w = 0.9 * self.w + 0.1 * float(np.clip(wn, q["w_mem_lo"], q["w_mem_hi"]))
                elif len(acc) == 1:                               # 한 선만: 다른(예측) 선과 순서·폭 검사
                    side = next(iter(acc)); other = self.R if side == 1 else self.L
                    wn = self._width(acc[side][0], other) if side == 1 else self._width(other, acc[side][0])
                    other_stale = staleR if side == 1 else staleL
                    if not other_stale and not (q["w_min"] - 0.05 < wn < q["w_max"] + 0.10):
                        acc.pop(side); info["swap_guard"] += 1
                e = q["ema"]
                if 1 in acc:
                    lp, n, end, _, _ = acc[1]
                    self.L = e * lp + (1 - e) * self.L if not staleL else lp
                    self.tL = t; self.endL = end; info["nL"] = n; info["accL"] = True
                if -1 in acc:
                    lp, n, end, _, _ = acc[-1]
                    self.R = e * lp + (1 - e) * self.R if not staleR else lp
                    self.tR = t; self.endR = end; info["nR"] = n; info["accR"] = True
                okL = self.tL is not None and t - self.tL <= q["line_hold"]
                okR = self.tR is not None and t - self.tR <= q["line_hold"]
                if okL and not okR: self._virtual(-1)
                if okR and not okL: self._virtual(1)
                if acc:
                    mode = "both" if (1 in acc and -1 in acc) else ("left_only" if 1 in acc else "right_only")
                    # Weight only currently accepted sides. A weak or mixed
                    # observation decays naturally instead of latching a turn.
                    obs = sum(a[1] * a[4] for a in acc.values()) / sum(a[1] for a in acc.values())
                    if self.prefer_force and self.prefer in ("L", "R"):
                        chosen = acc.get(1 if self.prefer == "L" else -1)
                        obs = chosen[4] if chosen is not None else 0.0
                    elapsed = 1.0 if self.t_last is None else max(0.0, t - self.t_last)
                    self.observed_k += (1 - math.exp(-elapsed / max(q["obs_k_tau"], 1e-6))) * (obs - self.observed_k)
                    self.n_used = sum(a[1] for a in acc.values())
        if mode is not None:
            self.mode = mode; self.t_last = t; self.lost = False
            c = self._centre(t)
            if self.mode != "init" and self.t_last is not None:
                pr = self.m.p
                c[2] = pr[2] + np.clip(c[2] - pr[2], -q["dk_step"], q["dk_step"])   # 가운데 곡률 급변 제한
                c = q["c_ema"] * c + (1 - q["c_ema"]) * pr
            if abs(self.observed_k) > q["obs_k_min"] and abs(c[2]) < abs(self.observed_k):
                # The short-span clothoid is poorly observable at the axle.
                # Use the measured arc as a curvature prior during turn-in.
                c[2] += np.clip(self.observed_k - c[2], -q["dk_step"], q["dk_step"])
            c[3] = np.clip(c[3], -0.8, 0.8)
            if c[2] * c[3] < 0:
                c[3] = np.sign(c[3]) * min(abs(c[3]), abs(c[2]) / 1.3)
            self.m.p = c
        else:
            if self.t_last is None or t - self.t_last > q["hold_s"]:
                self.lost = True; self.mode = "lost"
            else:
                self.mode = "hold"
        if self.t_last is None or t - self.t_last > q["obs_k_reset_s"]:
            self.observed_k = 0.0
        self.dbg = info
        return self.m.p.copy(), self.mode

    # ------------------------------------------------------------ 도움 함수
    def _width(self, L, R, ss=np.array([0.2, 0.4, 0.6, 0.8])):
        LC = self.LC
        CL, psL = LC.LaneModel.samples(L)
        PR = LC.LaneModel.samples(R, ss)[0]
        d, _ = LC.signed_dist(PR, CL, psL)
        return float(np.median(-d))

    def _offset(self, lp, off):
        LC = self.LC
        lp = np.array(lp, float)
        kl = 0.7 / max(abs(off), 1e-3)                    # 옮긴 선이 접히지 않게 곡률 제한
        S = LC.S_GRID; k = lp[2] + lp[3] * S
        if np.abs(k).max() > kl:
            kk = np.clip(k, -kl, kl); A = np.c_[np.ones_like(S), S]
            lp[2], lp[3] = np.linalg.lstsq(A, kk, rcond=None)[0]
        C, psi = LC.LaneModel.samples(lp)
        n = np.c_[-np.sin(psi), np.cos(psi)]
        P = C + n * off
        st = np.array(lp, float) + [off, 0, 0, 0]
        out = LC.fit_to_points(st, P, np.zeros(len(P)), 0.0, iters=3)
        if self._better(out, st, P):
            return out
        self.n_guard["offset"] += 1
        return np.array(lp, float) + [off, 0, 0, 0]

    def _virtual(self, side):
        """side 선을 반대 선 + 기억 폭으로 대신 (본 것 아님: t 갱신 안 함)"""
        if side == 1 and self.R is not None:
            self.L = self._offset(self.R, self.w); self.endL = 0.0
        elif side == -1 and self.L is not None:
            self.R = self._offset(self.L, -self.w); self.endR = 0.0

    def _centre(self, t):
        """가운데 점: 두 선 다 본 곳 = 중점, 한 선만 본 곳 = 그 선 + (그 지점 폭)/2"""
        LC, q = self.LC, self.q
        S = LC.S_GRID
        okL = self.tL is not None and t - self.tL <= q["line_hold"]
        okR = self.tR is not None and t - self.tR <= q["line_hold"]
        if self.prefer in ("L", "R") and okL and okR:
            if self.prefer_force or self._width(self.L, self.R) > q["w_split"]:
                if self.prefer == "L": okR = False
                else: okL = False
        eL = self.endL + q["extrap"] if okL else -1.0
        eR = self.endR + q["extrap"] if okR else -1.0
        CL, psL = LC.LaneModel.samples(self.L); CR, psR = LC.LaneModel.samples(self.R)
        nL = np.c_[-np.sin(psL), np.cos(psL)]; nR = np.c_[-np.sin(psR), np.cos(psR)]
        # 두 선이 같이 보이는 구간 끝의 폭 -> 그 너머 한 선만 쓸 때 폭
        s_ov = min(eL, eR)
        w_far = self.w
        if s_ov > 0.2:
            ss = np.array([max(s_ov - 0.3, 0.1), s_ov])
            PRs = LC.LaneModel.samples(self.R, ss)[0]
            dd, _ = LC.signed_dist(PRs, CL, psL)
            w_far = float(np.clip(np.median(-dd), q["w_mem_lo"], q["w_mem_hi"]))
        pts = []
        mL = S <= eL; mR = S <= eR
        if mL.any() and mR.any():
            # L 표본마다 가장 가까운 R 표본 -> 중점 (R 이 본 범위 안일 때)
            PRo = CR[mR]
            for i in np.nonzero(mL)[0]:
                j = np.argmin(((PRo - CL[i]) ** 2).sum(1))
                if np.linalg.norm(PRo[j] - CL[i]) < q["w_max"]:
                    pts.append(0.5 * (CL[i] + PRo[j]))
        if okL:
            for i in (np.nonzero((S > max(eR, 0)) & (S <= eL))[0] if okR else np.nonzero(S <= max(eL, q["c_min_len"]))[0]):
                pts.append(CL[i] - nL[i] * (w_far if okR else self.w) / 2)
        if okR:
            for i in (np.nonzero((S > max(eL, 0)) & (S <= eR))[0] if okL else np.nonzero(S <= max(eR, q["c_min_len"]))[0]):
                pts.append(CR[i] + nR[i] * (w_far if okL else self.w) / 2)
        if not okL and not okR:
            return self.m.p.copy()
        P = np.asarray(pts, dtype=float).reshape(-1, 2)
        P = P[P[:, 0] > -0.1]
        if len(P) < 4:
            return self.m.p.copy()
        # 시작값: 본 선을 가운데로 옮긴 곡선 (가까운 쪽 선)
        src = self.L if (okL and (not okR or eL >= eR)) else self.R
        p0 = self._offset(src, -self.w / 2 if src is self.L else self.w / 2)
        lp = self._fit_line(p0, P, prior=p0)
        if not self._better(lp, p0, P):
            self.n_guard["centre"] += 1
            return self.m.p.copy()
        lp[2] = np.clip(lp[2], -q["k_abs_max"], q["k_abs_max"]); lp[3] = np.clip(lp[3], -4.0, 4.0)
        return lp
