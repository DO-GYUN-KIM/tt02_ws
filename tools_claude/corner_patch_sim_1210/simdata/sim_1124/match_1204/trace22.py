"""22절: perline 내부를 프레임별로 기록 (135732 구간 A·B) + 규칙 하나씩 풀기 재생.
TracedPerLine = song2 perline.py PerLineEstimator.update 를 줄 단위로 그대로 옮기고 기록만 더한 분석용 사본(차 코드 수정 아님).
같은 입력에서 원본과 조향이 같은지 먼저 확인한다. 시각: bag 시작 기준 초 = steer 기록 − 첫 steer + 5.97 (135732).
python trace22.py trace | relax"""
import sys, math, copy, json
import numpy as np, pandas as pd
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, ex_mcap as X
from tt02_lane_follow.perline import PerLineEstimator, DEF
from tt02_lane_follow import plfast

BAG = "lane_run_1203_135732"; OFF0 = 5.97
WIN = {"A": (24.0, 26.5), "B": (42.0, 45.6)}


class TracedPerLine(PerLineEstimator):
    def update(self, pts, t):
        LC, q = self.LC, self.q
        S = LC.S_GRID; ds = S[1] - S[0]
        mode = None
        info = dict(nL=0, nR=0, accL=False, accR=False, swap_guard=0, seeded=0)
        tr = dict(n_in=0 if pts is None else len(pts), w_before=float(self.w), staleL=None, staleR=None, rejL="", rejR="", seeded=0)
        g0 = dict(self.n_guard)
        if pts is not None and len(pts) >= q["min_pts"]:
            pts = np.asarray(pts, float)[:, :2]
            staleL = self.L is None or self.tL is None or t - self.tL > q["line_hold"]
            staleR = self.R is None or self.tR is None or t - self.tR > q["line_hold"]
            tr.update(staleL=staleL, staleR=staleR)
            if (staleL and staleR) or self.mode in ("init", "lost"):                                   # 176
                sd = self._seed(pts); info["seeded"] = len(sd); tr["seeded"] = len(sd)
                if 1 in sd:
                    self.L = sd[1][0]; self.tL = t; self.endL = float(np.hypot(*sd[1][1].T).max())
                if -1 in sd:
                    self.R = sd[-1][0]; self.tR = t; self.endR = float(np.hypot(*sd[-1][1].T).max())
                if sd and (1 not in sd or -1 not in sd):
                    have = 1 if 1 in sd else -1
                    self._virtual(-have)
            if self.L is None and self.R is not None: self._virtual(1)
            if self.R is None and self.L is not None: self._virtual(-1)
            if self.L is not None and self.R is not None:
                acc = {}
                CL, psL = LC.LaneModel.samples(self.L); CR, psR = LC.LaneModel.samples(self.R)
                dL, iL = LC.signed_dist(pts, CL, psL); dR, iR = LC.signed_dist(pts, CR, psR)
                gL = (q["g_stale"] if staleL else q["g0"]) + q["g1"] * iL * ds
                gR = (q["g_stale"] if staleR else q["g0"]) + q["g1"] * iR * ds
                cL = np.abs(dL) < gL; cR = np.abs(dR) < gR
                tr.update(gateL=int(cL.sum()), gateR=int(cR.sum()))                                   # 194
                both = cL & cR
                rL = np.abs(dL) / gL; rR = np.abs(dR) / gR
                cL = cL & ~(both & (rR < rL)); cR = cR & ~(both & (rL <= rR))
                cL &= dR > 0.05; cR &= dL < -0.05                                                     # 198-199
                tr.update(gateL2=int(cL.sum()), gateR2=int(cR.sum()), nogate=int((~cL & ~cR).sum()))
                # 게이트 밖 점 중 먼 점(뒷축 앞 0.9 m 넘음) 수
                tr["nogate_far"] = int(((~cL & ~cR) & (pts[:, 0] > 0.9)).sum())
                for side, P0, C0, sel, stale in ((1, self.L, CL, cL, staleL), (-1, self.R, CR, cR, staleR)):
                    nm = "L" if side == 1 else "R"
                    P = pts[sel]
                    if len(P) < q["min_pts"]:
                        tr["rej" + nm] = "점 부족(202)"; continue
                    prior = P0.copy(); prior[3] = 0.0
                    lp = self._fit_line(P0, P, prior)
                    for _ in range(q["grow_iters"]):
                        C1, ps1 = LC.LaneModel.samples(lp)
                        d1, i1 = LC.signed_dist(pts, C1, ps1)
                        g1 = np.minimum(q["g0"] + q["g1"] * i1 * ds, q["g_grow_max"])
                        other = dR if side == 1 else dL
                        s2 = (np.abs(d1) < g1) & ((other > 0.05) if side == 1 else (other < -0.05))
                        if s2.sum() < q["min_pts"]:
                            break
                        P = pts[s2]
                        lp = self._fit_line(lp, P, prior)
                    C1, ps1 = LC.LaneModel.samples(lp)
                    d1, i1 = LC.signed_dist(P, C1, ps1)
                    k = np.abs(d1) < q["trim"]
                    tr["trim_drop" + nm] = int((~k).sum())
                    if k.sum() >= q["min_pts"]:
                        P = P[k]; lp = self._fit_line(lp, P, prior); i1 = i1[k]
                    span = np.ptp(i1) * ds
                    tr["xmax" + nm] = float(P[:, 0].max()); tr["n" + nm] = int(len(P))
                    if span < q["min_span"]:
                        tr["rej" + nm] = "길이 부족(222)"; continue
                    was_virtual = (self.endL if side == 1 else self.endR) <= 0.0
                    if was_virtual:
                        Oth = self.R if side == 1 else self.L
                        if len(P) < q["reacq_pts"] or span < q["reacq_span"] or abs(lp[2] - Oth[2]) > q["reacq_dk"]:
                            info["swap_guard"] += 1; tr["rej" + nm] = "가상선 재획득 거부(228)"; continue
                    ss = np.array([0.2, 0.4, 0.6])
                    Pn = LC.LaneModel.samples(lp, ss)[0]
                    Oth = self.R if side == 1 else self.L
                    Co, pso = LC.LaneModel.samples(Oth)
                    do, _ = LC.signed_dist(Pn, Co, pso)
                    Cs, pss = LC.LaneModel.samples(P0)
                    dsf, _ = LC.signed_dist(Pn, Cs, pss)
                    jmp = float(np.median(np.abs(dsf)))
                    swap = jmp > q["jump"] and float(np.median(np.abs(do))) < jmp
                    nrej = self._rej.get(side, 0)
                    tr["jmp" + nm] = jmp
                    if not stale and (swap or (jmp > q["jump"] and nrej < q["jump_frames"])):
                        self._rej[side] = nrej + 1
                        info["swap_guard"] += 1; tr["rej" + nm] = ("뒤바뀜 의심(241)" if swap else "급점프(243)"); continue
                    self._rej[side] = 0
                    kraw = float(lp[2])
                    lp[2] = np.clip(lp[2], -q["k_abs_max"], q["k_abs_max"]); lp[3] = np.clip(lp[3], -4.0, 4.0)
                    if kraw != lp[2]: tr["kclip" + nm] = kraw
                    acc[side] = (lp, len(P), float(i1.max() * ds), jmp)
                if 1 in acc and -1 in acc:
                    wn = self._width(acc[1][0], acc[-1][0]); tr["wn"] = wn
                    if not (q["w_min"] < wn < q["w_max"]):
                        drop = 1 if acc[1][3] > acc[-1][3] else -1
                        acc.pop(drop); info["swap_guard"] += 1; tr["rej" + ("L" if drop == 1 else "R")] = "폭 범위 밖(253)"
                    else:
                        self.w = 0.9 * self.w + 0.1 * float(np.clip(wn, q["w_mem_lo"], q["w_mem_hi"]))
                elif len(acc) == 1:
                    side = next(iter(acc)); other = self.R if side == 1 else self.L
                    wn = self._width(acc[side][0], other) if side == 1 else self._width(other, acc[side][0]); tr["wn1"] = wn
                    if not (q["w_min"] - 0.05 < wn < q["w_max"] + 0.10):
                        acc.pop(side); info["swap_guard"] += 1; tr["rej" + ("L" if side == 1 else "R")] = "한 선 폭 검사(261)"
                e = q["ema"]
                if 1 in acc:
                    lp, n, end, _ = acc[1]
                    self.L = e * lp + (1 - e) * self.L if not staleL else lp
                    self.tL = t; self.endL = end; info["nL"] = n; info["accL"] = True
                if -1 in acc:
                    lp, n, end, _ = acc[-1]
                    self.R = e * lp + (1 - e) * self.R if not staleR else lp
                    self.tR = t; self.endR = end; info["nR"] = n; info["accR"] = True
                okL = self.tL is not None and t - self.tL <= q["line_hold"]
                okR = self.tR is not None and t - self.tR <= q["line_hold"]
                if okL and not okR: self._virtual(-1); tr["virtual_new"] = "R"
                if okR and not okL: self._virtual(1); tr["virtual_new"] = "L"
                if acc:
                    mode = "both" if (1 in acc and -1 in acc) else ("left_only" if 1 in acc else "right_only")
                    self.n_used = sum(a[1] for a in acc.values())
        if mode is not None:
            self.mode = mode; self.t_last = t; self.lost = False
            c = self._centre(t)
            if self.mode != "init" and self.t_last is not None:
                pr = self.m.p
                dk = c[2] - pr[2]
                if abs(dk) > q["dk_step"]: tr["dk_clip"] = float(dk)                                 # 284
                c[2] = pr[2] + np.clip(c[2] - pr[2], -q["dk_step"], q["dk_step"])
                c = q["c_ema"] * c + (1 - q["c_ema"]) * pr
            self.m.p = c
        else:
            if self.t_last is None or t - self.t_last > q["hold_s"]:
                self.lost = True; self.mode = "lost"
            else:
                self.mode = "hold"
        self.dbg = info
        tr.update(mode=self.mode, w_after=float(self.w), virtL=bool(self.endL <= 0.0) if self.L is not None else None, virtR=bool(self.endR <= 0.0) if self.R is not None else None,
                  L=None if self.L is None else [float(v) for v in self.L], R=None if self.R is None else [float(v) for v in self.R], C=[float(v) for v in self.m.p],
                  guard={k: self.n_guard[k] - g0[k] for k in g0})
        self.trace = tr
        return self.m.p.copy(), self.mode


def setup(bag, q=None, traced=True):
    lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh)
    if traced or q:
        est = (TracedPerLine if traced else PerLineEstimator)(plfast.FastLC, q); nd.F.est = est
    return nd


def replay(bag, q=None, traced=False, keep=None):
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); st = d["steer"]; dbg = d["dbg"]; off = np.r_[0, np.cumsum(d["pts_n"])]
    P2 = MC.pairs(bag); dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    nd = setup(bag, q, traced); rows = []
    for j in range(len(st)):
        i = P2.get(round(st[j, 0], 6))
        if i is None: continue
        i = int(i); P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
        dc, _, db = CN.step(nd, P, TK[j], dbg[j, 8])
        r = dict(j=j, i=i, t=st[j, 0], tb=st[j, 0] - st[0, 0] + OFF0, rec=st[j, 1], rep=dc, v=dbg[j, 8], k_far=db[4], mode=db[6])
        if traced and (keep is None or keep(r["tb"])):
            r.update(nd.F.est.trace); r["pts"] = P
        rows.append(r)
    return rows


def tape_frames(bag, idx):
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); want = {round(float(d["pts_st"][i]), 6): i for i in idx}; out = {}
    for s, img in X.iter_images(bag, set(want)):
        out[want[s]] = MT.tape_points(img, d["K"], d["D"])[0]
    return out


def trace():
    from tt02_lane_follow import lane_core as LCo
    base = replay(BAG, traced=False); tr_ = replay(BAG, traced=True, keep=lambda tb: any(a <= tb <= b for a, b in WIN.values()))
    same = np.max(np.abs(np.array([r["rep"] for r in base]) - np.array([r["rep"] for r in tr_])))
    print("기록용 사본 vs 원본 조향 최대 차이", same)
    W = [r for r in tr_ if "mode" in r and any(a <= r["tb"] <= b for a, b in WIN.values()) and "L" in r]
    T = tape_frames(BAG, [r["i"] for r in W])
    rows = []
    for r in W:
        Tp = T.get(r["i"], np.zeros((0, 2)))
        q = {}
        # 테이프: 0.9~1.4 m 의 오른쪽(차 오른쪽 y<0) 테이프 옆 위치, 한 선만 보이는지
        far = Tp[(Tp[:, 0] > 0.9) & (Tp[:, 0] < 1.4)] if len(Tp) else Tp
        q["tape_R_far_y"] = float(np.median(far[far[:, 1] < 0, 1])) if len(far) and (far[:, 1] < 0).sum() >= 5 else np.nan
        near = Tp[(Tp[:, 0] > 0.5) & (Tp[:, 0] < 0.9)] if len(Tp) else Tp
        if len(near) >= 15:
            ys = np.sort(near[:, 1]); g = np.diff(ys); q["tape_lines"] = 1 + int((g > 0.12).sum()); q["tape_near_y"] = float(np.median(near[:, 1]))
        for nm in ("L", "R"):
            p = r.get(nm)
            if p:
                C, _ = LCo.LaneModel.samples(np.array(p), np.linspace(0, 2.4, 49))
                q[f"trk{nm}_y_at1.15"] = float(np.interp(1.15, C[:, 0], C[:, 1])); q[f"trk{nm}_k0"] = p[2]; q[f"trk{nm}_k1"] = p[3]
        P = r["pts"]; q["pts_far_n"] = int((P[:, 0] > 0.9).sum()); q["pts_xmax"] = float(P[:, 0].max()) if len(P) else np.nan
        rows.append({**{k: r.get(k) for k in ("tb", "rec", "rep", "k_far", "mode", "n_in", "gateL2", "gateR2", "nogate", "nogate_far", "nL", "nR", "xmaxL", "xmaxR",
                                                 "rejL", "rejR", "jmpL", "jmpR", "wn", "wn1", "w_after", "virtL", "virtR", "virtual_new", "dk_clip", "kclipL", "kclipR", "trim_dropL", "trim_dropR")},
                     "guard_fit": r["guard"]["fit"], "guard_centre": r["guard"]["centre"], "C_k0": r["C"][2], "C_k1": r["C"][3], **q})
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/trace22.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    for w, (a, b) in WIN.items():
        print("== 구간", w); print(D[(D.tb >= a) & (D.tb <= b)].round(3).to_string())


RELAX = {"게이트 넓힘 g0 0.07→0.12, g1 0.05→0.10": dict(g0=0.12, g1=0.10), "자라기 창 g_grow_max 0.10→0.20": dict(g_grow_max=0.20),
         "다듬기 trim 0.04→0.08": dict(trim=0.08), "맞춤 점 fit_nmax 80→200": dict(fit_nmax=200), "곡률 상한 k_abs_max 3→5": dict(k_abs_max=5.0),
         "가운데 곡률 급변 dk_step 0.8→2.0": dict(dk_step=2.0), "급점프 jump 0.10→0.20, jump_frames 6→2": dict(jump=0.20, jump_frames=2),
         "가상선 재획득 완화(점 10·길이 0.15·곡률차 3)": dict(reacq_pts=10, reacq_span=0.15, reacq_dk=3.0), "폭 범위 0.38~0.95→0.30~1.20": dict(w_min=0.30, w_max=1.20),
         "guard2 끔": dict(guard=False), "기억 폭 범위 0.45~0.80→0.45~1.00": dict(w_mem_hi=1.00),
         "본 끝 너머 연장 extrap 0.25→0.0": dict(extrap=0.0), "본 끝 너머 연장 extrap 0.25→0.6": dict(extrap=0.6)}


def relax():
    OTHER = ["lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]
    kap = {}
    def metrics(bag, rows):
        if bag not in kap:
            from scipy.ndimage import gaussian_filter1d as gf
            po = M.pose_v2(bag); xs, ys = gf(po["x"], 3), gf(po["y"], 3); ds = np.hypot(np.gradient(xs), np.gradient(ys))
            hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs))); kap[bag] = (po["t"], gf(np.nan_to_num(np.where(ds > 0.003, np.gradient(hh) / np.maximum(ds, 1e-3), np.nan)), 2))
        t, k = kap[bag]; A = pd.DataFrame(rows); A["kap"] = np.interp(A.t, t, k); A = A[A.v > 0.12]
        cor = A[A.kap < -0.6]; stt = A[A.kap.abs() < 0.2]
        return dict(corr=float(np.corrcoef(A.rep, A.rec)[0, 1]), opp=100 * float((cor.rep > 0.05).mean()), st10=100 * float((stt.rep.abs() > np.radians(10)).mean()))
    out = []
    for name, q in [("지금(perline 그대로)", None)] + list(RELAX.items()):
        rr = pd.DataFrame(replay(BAG, q=q))
        a = rr[(rr.tb >= WIN["A"][0]) & (rr.tb <= WIN["A"][1])]; b = rr[(rr.tb >= WIN["B"][0]) & (rr.tb <= WIN["B"][1])]
        r = dict(규칙=name, A_k_far평균=float(a.k_far.mean()), A_조향평균=float(a.rep.mean()), A_우최대첫시각=float(a.tb[a.rep < -0.30].min()) if (a.rep < -0.30).any() else np.nan,
                 B_좌조향장면=int((b.rep > 0.05).sum()), B_장면=len(b))
        o = [metrics(bg, replay(bg, q=q)) for bg in OTHER]
        r.update(다른bag_상관=np.mean([x["corr"] for x in o]), 다른bag_코너반대=np.mean([x["opp"] for x in o]), 다른bag_직선10도=np.mean([x["st10"] for x in o]))
        out.append(r); print(r, flush=True)
    R = pd.DataFrame(out); R.to_csv(M.HERE / "out/relax22.csv", index=False, encoding="utf-8-sig"); pd.set_option("display.width", 250); print(R.round(3).to_string())


if __name__ == "__main__":
    trace() if sys.argv[1] == "trace" else relax()
