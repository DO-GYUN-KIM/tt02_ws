"""12-02 closed-loop sim: car-like lane_core + PP2, corner fixes. [sim]"""
import sys, os, csv, math, time, json, pathlib
import numpy as np
B = pathlib.Path("/tmp/claude-0/sim")
sys.path.insert(0, str(B/"sim_1124/sim")); sys.path.insert(0, str(B/"lane_eval_1130/sim3"))
import yaml
import world, lane_core as LC, corner_opts
CFG = yaml.safe_load(open(B/"lane_eval_1130/sim3/sim3.yaml", encoding="utf-8"))
_Base = world.LaneFollower
CAR_CTRL = dict(a_lat_max=0.3, v_min=0.35, tau_cam=0.10)   # car lane_test values
CORNERS = [(7.3, 9.3), (11.6, 13.6), (18.8, 22.3), (24.1, 26.0)]

def ff_fix_lp(lp, pts, st, q):
    """far-point preview: cubic residual of points vs current curve -> k1 for control only"""
    if pts is None or len(pts) < q["n_min"]:
        return lp
    C, psi = LC.LaneModel.samples(lp)
    d, s = LC.signed_dist(pts, C, psi); s = s * (LC.S_GRID[1] - LC.S_GRID[0])
    w2 = 0.26
    side = np.where(d > 0, 1.0, -1.0)
    r = d - side * w2
    m = (s > q["s0"]) & (s < q["s1"]) & (np.abs(r) < q["gate"])
    if m.sum() < q["n_min"] or np.ptp(s[m]) < q["span"]:
        dk = 0.0
    else:
        S = s[m]; A = np.c_[np.ones_like(S), S, S**2, S**3]
        coef = np.linalg.lstsq(A, r[m], rcond=None)[0]
        dk = float(np.clip(6 * coef[3], -q["dk_max"], q["dk_max"]))
    st["dk"] = st.get("dk", 0.0) + q["alpha"] * (dk - st.get("dk", 0.0))
    out = np.array(lp, float).copy(); out[3] += st["dk"]
    return out

FFQ = dict(n_min=15, s0=0.3, s1=1.6, gate=0.10, span=0.5, dk_max=3.0, alpha=0.5)

def factory(path, dmax, ff, gk=0.0):
    class F(_Base):
        def __init__(self, ctrl, lp, tau_act=0.05):
            super().__init__(ctrl, lp, tau_act=tau_act)
            if gk > 0:
                C = self.ctrl; orig = C.step
                def step(lp_, t_img, t_now, v_meas, v_set):
                    d, v, info = orig(lp_, t_img, t_now, v_meas, v_set)
                    k = lp_[2] + lp_[3] * info["Ld"]
                    d2 = (1 - gk) * d + gk * math.atan(C.p.L * k)
                    d2 = max(-C.p.delta_max, min(C.p.delta_max, d2))
                    C.hist.d[-1] = d2
                    return d2, v, info
                C.step = step
            self._pts = None; self._st = {}
            q = dict(CFG["corner"]); q["dmax"] = dmax
            def mod(lp_, t_):
                if ff: lp_ = ff_fix_lp(lp_, self._pts, self._st, FFQ)
                if path != "center": lp_ = corner_opts.offset_path(LC, lp_, path, q)
                return lp_, None
            if ff or path != "center": self.modifier = mod
        def on_frame(self, pts, *a, **k):
            self._pts = pts
            return super().on_frame(pts, *a, **k)
    return F

VAR = {"B0.15": ("inside", 0.15, False),
       "FFk0.3": ("center", 0.125, False, 0.3), "FFk0.5": ("center", 0.125, False, 0.5),
       "B0.125+FFk0.3": ("inside", 0.125, False, 0.3), "B0.20+FFk0.3": ("inside", 0.20, False, 0.3),"C_중앙": ("center", 0.125, False), "B0.125": ("inside", 0.125, False), "B0.20": ("inside", 0.20, False),
       "FF": ("center", 0.125, True), "B0.125+FF": ("inside", 0.125, True), "B0.20+FF": ("inside", 0.20, True)}

def job(a):
    var, noise, seed, tau_real = a
    path, dmax, ff, *g = VAR[var]
    world.LaneFollower = factory(path, dmax, ff, *(g or [0.0]))
    det_over = dict(CFG["noise_levels"][noise]); det_over["tau_cam"] = tau_real
    r = world.run("B", "PP2", 0.6, "B_분할", seed, log=False, det_over=det_over,
                  ctrl_kw=dict(CAR_CTRL), prefer_zones=CFG["prefer_zones"])
    S = r["summary"]; M = r["met"]
    t, ec, mg, dep, kr, vv, ss = M.T
    out = dict(var=var, noise=noise, seed=seed, tau_real=tau_real, status=S["status"], done=S["done"],
               dep=S["dep_events"], margin=S["margin_min_cm"], prog=S["prog_m"], time=S["time_s"], v_mean=S["v_mean"])
    for i, (a0, a1) in enumerate(CORNERS):
        w = (ss >= a0) & (ss <= a1)
        if w.any():
            dd = dep[w].astype(bool); ev = int(dd.any())
            out[f"c{i+1}_dep"] = ev; out[f"c{i+1}_mg"] = round(100*float(mg[w].min()), 1)
        else:
            out[f"c{i+1}_dep"] = None; out[f"c{i+1}_mg"] = None
    return out

if __name__ == "__main__":
    from multiprocessing import Pool
    vars_ = sys.argv[1].split(","); noises = sys.argv[2].split(","); seeds = range(int(sys.argv[3]), int(sys.argv[4]))
    taus = [float(x) for x in sys.argv[5].split(",")]; outf = sys.argv[6]
    J = [(v, n, s, tr) for v in vars_ for n in noises for s in seeds for tr in taus]
    t0 = time.time()
    with Pool(4) as p:
        with open(outf, "a") as f:
            for o in p.imap_unordered(job, J):
                f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
    print("n", len(J), "sec", round(time.time()-t0))
