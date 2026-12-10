"""Closed-loop lap sim on the track drawing: synthetic area mask -> version's area_edges -> perline -> PP2+corner (same build as run.py)
-> steer chain (latency, dead time, 1st-order lag, optional backlash/bias) -> kinematic bicycle. Official tire-exit judge.
usage: sim.py VERDIR COND SEED OUT.pkl
COND keys (json): v_set, geo(0 = camera as car assumes, 1 = h 0.234 pitch 22.4 real), jit (mask edge noise prob), far (far-cut prob),
                  bl (backlash rad), bias (rad, + left), lag (steer tau), dead (dead time), lat0, dh0 (start offsets; else random by seed)"""
import sys, math, json, pickle, pathlib
from types import SimpleNamespace
import numpy as np, cv2, yaml

ver, cond, seed, out = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
MH = "/tmp/simroot/sim_1124/match_1204"
sys.path.insert(0, MH); sys.path.insert(0, ver)
import mcommon as M, judge as J
import tt02_lane_follow.lane_core as LC
from tt02_lane_follow.perline import PerLineEstimator
from tt02_lane_follow.plfast import FastLC
from tt02_lane_follow.f_corner import corner_path
from tt02_lane_follow import area_edges as AE
from tt02_lane_follow.park_vision import ground_xy

rng = np.random.default_rng(seed)
TR = M.Track()
RD = np.load("/tmp/cs/road.npz"); ROAD = RD["road"].astype(bool); RES = float(RD["res"]); RH, RW = ROAD.shape
K = np.load(MH + "/bagx/lane_run_1203_193800.npz")["K"].astype(float)
veh = SimpleNamespace(wb=0.257, max_left=0.311, max_right=0.328, cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0)
vtrue = SimpleNamespace(**vars(veh))
if cond.get("geo"):
    vtrue.cam_h, vtrue.cam_pitch_deg = 0.234, 22.4

# ---------------- follower, same as run.py
cfg = yaml.safe_load(open(ver + "/cfg.yaml", encoding="utf8"))["lane_follow"]["ros__parameters"]
DEF = dict(controller="PP2", v_set=0.4, tau_cam=0.10, tau_act=0.05, steer_gain=1.0, pp_ref="rear", Ld0=0.40, kv=0.30,
           Ld_min=0.45, Ld_max=1.10, corner_lookahead=0.0, lpf_tau=0.06, ff_gain=0.5, ds_far=0.5, a_lat_max=0.3, v_min=0.35,
           accel=0.4, decel=1.0, steer_slow_frac=0.7, v_steer=0.45, lane_width=0.52, gate=0.12, hold_s=1.0,
           lat_offset=-0.08, lat_straight_only=True, lat_k_lo=0.3, lat_k_hi=0.6, lat_total_max=0.12, corner_mode="inside",
           dmax=0.125, k_ref=1.0, d_in=0.15, in_k_min=0.4, in_min_pts=10, in_min_span=0.15, in_gate_in=0.10, in_gate_out=0.18,
           in_extrap=0.3, in_lim=0.23)
g = {**DEF, **cfg}
if "v_set" in cond:
    g["v_set"] = cond["v_set"]
g.update(cond.get("cfg", {}))
pp = dict(L=veh.wb, delta_max=veh.max_left, delta_right=veh.max_right, ref_front=g["pp_ref"] == "front", steer_gain=g["steer_gain"],
          Ld0=g["Ld0"], kv=g["kv"], Ld_min=g["Ld_min"], Ld_max=g["Ld_max"], delay_comp=True, tau_cam=g["tau_cam"], tau_act=g["tau_act"],
          lpf_tau=g["lpf_tau"], ff_on=True, ff_gain=g["ff_gain"], ds_far=g["ds_far"], slow_on=True, a_lat_max=g["a_lat_max"],
          v_min=g["v_min"], accel=g["accel"], decel=g["decel"])
if "corner_lookahead" in LC.PPParams.__dataclass_fields__:
    pp["corner_lookahead"] = g["corner_lookahead"]
for _k in LC.PPParams.__dataclass_fields__:
    if _k in cond.get("cfg", {}): pp[_k] = cond["cfg"][_k]
F = LC.LaneFollower(LC.PurePursuit(LC.PPParams(**pp)), LC.LaneParams(lane_width=g["lane_width"], gate=g["gate"], hold_s=g["hold_s"]),
                    tau_act=g["tau_act"])
F.est = PerLineEstimator(FastLC, {k: v for k, v in cond.get("cfg", {}).items() if k.startswith("obs_k")})


def corner(lp, pts):
    off = float(g["lat_offset"])
    if off and g["lat_straight_only"]:
        kbar = abs(float(lp[2]) + float(lp[3]) * 0.6)
        off *= float(np.clip((g["lat_k_hi"] - kbar) / max(g["lat_k_hi"] - g["lat_k_lo"], 1e-3), 0, 1))
    if off:
        lp = np.array(lp, float).copy(); lp[0] += off / max(math.cos(lp[1]), 0.5)
    q = {k: g[k] for k in ("dmax", "k_ref", "d_in", "in_k_min", "in_min_pts", "in_min_span", "in_gate_in", "in_gate_out", "in_extrap", "in_lim")}
    if off:
        q["dmax"] = max(0.0, min(q["dmax"], g["lat_total_max"] - abs(off)))
        q["in_lim"] = max(0.0, min(q["in_lim"], g["lat_total_max"] - abs(off)))
    q["corner_mode"] = g["corner_mode"]
    return corner_path(LC, lp, pts, F.est.w, q, None)


F.modifier = corner
ug = lambda u, v: ground_xy(K, veh, np.asarray(u, float), np.asarray(v, float))   # synthetic image is already undistorted

# ---------------- synthetic area mask grid (cell 2 px, rows >= 180)
CELL = 2; ROI = 180
vv, uu = np.mgrid[ROI // CELL:480 // CELL, 0:640 // CELL]
Uc = (uu + 0.5) * CELL; Vc = (vv + 0.5) * CELL
GX, GY = ground_xy(K, vtrue, Uc.ravel(), Vc.ravel())
GOK = np.isfinite(GX) & (GX - vtrue.cam_x < 3.0)
GX = np.where(GOK, GX, 0); GY = np.where(GOK, GY, 0)
SH = vv.shape


def make_mask(x, y, h):
    c, s = math.cos(h), math.sin(h)
    wx = x + c * GX - s * GY; wy = y + s * GX + c * GY
    ix = (wx / RES).astype(int); iy = (RH - 1 - (wy / RES)).astype(int)
    ok = GOK & (ix >= 0) & (ix < RW) & (iy >= 0) & (iy < RH)
    inside = np.zeros(len(GX), bool); inside[ok] = ROAD[iy[ok], ix[ok]]
    if cond.get("xmax"):
        inside &= GX <= cond["xmax"]
    m = inside.reshape(SH).astype(np.uint8)
    # noise: edge jitter (model boundary wobble), far cut (far area missed)
    if cond.get("jit", 0) and rng.random() < cond["jit"]:
        k = np.ones((3, 3), np.uint8)
        m = cv2.dilate(m, k) if rng.random() < 0.5 else cv2.erode(m, k)
    if cond.get("far", 0) and rng.random() < cond["far"]:
        r = int(rng.uniform(0.15, 0.45) * SH[0]); m[:r] = 0
    v_, u_ = np.nonzero(m)
    return ((u_ + 0.5) * CELL).astype(np.float32), ((v_ + ROI // CELL + 0.5) * CELL).astype(np.float32)


def route_side(s):
    return "R" if 13.3 <= s <= 19.6 else ""


def start_pose(s0, lat, dh):
    i = int(np.argmin(np.abs(TR.s - s0)))
    x, y = TR.xy[i] + TR.n[i] * lat
    return float(x), float(y), float(TR.th[i] + dh)


S0, S1 = cond.get("s0", 0.3), cond.get("s1", 29.6)
lat0 = cond.get("lat0", float(rng.uniform(-0.03, 0.03))); dh0 = cond.get("dh0", float(math.radians(rng.uniform(-2, 2))))
x, y, h = start_pose(S0, lat0, dh0)
dmaxL, dmaxR = math.atan(0.257 / 0.80), math.atan(0.257 / 0.77)
DT = 0.005; t = 0.0; delta = 0.0; dphys = 0.0
CAM_LAT = cond.get("cam_lat", 0.10); CMD = 0.02 + cond.get("dead", 0.08); TAU = cond.get("lag", 0.15)
BL = cond.get("bl", 0.0); BIAS = cond.get("bias", 0.0)
v = 0.0; vcmd = 0.0; VTAU = 0.3
hist = []; pend = []; t_cap = 0.0
path = []; frames = []; MS = []; res = dict(ok=True, reason="")
t_zero = None
while t < 120.0:
    if t >= t_cap - 1e-9:
        ii, _, _ = TR.nearest(x, y); s_now = float(TR.s[ii[0]])
        U, V = make_mask(x, y, h)
        pend.append((t + CAM_LAT, U, V, route_side(s_now))); t_cap += 1 / 30
    while pend and pend[0][0] <= t + 1e-9:
        tn, U, V, side = pend.pop(0)
        F.est.prefer = side or None; F.est.prefer_force = side in ("L", "R")
        am = AE.area_mask_small(U, V, prefer=side)
        G, info = AE.fit_area_lines(am, ug, roi_row=180, x_max=veh.cam_x + 1.30, tol=0.025, w_min=0.35, w_max=0.85,
                                    lshift=0.03, lshift_rmax=2.0, par_tol=0.0, prefer=side, **{k[5:]: v for k, v in cond.get("cfg", {}).items() if k.startswith("area_geo")})
        X_, Y_ = np.asarray(G[0], float), np.asarray(G[1], float)
        ok = np.isfinite(X_) & (X_ - veh.cam_x <= 1.30) & (np.abs(Y_) <= 0.60)
        pts = np.c_[X_[ok], Y_[ok]]
        v_set = float(g["v_set"])
        dm = veh.max_left if F.last[0] > 0 else veh.max_right
        if abs(F.last[0]) > g["steer_slow_frac"] * dm:
            v_set = min(v_set, g["v_steer"])
        vm = max(0.0, v + rng.normal(0, 0.02))
        d, vc, inf = F.on_frame(pts, tn - g["tau_cam"], tn, vm, v_set)
        hist.append((tn + CMD, float(d))); vcmd = min(float(vc), 0.8)
        lp = inf.get("lp", np.zeros(4))
        frames.append((tn, float(d), inf["mode"], len(pts), float(lp[0]), float(lp[2]), side))
        if cond.get("save"):
            MS.append((tn, vm, v_set, side, np.packbits(am)))
    while len(hist) > 1 and hist[1][0] <= t:
        hist.pop(0)
    if hist and hist[0][0] <= t:
        tgt = max(-dmaxR, min(dmaxL, hist[0][1]))
        delta += min(1.0, DT / TAU) * (tgt - delta)
    # backlash: wheel follows servo only outside +-BL/2 band
    if delta - dphys > BL / 2: dphys = delta - BL / 2
    elif dphys - delta > BL / 2: dphys = delta + BL / 2
    dw = dphys + BIAS
    v += min(1.0, DT / VTAU) * (vcmd - v)
    if vcmd <= 0.01 and t > 2.0:
        t_zero = t if t_zero is None else t_zero
        if t - t_zero > 1.5:
            res.update(ok=False, reason="stop"); break
    else:
        t_zero = None
    x += v * math.cos(h) * DT; y += v * math.sin(h) * DT; h += v * math.tan(dw) / 0.257 * DT
    t += DT
    if int(round(t / DT)) % 4 == 0:
        ii, e, _ = TR.nearest(x, y); s = float(TR.s[ii[0]])
        path.append((t, x, y, h, dw, s, v, float(e[0])))
        if abs(e[0]) > 0.6 and not (13.3 < s < 19.9):
            res.update(ok=False, reason="far_off"); break
        if s >= S1:
            break
P = np.array(path)
res.update(path=P, frames=frames, masks=MS, cond=cond, seed=seed, ver=ver, lat0=lat0, dh0=dh0, t_end=t, s_end=float(P[-1, 5]))
pickle.dump(res, open(out, "wb"))
print(out, res["reason"] or "ok", "s_end %.2f t %.1f" % (res["s_end"], t))
