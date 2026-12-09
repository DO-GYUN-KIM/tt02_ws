"""Replay lane pipeline (area_edges -> perline -> PP2 + corner modifier) like lane_points_node/lane_follow_node.
usage: run.py VERDIR data.pkl out.csv [recorded]   (recorded = feed car's /lane/points instead of recomputing)"""
import sys, math, pickle, csv, re
from types import SimpleNamespace
import numpy as np, cv2, yaml

ver, src, out = sys.argv[1:4]
use_rec = len(sys.argv) > 4 and sys.argv[4] == "recorded"
sys.path.insert(0, ver)
import tt02_lane_follow.lane_core as LC
from tt02_lane_follow.perline import PerLineEstimator
from tt02_lane_follow.plfast import FastLC
from tt02_lane_follow.f_corner import corner_path
from tt02_lane_follow import area_edges as AE
from tt02_lane_follow.park_vision import ground_xy

veh = SimpleNamespace(wb=0.257, max_left=0.311, max_right=0.328, cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0)
cfg = yaml.safe_load(open(ver + "/cfg.yaml", encoding="utf8"))["lane_follow"]["ros__parameters"]
DEF = dict(controller="PP2", v_set=0.4, tau_cam=0.10, tau_act=0.05, steer_gain=1.0, pp_ref="rear", Ld0=0.40, kv=0.30,
           Ld_min=0.45, Ld_max=1.10, corner_lookahead=0.0, lpf_tau=0.06, ff_gain=0.5, ds_far=0.5, a_lat_max=0.3, v_min=0.35,
           accel=0.4, decel=1.0, steer_slow_frac=0.7, v_steer=0.45, lane_width=0.52, gate=0.12, hold_s=1.0,
           lat_offset=-0.08, lat_straight_only=True, lat_k_lo=0.3, lat_k_hi=0.6, lat_total_max=0.12, corner_mode="inside",
           dmax=0.125, k_ref=1.0, d_in=0.15, in_k_min=0.4, in_min_pts=10, in_min_span=0.15, in_gate_in=0.10, in_gate_out=0.18,
           in_extrap=0.3, in_lim=0.23)
g = {**DEF, **cfg}
pp = dict(L=veh.wb, delta_max=veh.max_left, delta_right=veh.max_right, ref_front=g["pp_ref"] == "front", steer_gain=g["steer_gain"],
          Ld0=g["Ld0"], kv=g["kv"], Ld_min=g["Ld_min"], Ld_max=g["Ld_max"], delay_comp=True, tau_cam=g["tau_cam"], tau_act=g["tau_act"],
          lpf_tau=g["lpf_tau"], ff_on=True, ff_gain=g["ff_gain"], ds_far=g["ds_far"], slow_on=True, a_lat_max=g["a_lat_max"],
          v_min=g["v_min"], accel=g["accel"], decel=g["decel"])
if "corner_lookahead" in LC.PPParams.__dataclass_fields__:
    pp["corner_lookahead"] = g["corner_lookahead"]
F = LC.LaneFollower(LC.PurePursuit(LC.PPParams(**pp)), LC.LaneParams(lane_width=g["lane_width"], gate=g["gate"], hold_s=g["hold_s"]),
                    tau_act=g["tau_act"])
F.est = PerLineEstimator(FastLC)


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
d = pickle.load(open(src, "rb"))
K, Dd, T = d["K"], d["D"], d["topics"]


def ug(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float)
    if not len(u):
        return u, v
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, Dd, P=K).reshape(-1, 2)
    return ground_xy(K, veh, q[:, 0].astype(float), q[:, 1].astype(float))


# route_side timeline from lane_points rosout
side_ev = []
for t, name, msg in T["/rosout"]:
    m = re.search(r"갈림길 방향: (\S+)", msg)
    if m and "lane_points" in name:
        side_ev.append((t, m.group(1) if m.group(1) in ("L", "R") else ""))
dbg = T["/lane_follow/debug"]; dbg_t = np.array([x[0] for x in dbg])
raw = T["/lane_follow_raw/steer_rad"]; raw_t = np.array([x[0] for x in raw]); raw_v = np.array([x[1] for x in raw])
ms = T["/mission/state"]; ms_t = np.array([x[0] for x in ms]) if ms else np.zeros(0)
od = T["/odom"]; od_a = np.array(od) if od else np.zeros((0, 6))
lp_rec = {round(s, 6): (t, a) for (t, s, a) in T["/lane/points"]}
t0 = T["/lane/points"][0][0]
rows = []; PTS = []
for (tcam, stamp, U, V) in d["frames"]:
    t_lp, rec_pts = lp_rec[round(stamp, 6)]
    side = ""
    for ts, s in side_ev:
        if ts <= t_lp:
            side = s
    F.est.prefer = side or None; F.est.prefer_force = side in ("L", "R")
    if use_rec:
        pts = rec_pts.astype(float)
    else:
        am = AE.area_mask_small(U, V, prefer=side)
        G, info = AE.fit_area_lines(am, ug, roi_row=180, x_max=veh.cam_x + 1.30, tol=0.025, w_min=0.35, w_max=0.85,
                                    lshift=0.03, lshift_rmax=2.0, par_tol=0.0, prefer=side)
        X, Y = np.asarray(G[0], float), np.asarray(G[1], float)
        ok = np.isfinite(X) & (X - veh.cam_x <= 1.30) & (np.abs(Y) <= 0.60)
        pts = np.c_[X[ok], Y[ok]]
    i = np.searchsorted(dbg_t, t_lp) - 1
    v_meas = float(dbg[i][1][7]) if i >= 0 else 0.0
    v_set = float(g["v_set"])
    dm = veh.max_left if F.last[0] > 0 else veh.max_right
    if abs(F.last[0]) > g["steer_slow_frac"] * dm:
        v_set = min(v_set, g["v_steer"])
    t_now = t_lp
    dlt, v, info = F.on_frame(pts, t_now - g["tau_cam"], t_now, v_meas, v_set)
    j = np.searchsorted(raw_t, t_lp - 1e-4)
    rec = float(raw_v[j]) if j < len(raw_v) and raw_t[j] - t_lp < 0.2 else float("nan")
    k = np.searchsorted(ms_t, t_lp) - 1
    mode = int(ms[k][1][2]) if k >= 0 and len(ms[k][1]) > 2 else -1
    if len(od_a):
        o = np.searchsorted(od_a[:, 0], t_lp); o = min(max(o, 0), len(od_a) - 1); wz = od_a[o, 5]; vod = od_a[o, 4]
    else:
        wz = vod = float("nan")
    lp = info.get("lp", np.zeros(4))
    PTS.append((t_lp, np.asarray(pts, np.float32)))
    rows.append([t_lp - t0, math.degrees(dlt), math.degrees(rec), info["mode"], v_meas, v, wz, vod, mode, side,
                 float(lp[0]), math.degrees(float(lp[1])), float(lp[2]), float(lp[3]), float(info.get("k_far", 0.0)), len(pts)])
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("t steer rec mode v_meas v_cmd wz v_odom mis side e0 psi k0 k1 kfar npts".split())
    w.writerows(rows)
pickle.dump(PTS, open(out.replace('.csv', '_pts.pkl'), 'wb'))
print(out, len(rows))
