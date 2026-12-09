"""노드 콜백 간격 dt 복원: debug 의 k_far 는 k_far += min(1, dt/0.1)·(k_far_raw - k_far) (lane_core PurePursuit).
k_far_raw = lp_c[2] + lp_c[3]·min(Ld + travel + 0.5, 2.0), lp_c = 노드 corner() 를 기록 lp 에 그대로 적용, travel ≈ v·0.15.
반환: 장면별 dt 추정 (못 구하면 nan)"""
import numpy as np
import carnode as CN
from tt02_lane_follow import f_corner, lane_core as LC


def kf_dt(bag, d, thr=0.003):
    lf, veh, _ = CN.bag_params(bag)
    q = {k: lf[k] for k in ("dmax", "k_ref")}; off = float(lf.get("lat_offset", 0.0))
    if off != 0.0:
        q["dmax"] = max(0.0, min(q["dmax"], float(lf["lat_total_max"]) - abs(off)))
    dbg = d["dbg"]; kf = dbg[:, 5]; Ld = dbg[:, 6]; v = dbg[:, 8]
    lpc = []
    for p in dbg[:, 1:5]:
        p = p.astype(float).copy(); p[0] += off / max(np.cos(p[1]), 0.5)
        lpc.append(f_corner.inside_path(LC, p, q) if lf.get("corner_mode", "inside") == "inside" else p)
    lpc = np.array(lpc)
    raw = lpc[:, 2] + lpc[:, 3] * np.minimum(Ld + np.maximum(v, 0) * 0.15 + 0.5, 2.0)
    den = raw[1:] - kf[:-1]; a = (kf[1:] - kf[:-1]) / np.where(np.abs(den) > thr, den, np.nan)
    dt = np.r_[np.nan, np.where((a > 0.05) & (a < 0.98), 0.1 * a, np.nan)]
    return dt
