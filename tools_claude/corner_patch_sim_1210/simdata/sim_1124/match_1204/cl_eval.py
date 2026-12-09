"""닫힌 루프 판정: sim 궤적 vs 실제 v2 궤적. 횡방향 차이 RMS(직선/코너), 차선 이탈 수·위치(dep2 기준: 한쪽 앞·뒤 바퀴가 선 바깥 가장자리 넘음).
python cl_eval.py  -> out/cl_summary.csv"""
import sys, glob, math, pathlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import mcommon as M

TAPE_HALF, TIRE_HALF = 0.010, 0.0125; THR = TAPE_HALF + TIRE_HALF
TRF, TRR, WB = 0.1738, 0.1829, 0.257


def wheels(x, y, h):
    c, s = math.cos(h), math.sin(h); n = np.array([-s, c]); f = np.array([c, s]); r = np.array([x, y])
    return {"FL": r + WB * f + n * TRF / 2, "FR": r + WB * f - n * TRF / 2, "RL": r + n * TRR / 2, "RR": r - n * TRR / 2}


def departures(tr, X, Y, H):
    """반환: 장면별 이탈 여부, 갈림 구역 여부, 트랙 진행 s"""
    dep = np.zeros(len(X), bool); fork = np.zeros(len(X), bool); S = np.zeros(len(X))
    for k in range(len(X)):
        fork[k] = (Y[k] < 1.9) and (1.5 < X[k] < 8.75)
        i, e, _ = tr.nearest(X[k], Y[k]); S[k] = tr.s[i[0]]
        if fork[k]: continue
        mg = {}
        for kk, pw in wheels(X[k], Y[k], H[k]).items():
            iw, ew, _ = tr.nearest(*pw); iw = iw[0]; ew = ew[0]
            mg[kk] = tr.dL[iw] - ew if kk[1] == "L" else tr.dR[iw] + ew
        dep[k] = (mg["FL"] < -THR and mg["RL"] < -THR) or (mg["FR"] < -THR and mg["RR"] < -THR)
    return dep, fork, S


def events(dep, S):
    on = np.nonzero(np.diff(np.r_[0, dep.astype(int)]) == 1)[0]
    return [float(S[i]) for i in on if S[i] > 0.3]     # 트랙 시작점 이전(출발선 뒤 s=0 투영)은 뺌


def evaluate(f, tr):
    z = np.load(f); p = z["path"]; t0, t1 = float(z["t0"]), float(z["t_end"])
    import re
    bag = re.search(r"(lane_run_\d+_\d+(?:_area)?)", pathlib.Path(f).stem).group(1)
    po = M.pose_v2(bag); m = (po["t"] >= t0) & (po["t"] <= t1)
    R = np.c_[po["x"][m], po["y"][m]]; Rh = po["h"][m]
    # 실제 경로 조밀 재표본 (1 cm)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]; ss = np.arange(0, s[-1], 0.01)
    Rd = np.c_[np.interp(ss, s, R[:, 0]), np.interp(ss, s, R[:, 1])]; Rhd = np.interp(ss, s, np.unwrap(Rh))
    T = cKDTree(Rd)
    # 진행이 겹치는 구간만: sim 점에서 가장 가까운 실제 점, 실제 진행 방향 법선으로 부호
    d, j = T.query(p[:, 1:3])
    nrm = np.c_[-np.sin(Rhd[j]), np.cos(Rhd[j])]
    lat = ((p[:, 1:3] - Rd[j]) * nrm).sum(1)
    ii, _, _ = tr.nearest(p[:, 1], p[:, 2])
    kap = np.array([np.mean(tr.k[i:min(len(tr.k), i + 40)]) for i in ii])
    fork = (p[:, 2] < 1.9) & (p[:, 1] > 1.5) & (p[:, 1] < 8.75)
    valid = j < len(Rd) - 5          # 실제 경로 끝을 넘은 sim 부분은 뺌
    out = dict(file=pathlib.Path(f).name, bag=bag, sim_len=float(np.sum(np.hypot(*np.diff(p[:, 1:3], axis=0).T))), real_len=float(s[-1]))
    for nm, q in (("직선", (np.abs(kap) <= 0.4) & ~fork), ("코너", (np.abs(kap) > 0.4) & ~fork), ("갈림", fork), ("전체", np.ones(len(p), bool))):
        q = q & valid
        out[f"rms_{nm}_cm"] = 100 * float(np.sqrt(np.mean(lat[q] ** 2))) if q.sum() > 10 else np.nan
        out[f"max_{nm}_cm"] = 100 * float(np.max(np.abs(lat[q]))) if q.sum() > 10 else np.nan
    dS, fS, SS = departures(tr, p[:, 1], p[:, 2], p[:, 3])
    dR, fR, SR = departures(tr, po["x"][m], po["y"][m], po["h"][m])
    out["dep_sim"] = events(dS, SS); out["dep_real"] = events(dR, SR)
    out["n_dep_sim"] = len(out["dep_sim"]); out["n_dep_real"] = len(out["dep_real"])
    return out, lat, kap, p


if __name__ == "__main__":
    tr = M.Track()
    fs = sys.argv[1:] if len(sys.argv) > 1 else sorted(glob.glob(str(M.HERE / "out" / "cl_*.npz")))
    rows = [evaluate(f, tr)[0] for f in fs]
    S = pd.DataFrame(rows); S.to_csv(M.HERE / "out/cl_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(S.round(2).to_string())
