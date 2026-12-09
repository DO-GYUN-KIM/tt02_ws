"""열린 루프 2단: 녹화 영상 -> CPU seg_v4 (cpu_pts.py) -> 차 노드. 같은 장면(header stamp 로 짝)·복원 시각(kf)·기록 v_enc.
인식 재현도(기록 /lane/points 와 CPU 점의 거리)도 같이. python ol_cpu.py BAG"""
import sys, numpy as np, pandas as pd
from scipy.spatial import cKDTree
import carnode as CN, kf_dt, ol_car as O
bag = sys.argv[1]
d = np.load(CN.HERE / "bagx" / f"{bag}.npz"); c = np.load(CN.HERE / "bagx" / f"{bag}_cpu.npz")
st = d["steer"]; dbg = d["dbg"]; off = np.r_[0, np.cumsum(d["pts_n"])]; offc = np.r_[0, np.cumsum(c["n"])]
cpu = {round(float(s), 6): k for k, s in enumerate(c["st"])}
K = pd.read_csv(CN.HERE / "out/ol_car_bag_kf.csv"); K = K[K.bag == bag]; pidx = dict(zip(np.round(K.t.values, 6), K.pidx.values))
dtk = kf_dt.kf_dt(bag, d); dr = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr))
lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh)
rows = []; fid = []
for j in range(len(st)):
    i = pidx.get(round(st[j, 0], 6))
    if i is None: continue
    k = cpu.get(round(float(d["pts_st"][int(i)]), 6))
    if k is None: continue
    P = c["xy"][offc[k]:offc[k + 1]].astype(float); R = d["pts_xy"][off[int(i)]:off[int(i) + 1]].astype(float)
    if len(P) and len(R):
        a, _ = cKDTree(P).query(R); b, _ = cKDTree(R).query(P); fid.append((np.median(a), np.mean(a < 0.02), np.mean(b < 0.02), len(P), len(R)))
    dc, _, _ = CN.step(nd, P, TK[j], dbg[j, 8])
    rows.append(dict(bag=bag, t=st[j, 0], v_enc=dbg[j, 8], rec=st[j, 1], rep=dc, mode_rec=dbg[j, 7], mode_rep=0))
D = pd.DataFrame(rows); ic = O.icp_curv(bag); D["kap"] = np.interp(D.t, ic[0], ic[1], left=np.nan, right=np.nan)
F = np.array(fid)
print("인식 재현: 기록점->CPU점 거리 중앙 %.1f cm, 기록점 중 2 cm 안 %.0f%%, CPU점 중 2 cm 안 %.0f%%, 점 수 CPU %.0f / 기록 %.0f" % (100 * np.median(F[:, 0]), 100 * F[:, 1].mean(), 100 * F[:, 2].mean(), F[:, 3].mean(), F[:, 4].mean()))
D["e0_rec"] = D["e0_rep"] = D["k0_rec"] = D["k0_rep"] = 0
S = O.summ(D); pd.set_option("display.width", 220); print(S.round(3).to_string())
D.to_csv(CN.HERE / f"out/ol_cpu_{bag}.csv", index=False); S.to_csv(CN.HERE / f"out/ol_cpu_{bag}_summary.csv", index=False)
