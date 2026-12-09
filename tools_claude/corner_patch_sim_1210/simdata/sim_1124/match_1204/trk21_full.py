"""21절 보조: 고정폭(old) 추적기로 바꾸면 전 구간에서 무엇이 나빠지나 (trk21 점 캐시, CPU conf 0.3·0.2).
지표: 기록 조향과 상관, 코너 반대 조향(경로 곡률 < −0.6, v2 위치는 구간 고르기에만), 직선 > 10°, 놓침(lost) 비율."""
import glob, numpy as np, pandas as pd
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC
from scipy.ndimage import gaussian_filter1d as gf
rows = []
for f in sorted(glob.glob(str(M.HERE / "out/trk21_pts_*.npz"))):
    bag = f.split("trk21_pts_")[1][:-4]; z = np.load(f, allow_pickle=True); PTS = z["PTS"].item()
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); st = d["steer"]; P2 = MC.pairs(bag); dbg = d["dbg"]; po = M.pose_v2(bag)
    xs, ys = gf(po["x"], 3), gf(po["y"], 3); ds = np.hypot(np.gradient(xs), np.gradient(ys)); hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    kap = gf(np.nan_to_num(np.where(ds > 0.003, np.gradient(hh) / np.maximum(ds, 1e-3), np.nan)), 2)
    dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    plist = [(j, int(P2[round(st[j, 0], 6)])) for j in range(len(st)) if round(st[j, 0], 6) in P2]
    for trk in ("perline", "old"):
        for c in (0.3, 0.2):
            lf, veh, _ = CN.bag_params(bag); lf = dict(lf); lf["tracker"] = trk; nd = CN.make_lane_follow(lf, veh); out = []
            for j, i in plist:
                dc, _, db = CN.step(nd, PTS[c].get(i, np.zeros((0, 2))), TK[j], dbg[j, 8])
                out.append((st[j, 1], dc, dbg[j, 8], float(np.interp(st[j, 0], po["t"], kap)), db[6]))
            A = np.array(out); m = A[:, 2] > 0.12; A = A[m]; cor = A[:, 3] < -0.6; stt = np.abs(A[:, 3]) < 0.2
            rows.append(dict(bag=bag, trk=trk, conf=c, 기록상관=np.corrcoef(A[:, 0], A[:, 1])[0, 1], 코너반대=100 * np.mean(A[cor, 1] > 0.05),
                             기록코너반대=100 * np.mean(A[cor, 0] > 0.05), 직선10도=100 * np.mean(np.abs(A[stt, 1]) > np.radians(10)), 놓침=100 * np.mean(A[:, 4] == 5)))
    print(bag, flush=True)
R = pd.DataFrame(rows); R.to_csv(M.HERE / "out/trk21_full.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220); print(R.round(2).to_string()); print(R.groupby(["trk", "conf"])[["기록상관", "코너반대", "기록코너반대", "직선10도", "놓침"]].mean().round(2).to_string())
