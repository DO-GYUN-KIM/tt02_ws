"""diag: 변형별 첫 코너 이탈률, 이탈 쪽(바깥=왼쪽 타이어), 최대 우조향 시작 위치(s, 코너 시작 기준), 가장 나쁜 위치"""
import sys, glob, pickle, pathlib, numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent; MH = H.parent / "sim_1124/match_1204"
sys.path.insert(0, str(MH)); sys.path.insert(0, str(MH / "sim25_1205")); sys.path.insert(0, str(MH / "sim26_1205"))
import mcommon as M, judge as J
tr = M.Track(); rows = []
for f in glob.glob(str(H / "out/diag/*/*.pkl")):
    v = pathlib.Path(f).parent.name
    for r in pickle.load(open(f, "rb")):
        if r["good"] < 0.8 or "path" not in r: continue
        P = r["path"]; Jt = J.judge_track(tr, P[:, 1], P[:, 2], P[:, 3]); s = Jt[:, 0].astype(float)
        q = (s >= r["s0"] - 0.2) & (s <= r["s1"] + 0.9) & ~Jt[:, 6].astype(bool)
        if q.sum() < 3: continue
        m = Jt[q, 1].astype(float); ml = Jt[q, 2].astype(float); k = int(np.argmin(m))
        U = r["ustr"]; sU = np.interp(U[:, 0], P[:, 0], s); w = (sU > r["s0"] - 1.0) & (sU < r["s1"])
        mx = np.nonzero(w & (U[:, 1] <= 1345))[0]
        rows.append(dict(v=v, bag=r["bag"], seed=r["seed"], corner=r["corner"], t_in=r["t_in"], m=m.min() * 100, dep=bool((m < -J.THR).any()),
                         outer=bool(ml.min() < -J.THR), s_worst=s[q][k] - r["s0"], s_max=(sU[mx[0]] - r["s0"]) if len(mx) else np.nan,
                         maxfrac=float((U[w & (sU >= r["s0"]), 1] <= 1345).mean()) if (w & (sU >= r["s0"])).any() else np.nan))
R = pd.DataFrame(rows).sort_values("t_in").groupby(["v", "bag", "seed", "corner"]).head(1)
pd.set_option("display.width", 250)
for c, D in ((0, R[R.corner == 0]), (1, R[R.corner == 1])):
    g = D.groupby("v")
    T = pd.DataFrame(dict(n=g.size(), 이탈=g.dep.mean() * 100, 바깥이탈=g.outer.mean() * 100, p5=g.m.quantile(0.05), 중앙=g.m.median(),
                          최대우시작s=g.s_max.median(), 코너중최대비율=g.maxfrac.median() * 100, 나쁜곳s=g.s_worst.median()))
    print(f"\n== corner {c}"); print(T.round(1).to_string()); T.round(2).to_csv(H / "out" / f"diag_corner{c}.csv", encoding="utf-8-sig")
