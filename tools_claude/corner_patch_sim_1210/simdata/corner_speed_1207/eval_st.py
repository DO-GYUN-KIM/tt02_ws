import sys, glob, pickle, pathlib, pandas as pd, numpy as np
H = pathlib.Path(__file__).resolve().parent; rows = []
for f in glob.glob(str(H / "out/straight/*/*.pkl")):
    v = pathlib.Path(f).parent.name
    for r in pickle.load(open(f, "rb")):
        rows.append(dict(v=v, cond=r["det"].split("_")[0], bag=r["bag"], seed=r["seed"], c=r["corner"], t_in=r["t_in"], m=r["sim_min"] * 100, dep=r["sim_dep"], good=r["good"], wl=r.get("w_lat"), wh=r.get("w_hd")))
R = pd.DataFrame(rows); R = R[(R.good >= 0.8) & R.m.notna()]
R = R.sort_values("t_in").groupby(["cond", "v", "bag", "seed", "c"]).head(1)
g = R.groupby(["cond", "v"])
T = pd.DataFrame(dict(n=g.size(), 이탈=g.dep.mean() * 100, 중앙=g.m.median(), p5=g.m.quantile(0.05), 최소=g.m.min(), 옆흔들림cm=g.wl.median(), 방향흔들림도=g.wh.median()))
pd.set_option("display.width", 250); print(T.round(1).to_string()); T.round(2).to_csv(H / "out/straight_요약.csv", encoding="utf-8-sig")
P = R.pivot_table(index=["cond", "c"], columns="v", values="dep", aggfunc="mean") * 100; print(P.round(0).to_string())
P2 = R.pivot_table(index=["cond", "bag", "seed", "c"], columns="v", values="m")
for c in ("ideal", "lib"):
    for sp in ("040", "060"):
        d = (P2.loc[c][f"lat08_{sp}"] - P2.loc[c][f"lat0_{sp}"]).dropna(); print(c, sp, "lat08-lat0 같은조건 여유차 중앙 %.1f cm, lat08 나쁨 %.0f%%" % (d.median(), (d < 0).mean() * 100), len(d))
