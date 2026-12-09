import glob, pickle, pathlib, pandas as pd, numpy as np, sys
H = pathlib.Path(__file__).resolve().parent; st = sys.argv[1] if len(sys.argv) > 1 else "psweep"; rows = []
for f in glob.glob(str(H / f"out/{st}/*/*.pkl")):
    v = pathlib.Path(f).parent.name
    for r in pickle.load(open(f, "rb")):
        rows.append(dict(var=v.rsplit("_", 1)[0], sp=v.rsplit("_", 1)[1], cond=r["det"].split("_")[0], bag=r["bag"], seed=r["seed"], c=r["corner"], t_in=r["t_in"], m=r["sim_min"] * 100, dep=r["sim_dep"], good=r["good"]))
R = pd.DataFrame(rows); R = R[(R.good >= 0.8) & R.m.notna() & (R.c <= 1)]
R = R.sort_values("t_in").groupby(["cond", "var", "sp", "bag", "seed", "c"]).head(1)
pd.set_option("display.width", 250)
for cond in sorted(R.cond.unique()):
  out = []
  for sp in sorted(R.sp.unique()):
    D = R[(R.sp == sp) & (R.cond == cond)]; P = D.pivot_table(index=["bag", "seed", "c"], columns="var", values="m"); E = D.pivot_table(index=["bag", "seed", "c"], columns="var", values="dep")
    for var in P.columns:
        d = (P[var] - P["base"]).dropna() if "base" in P else pd.Series(dtype=float)
        out.append(dict(sp=sp, var=var, n=P[var].notna().sum(), C1이탈=E[var].xs(0, level="c").mean() * 100, C2이탈=E[var].xs(1, level="c").mean() * 100, 전체이탈=E[var].mean() * 100,
                        p5=P[var].quantile(0.05), 중앙=P[var].median(), 기준대비중앙=d.median() if len(d) else np.nan, 나아짐비율=(d > 0).mean() * 100 if len(d) else np.nan))
  T = pd.DataFrame(out).sort_values(["sp", "전체이탈"]); print("==", cond); print(T.round(1).to_string(index=False)); T.round(2).to_csv(H / f"out/{st}_{cond}_순위.csv", encoding="utf-8-sig", index=False)
