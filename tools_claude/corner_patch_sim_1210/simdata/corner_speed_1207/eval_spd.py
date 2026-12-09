"""python eval_spd.py SET -> out/<SET>_요약.csv 등"""
import glob, pickle, pathlib, sys
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent; st = sys.argv[1]
rows = []
for f in glob.glob(str(H / "out" / st / "*" / "*.pkl")):
    v = pathlib.Path(f).parent.name
    for r in pickle.load(open(f, "rb")):
        r = {k: r.get(k) for k in ("bag", "det", "seed", "corner", "t_in", "sim_min", "sim_dep", "good", "vcor", "vmax")}; r["v"] = v; r["cond"] = r["det"].split("_")[0]; rows.append(r)
R = pd.DataFrame(rows); R = R[R.good >= 0.8].copy(); R["m"] = R.sim_min * 100
R = R.sort_values("t_in").groupby(["cond", "v", "bag", "seed", "corner"]).head(1)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
def agg(D):
    g = D.groupby(["cond", "v"])
    return pd.DataFrame(dict(n=g.size(), 이탈률=g.sim_dep.mean() * 100, 중앙cm=g.m.median(), p5cm=g.m.quantile(0.05), 최소cm=g.m.min(), 코너속도=g.vcor.median(), 코너최고=g.vmax.max()))
A = agg(R[R.corner == 0]).add_prefix("C1_").join(agg(R).add_prefix("모든코너_"))
print(A.round(2).to_string()); A.round(2).to_csv(H / "out" / f"{st}_요약.csv", encoding="utf-8-sig")
for c in ("ideal", "lib"):
    D = R[R.cond == c]
    pe = D.pivot_table(index="corner", columns="v", values="sim_dep", aggfunc="mean") * 100
    pm = D.pivot_table(index="corner", columns="v", values="m", aggfunc=lambda x: np.quantile(x, 0.05))
    pn = D.pivot_table(index="corner", columns="v", values="m", aggfunc="size")
    print(f"\n[{c}] 코너별 이탈률 %"); print(pe.round(0).to_string()); print(f"[{c}] 코너별 p5 여유 cm"); print(pm.round(1).to_string()); print(f"[{c}] n"); print(pn.to_string())
    pe.round(0).to_csv(H / "out" / f"{st}_{c}_코너별이탈률.csv", encoding="utf-8-sig"); pm.round(1).to_csv(H / "out" / f"{st}_{c}_코너별p5.csv", encoding="utf-8-sig")
    b1 = D[D.corner == 0].pivot_table(index=D[D.corner == 0].bag.str[9:], columns="v", values="sim_dep", aggfunc="mean") * 100
    print(f"[{c}] C1 녹화별 이탈률 %"); print(b1.round(0).to_string())
