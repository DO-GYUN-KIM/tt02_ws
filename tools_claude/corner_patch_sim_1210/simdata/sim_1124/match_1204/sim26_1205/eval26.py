"""26절 판정 (기준.md 26절): out26/*.pkl -> eval26_passages.csv, eval26_summary.csv"""
import glob, pickle, pathlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
FIT = {"lane_run_1203_135732", "lane_run_1203_193800", "lane_run_1204_152709"}
R = pd.concat([pd.DataFrame(pickle.load(open(f, "rb"))) for f in glob.glob(str(HERE / "out26/*.pkl"))], ignore_index=True)
R["key"] = R.bag + "|" + R.corner.astype(str) + "|" + R.t_in.round(1).astype(str)
rows = []
for (det, key), g in R.groupby(["det", "key"]):
    g0 = g.iloc[0]; sm = 100 * g.sim_min.values; rm = 100 * g0.real_min
    rows.append(dict(det=det, bag=g0.bag, corner=int(g0.corner) + 1, t_in=g0.t_in, good=g0.good, 용도="맞춤" if g0.bag in FIT else "검증",
                     n=len(g), sim_dep=g.sim_dep.mean(), real_dep=bool(g0.real_dep), real_cm=rm, p10=np.nanpercentile(sm, 10), p50=np.nanpercentile(sm, 50), p90=np.nanpercentile(sm, 90),
                     lib_d=g.lib_d.median()))
P = pd.DataFrame(rows)
P["판정맞음"] = (P.sim_dep >= 0.5) == P.real_dep
P["낙관오류"] = P.real_dep & (P.sim_dep < 0.5); P["비관오류"] = (~P.real_dep) & (P.sim_dep >= 0.5)
P["범위안"] = (P.real_cm >= P.p10) & (P.real_cm <= P.p90); P["중앙차"] = (P.p50 - P.real_cm).abs()
P["표본부족"] = (P.det == "lib") & (P.lib_d > 0.15)
P.to_csv(HERE / "eval26_passages.csv", index=False, encoding="utf-8-sig")
S = []
for (det, use), g in P[P.good >= 0.8].groupby(["det", "용도"]):
    for nm, q in (("전체", np.ones(len(g), bool)), ("12-03", g.bag.str.contains("_1203_").values), ("12-04", g.bag.str.contains("_1204_").values)):
        h = g[q]
        if not len(h): continue
        S.append(dict(det=det, 용도=use, 묶음=nm, 통과수=len(h), 실제이탈=int(h.real_dep.sum()), 판정맞음=h.판정맞음.mean(), 낙관오류=h.낙관오류.mean(), 비관오류=h.비관오류.mean(),
                      범위안=h.범위안.mean(), 중앙차_중앙cm=h.중앙차.median(), sim이탈확률평균=h.sim_dep.mean(), 실제이탈률=h.real_dep.mean(), 표본부족=int(h.표본부족.sum())))
S = pd.DataFrame(S); S.to_csv(HERE / "eval26_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(S.round(2).to_string())
print(P[P.용도 == "검증"].sort_values(["bag", "corner", "det"])[["det", "bag", "corner", "good", "real_cm", "sim_dep", "p10", "p50", "p90", "lib_d"]].round(2).to_string())
