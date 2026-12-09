"""열린 루프 최종 표: 짝 규칙 3가지(rec / kf / kf±1창) 별 지표 + 제어기만 재생 + 보조(실제 첫 이탈 전 장면만).
out/ol_final.csv"""
import numpy as np, pandas as pd
import mcommon as M
import ol_car as O

FILES = {"기록시각+자유짝": "ol_car_bag_rec.csv", "복원시각+자유짝": "ol_car_bag_kf.csv", "복원시각+±1짝": "ol_car_bag_kf_w1.csv"}


def first_dep_time(bag):
    try:
        import cl_eval as CE
        po = M.pose_v2(bag)
    except Exception:
        return None
    tr = M.Track(); m = po["v"] > 0.05
    dep, fork, S = CE.departures(tr, po["x"][m], po["y"][m], po["h"][m])
    i = np.nonzero(dep)[0]
    return float(po["t"][m][i[0]]) if len(i) else None


rows = []
deps = {b: first_dep_time(b) for b in O.BAGS}
for nm, f in FILES.items():
    D = pd.read_csv(M.HERE / "out" / f)
    S = O.summ(D); S["짝규칙"] = nm; S["범위"] = "전체"; rows.append(S)
    pre = []
    for b, g in D.groupby("bag", sort=False):
        td = deps.get(b)
        pre.append(g if td is None else g[g.t < td - 0.12])
    S2 = O.summ(pd.concat(pre)); S2["짝규칙"] = nm; S2["범위"] = "실제 첫 이탈 전"; rows.append(S2)
C = pd.read_csv(M.HERE / "out/ctrl_only_summary.csv"); C = C[C.tmode == "kf"]
T = pd.concat(rows); T.to_csv(M.HERE / "out/ol_final.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(T[["짝규칙", "범위", "bag", "frames", "corr", "err_med", "err_p95", "opp_rec", "opp_rep", "opp_diff", "st_rec", "st_rep", "pass"]].round(3).to_string())
print({b: (None if v is None else round(v, 1)) for b, v in deps.items()})
print(C.round(4).to_string())
