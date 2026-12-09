"""첫 코너(C1: 트랙 s 7.62~8.84, 판정 창 7.4~9.6)·둘째 코너(C2: 11.92~13.28, 창 11.7~13.8) 기준 묶음 평가.
파일 이름에서 묶음(조건) 이름을 뽑아 조건 x bag 별로: C1 이탈 확률, C1 횡차이 RMS, C2 이탈 확률. 실제는 v2 궤적.
python c1_eval.py 'out/cl_*_rec_*.npz' ... -> out/c1_eval.csv (장면), out/c1_group.csv (묶음)"""
import sys, glob, re, pathlib
import numpy as np, pandas as pd
import mcommon as M
import cl_eval as CE

W1 = (7.4, 9.6); W2 = (11.7, 13.8)


def group_name(stem):
    m = re.match(r"cl(_[^l][^_]*(?:_[0-9.]+)?)?_lane_run_\d+_\d+(?:_area)?_([a-z0-9]+)_(\d+)", stem)
    tag = (m.group(1) or "").lstrip("_"); det = m.group(2)
    return f"{det}{'@' + tag if tag else ''}", int(m.group(3))


def main(pats):
    tr = M.Track(); rows = []; real = {}
    for f in sorted(set(sum([glob.glob(p) for p in pats], []))):
        o, lat, kap, p = CE.evaluate(f, tr)
        ii, _, _ = tr.nearest(p[:, 1], p[:, 2]); s = tr.s[ii]
        g, seed = group_name(pathlib.Path(f).stem)
        q1 = (s >= W1[0]) & (s <= W1[1]); q2 = (s >= W2[0]) & (s <= W2[1])
        ds = o["dep_sim"]; dr = o["dep_real"]
        rows.append(dict(group=g, seed=seed, bag=o["bag"], reach_c1=bool(q1.sum() > 20), reach_c2=bool(q2.sum() > 20),
                         c1_dep=any(W1[0] <= x <= W1[1] for x in ds), c2_dep=any(W2[0] <= x <= W2[1] for x in ds),
                         rms_c1_cm=100 * float(np.sqrt(np.mean(lat[q1] ** 2))) if q1.sum() > 20 else np.nan,
                         max_c1_cm=100 * float(np.max(np.abs(lat[q1]))) if q1.sum() > 20 else np.nan,
                         other_dep=sum(1 for x in ds if not (W1[0] <= x <= W1[1] or W2[0] <= x <= W2[1]))))
        real[o["bag"]] = dict(c1_dep=any(W1[0] <= x <= W1[1] for x in dr), c2_dep=any(W2[0] <= x <= W2[1] for x in dr))
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/c1_eval.csv", index=False, encoding="utf-8-sig")
    G = []
    for (g, b), d in D.groupby(["group", "bag"]):
        G.append(dict(group=g, bag=b, n=len(d), c1_dep_p=d.c1_dep.mean(), real_c1=real[b]["c1_dep"], rms_c1_med_cm=d.rms_c1_cm.median(),
                      c2_dep_p=d[d.reach_c2].c2_dep.mean() if d.reach_c2.any() else np.nan, real_c2=real[b]["c2_dep"], other_dep_mean=d.other_dep.mean()))
    G = pd.DataFrame(G)
    T = G.groupby("group").agg(n=("n", "sum"), c1_dep_p=("c1_dep_p", "mean"), rms_c1_med_cm=("rms_c1_med_cm", "mean"), other=("other_dep_mean", "mean")).reset_index()
    T["real_c1_p"] = np.mean([real[b]["c1_dep"] for b in real])
    G.to_csv(M.HERE / "out/c1_group.csv", index=False, encoding="utf-8-sig"); T.to_csv(M.HERE / "out/c1_total.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220); print(G.round(3).to_string()); print(T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
