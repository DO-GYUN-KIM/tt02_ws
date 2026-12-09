"""12-06: whole-track tape-truth compare: v4@0.3 / v4b@0.3 (trk24) vs v4@0.2 / v4b@0.2 (trk29). -> out/sum29_zone.csv, out/sum29_steer.csv"""
import glob, pathlib, re
import numpy as np, pandas as pd
O = pathlib.Path(__file__).resolve().parent / "out"
fr, st = [], []
for f in glob.glob(str(O / "trk24_v4*_frames.csv")) + glob.glob(str(O / "trk29_v4*_frames.csv")):
    d = pd.read_csv(f)
    tag = re.match(r"trk(24|29)_(v4b?)(c[0-9.]+)?_", pathlib.Path(f).name)
    d["mc"] = tag.group(2) + "@" + ("0.3" if tag.group(1) == "24" else tag.group(3)[1:]); fr.append(d)
    s = f.replace("_frames.csv", "_steer.csv")
    if pathlib.Path(s).exists():
        e = pd.read_csv(s); e["mc"] = d["mc"].iloc[0]; st.append(e)
F = pd.concat(fr, ignore_index=True); F["zone"] = F.zone.astype(str).str.split("(").str[0]
S = pd.concat(st, ignore_index=True)
full = [b for b in F.bag.unique() if F[F.bag == b].mc.nunique() == 4]
F = F[F.bag.isin(full)]; S = S[S.bag.isin(full)]
print("bags with all 4:", full)
rows = []
for (o, z), g in list(F.groupby(["opt", "zone"])) + [((o, "ALL"), g) for o, g in F.groupby("opt")]:
    for m, h in g.groupby("mc"):
        rows.append(dict(opt=o, zone=z, mc=m, n=len(h), recall=h.recall.mean(), recall_far=h.recall_far.mean(), fake=h.fake.mean()))
T = pd.DataFrame(rows).pivot_table(index=["opt", "zone"], columns="mc", values=["recall_far", "recall", "fake"]).round(3)
T.to_csv(O / "sum29_zone.csv", encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(T.to_string())
R = []
for (b, o, m), g in S.groupby(["bag", "opt", "mc"]):
    r = dict(bag=b, opt=o, mc=m, n=len(g)); ok = g.rec.notna()
    if ok.any(): r["corr_rec"] = round(float(np.corrcoef(g.rep[ok], g.rec[ok])[0, 1]), 3)
    c = g.kap.abs() > 0.8; r["corner_wrong"] = int(((np.sign(g.rep) != np.sign(g.kap)) & c & (g.rep.abs() > 0.05)).sum()); r["corner_n"] = int(c.sum())
    r["straight10"] = int(((g.kap.abs() < 0.2) & (g.rep.abs() > np.radians(10))).sum()); r["straight_n"] = int((g.kap.abs() < 0.2).sum())
    R.append(r)
R = pd.DataFrame(R); R.to_csv(O / "sum29_steer.csv", index=False, encoding="utf-8-sig")
A = R.groupby(["opt", "mc"])[["corner_wrong", "corner_n", "straight10", "straight_n"]].sum()
A["corner_wrong_%"] = (100 * A.corner_wrong / A.corner_n).round(1); A["straight10_%"] = (100 * A.straight10 / A.straight_n).round(1)
print(A.to_string())
print(R.pivot_table(index=["opt", "bag"], columns="mc", values=["corner_wrong", "straight10"]).to_string())
