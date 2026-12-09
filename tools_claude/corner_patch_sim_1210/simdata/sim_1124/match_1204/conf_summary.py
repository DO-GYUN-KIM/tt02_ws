"""20절 표: conf_track 결과 모음."""
import glob, json
import numpy as np, pandas as pd
import mcommon as M

F = pd.concat([pd.read_csv(f) for f in glob.glob(str(M.HERE / "out/conf_*_frames.csv"))])
S = pd.concat([pd.read_csv(f) for f in glob.glob(str(M.HERE / "out/conf_*_steer.csv"))])
pd.set_option("display.width", 250)
Z = F.groupby(["zone", "conf"]).agg(장면=("key", "size"), 재현율=("recall3", "mean"), 정밀도=("prec2", "mean"), 가짜=("fake", "mean"),
                                    가짜_흰점선클래스=("fake_white_cls", "mean"), 가짜_노랑인데흰표시=("fake_yel_on_white", "mean"), 가짜_기타=("fake_other", "mean")).reset_index()
Z.to_csv(M.HERE / "out/conf_zone.csv", index=False, encoding="utf-8-sig")
W = Z.pivot(index="zone", columns="conf", values=["재현율", "가짜", "가짜_기타"]).round(3)
print(W.to_string())
T = F.groupby("conf").agg(재현율=("recall3", "mean"), 정밀도=("prec2", "mean"), 가짜=("fake", "mean"), 흰=("fake_white_cls", "mean"), 기타=("fake_other", "mean")).round(3)
print(T.to_string())
rows = []
for (bag, c), g in S.groupby(["bag", "conf"]):
    g = g[g.v > 0.12]; cor = g[g.kap < -0.6]; stt = g[g.kap.abs() < 0.2]
    base = S[(S.bag == bag) & (S.conf == 0.3)].set_index("t").rep
    dd = (g.set_index("t").rep - base.reindex(g.t).values).abs()
    r = dict(bag=bag, conf=c, n=len(g), 코너반대=100 * float((cor.rep > 0.05).mean()) if len(cor) else np.nan,
             직선10도=100 * float((stt.rep.abs() > np.radians(10)).mean()) if len(stt) else np.nan, conf03대비_중앙=float(dd.median()), conf03대비_95=float(dd.quantile(.95)))
    if g.rec.notna().any():
        q = g[g.rec.notna()]; r.update(기록상관=float(np.corrcoef(q.rep, q.rec)[0, 1]), 기록오차중앙=float((q.rep - q.rec).abs().median()),
                                         기록_코너반대=100 * float((cor.rec > 0.05).mean()) if len(cor) else np.nan)
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(M.HERE / "out/conf_steer.csv", index=False, encoding="utf-8-sig"); print(R.round(3).to_string())
print(R.groupby("conf")[["코너반대", "직선10도", "conf03대비_95", "기록상관", "기록오차중앙", "기록_코너반대"]].mean().round(3).to_string())
hz = {}
for f in glob.glob(str(M.HERE / "out/conf_*_hz.json")):
    for k, v in json.load(open(f)).items(): hz.setdefault(k, []).append(v)
print({k: round(float(np.mean(v))) for k, v in hz.items()})
