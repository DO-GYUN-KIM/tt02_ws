"""21절 표"""
import glob
import numpy as np, pandas as pd
import mcommon as M

R = pd.concat([pd.read_csv(f) for f in glob.glob(str(M.HERE / "out/trk21_lane_run_*.csv"))])
A = R.kind.str.startswith("A"); test = lambda k, v: (v > 0.05) if k.startswith("A") else (v > -0.25)
for trk in ("perline", "old"):
    for c in (0.3, 0.2, 0.1):
        col = f"steer_{trk}_{c}"; R[f"fix_{trk}_{c}"] = [not test(k, v) for k, v in zip(R.kind, R[col])]
# A 중 perline conf0.1 로도 안 고쳐진 장면
R["notfix01"] = ~R["fix_perline_0.1"]
R["w_gap"] = (R.perline_w_trk - R.w_true)
R["mem_gap"] = (R.perline_w_mem - R.w_true)
R["virt"] = R.perline_virtL.fillna(False).astype(bool) | R.perline_virtR.fillna(False).astype(bool)
R["inner_miss"] = (R.k_right < -0.3) & (R.perline_kR_trk > -0.1)      # 실제 안쪽 선은 오른쪽으로 꺾이는데 추적기 오른선은 거의 직선
R["width_cause"] = (R.w_gap.abs() > 0.10) | (R.virt & (R.mem_gap.abs() > 0.10))
pd.set_option("display.width", 250)
G = R.groupby("kind").agg(장면=("j", "size"), 실제폭_cm=("w_true", lambda x: 100 * x.median()), 기억폭_cm=("perline_w_mem", lambda x: 100 * x.median()),
                          추적기두선간격_cm=("perline_w_trk", lambda x: 100 * x.median()), 가상선=("virt", "mean"),
                          실제안쪽곡률=("k_right", "median"), 추적기오른선곡률=("perline_kR_trk", "median"), 안쪽꺾임놓침=("inner_miss", "mean"), 폭가정원인=("width_cause", "mean"))
print(G.round(2).to_string())
S = R.groupby("kind")[[c for c in R.columns if c.startswith("fix_")]].sum().T; S.columns = [f"{k} 고침" for k in S.columns]
print(S.to_string()); print("A 중 conf0.1(perline)로도 안 고쳐진 장면", int((A & R.notfix01).sum()), "/", int(A.sum()))
N = R[A & R.notfix01]
print("그 장면들: 폭가정원인 %.2f, 안쪽꺾임놓침 %.2f, 가상선 %.2f, 실제폭 중앙 %.0f cm, 추적기 간격 중앙 %.0f cm, 기억폭 %.0f cm; 고정폭(old) conf0.1 고침 %d" %
      (N.width_cause.mean(), N.inner_miss.mean(), N.virt.mean(), 100 * N.w_true.median(), 100 * N.perline_w_trk.median(), 100 * N.perline_w_mem.median(), N["fix_old_0.1"].sum()))
R.to_csv(M.HERE / "out/trk21_all.csv", index=False, encoding="utf-8-sig")
