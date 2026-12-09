"""D 최종 표: 실측 vs 옛 모델 vs 새 모델(detk.json 배율), 시드 4개 평균. out/det_table.csv"""
import json, numpy as np, pandas as pd
import det_car as DC, mcommon as M
R = json.load(open(M.HERE / "out/det_real.json", encoding="utf-8"))["zones"]
res = {}
import os
MODELS = os.environ.get("MODELS", "old,new").split(",")
for model in MODELS:
    acc = {}
    for sd in range(4):
        s = DC.main_sim(model, seed=sd, quiet=True)
        for z in s:
            for k, v in s[z].items():
                if v is not None: acc.setdefault((z, k), []).append(v)
    res[model] = {k: float(np.mean(v)) for k, v in acc.items()}
rows = []
for z in ("직선", "코너"):
    for k in ("가짜점비율", "가짜조각/장면", "놓침_평균", "위치오차_중앙cm", "위치오차_95cm"):
        r = R[z][k]; o = res[MODELS[0]].get((z, k)); n = res[MODELS[-1]].get((z, k))
        def ok(a):
            if r == 0: return abs(a) <= 0.02          # 실측 0 이면 ±20% 대신 절대 2%p
            return abs(a - r) <= 0.2 * abs(r)
        rows.append(dict(구간=z, 지표=k, 실측=r, 옛모델=o, 옛통과=ok(o), 새모델=n, 새통과=ok(n)))
T = pd.DataFrame(rows); T.to_csv(M.HERE / os.environ.get("DT_OUT", "out/det_table.csv"), index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200); print(T.round(3).to_string())
