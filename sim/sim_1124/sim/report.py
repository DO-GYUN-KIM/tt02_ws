"""matrix_all.csv -> 그림·표 (out/fig2~, out/table_*.md). 모두 [시뮬레이션] 상대 비교."""
import pandas as pd, numpy as np, matplotlib, world
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
O = world.W / "out"
df = pd.read_csv(O / "matrix_all.csv")
df["done"] = df["done"].astype(str).str.lower().eq("true")
NAMES = {"S": "Stanley(1차 설정)", "PP0": "PP 기본", "PP1": "PP+지연보상+LPF", "PP2f": "PP1+(가)미리꺾기", "PP2": "PP1+(가)미리꺾기+감속"}
COL = {"S": "#9e9e9e", "PP0": "#90caf9", "PP1": "#1e88e5", "PP2f": "#fb8c00", "PP2": "#d81b60"}
order = ["S", "PP0", "PP1", "PP2f", "PP2"]

m = df[df["set"] == "main"]
agg = m.groupby(["det", "ctrl", "v_set"]).agg(완주율=("done", "mean"), 이탈횟수=("dep_events", "mean"),
                                               여유최소=("margin_min_cm", "median"), 직선오차=("e_rms_straight_cm", "median"),
                                               진행=("prog_m", "mean"), 포화=("sat_pct", "mean"), 평균속도=("v_mean", "mean")).reset_index()
fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for r, det in enumerate(["A_고전", "B_분할"]):
    for c, (col, lab) in enumerate([("완주율", "완주율 (4회 중)"), ("이탈횟수", "차선 이탈 횟수 / 주행 (평균)"), ("직선오차", "직선 가운데 오차 RMS [cm] (중앙값)")]):
        a = axs[r, c]
        for k in order:
            s = agg[(agg.det == det) & (agg.ctrl == k)]
            a.plot(s.v_set, s[col], "o-", color=COL[k], label=NAMES[k], lw=2 if k.startswith("PP2") else 1.2)
        a.set_title(f"검출 흉내 {det} · {lab}", fontsize=10); a.grid(alpha=.3)
        if r == 1: a.set_xlabel("설정 속도 [m/s]")
axs[0, 0].legend(fontsize=8)
fig.suptitle("[시뮬레이션, 상대 비교] 경로 B, 30 m, 제어기 x 속도 (각 4회, 잡음 다름). 갈림 구역(아래 x 1.5~8.75 m)은 지도 경로로 대신함", fontsize=11)
fig.tight_layout(); fig.savefig(O / "fig2_controllers_by_speed.png", dpi=110)

# 표
def md(t):
    return t.to_markdown(index=False, floatfmt=".2f")
tab = agg.copy(); tab["ctrl"] = tab["ctrl"].map(NAMES)
open(O / "table_main.md", "w", encoding="utf-8").write(md(tab))

# 지연
d = df[df["set"] == "delay"].copy()
if len(d):
    d["지연"] = d["detx"].str.extract(r"([\d.]+)")[0].astype(float).map(lambda x: f"영상 {x:.2f}") + " / " + d["car"].str.extract(r"([\d.]+)")[0].astype(float).map(lambda x: f"조향 {x:.2f} s")
    dt = d.groupby(["지연", "ctrl"]).agg(완주율=("done", "mean"), 이탈=("dep_events", "mean"), 여유=("margin_min_cm", "median")).reset_index()
    dt["ctrl"] = dt["ctrl"].map(NAMES)
    open(O / "table_delay.md", "w", encoding="utf-8").write(md(dt))
for tag in ["routeA", "bev088"]:
    s = df[df["set"] == tag]
    if len(s):
        t = s.groupby(["ctrl", "v_set"]).agg(완주율=("done", "mean"), 이탈=("dep_events", "mean"), 여유=("margin_min_cm", "median"),
                                             직선오차=("e_rms_straight_cm", "median")).reset_index()
        t["ctrl"] = t["ctrl"].map(NAMES)
        open(O / f"table_{tag}.md", "w", encoding="utf-8").write(md(t))
# 실패 위치
f = m[~m["done"]]
print("실패", len(f), "/", len(m)); print(f.groupby("status").size())
print(pd.cut(f["prog_m"], [0, 8, 12, 15, 21, 24, 27, 31]).value_counts().sort_index())
print(md(tab))
