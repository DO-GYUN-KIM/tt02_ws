"""장애물 정리 그림 + 표. 상자 판정: 아래쪽 세 차로 구간(x 4.5~8.5, y<1.9)에서 20스캔 이상 보인 묶음 (카메라로 상자 확인한 런만)."""
import json, csv, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
W = pathlib.Path(__file__).resolve().parents[1]; O = W / "out" / "obstacles"
m = np.load(W / "out" / "map_masks.npz"); Y = m["yel"]; R = float(m["res"]); H = Y.shape[0]
iy, ix = np.nonzero(Y)
J = json.load(open(O / "objects.json", encoding="utf-8"))
box = [o for o in J["objects"] if o["n_scans"] >= 20 and 4.5 < o["cx"] < 8.5 and o["cy"] < 1.9 and o["run"][4:8] in ("hi_2", "hi_3", "lo_3")]
cone = [o for o in J["objects"] if o["n_scans"] >= 20 and o["cx"] < 1.3 and 1.7 < o["cy"] < 4.3 and max(o["size_x"], o["size_y"]) > 0.4]
with open(O / "장애물_후보.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["종류(추정)", "run", "x_m", "y_m", "라이다 폭x_m", "라이다 폭y_m", "보인 스캔 수", "보인 시각 s", "차와 최소 거리 m"])
    for kind, L in (("상자", box), ("라바콘 줄?", cone)):
        for o in L:
            w.writerow([kind, o["run"], o["cx"], o["cy"], o["size_x"], o["size_y"], o["n_scans"], f"{o['t0']}~{o['t1']}", o["min_range"]])
fig = plt.figure(figsize=(15, 10))
a = fig.add_axes([0.03, 0.36, 0.62, 0.6])
a.set_facecolor("#1b1b1b"); a.plot((ix + .5) * R, (H - iy - .5) * R, ",", color="#e8c100")
MK = {"lo_3": ("o", "#4fc3f7"), "hi_2": ("s", "#ff8a65"), "hi_3": ("^", "#ba68c8")}
for k, (mk, c) in MK.items():
    L = [o for o in box if o["run"][4:8] == k]
    a.scatter([o["cx"] for o in L], [o["cy"] for o in L], marker=mk, s=140, facecolors="none", edgecolors=c, lw=2, label=f"{k}: 상자 {len(L)}개")
a.add_patch(plt.Rectangle((0.3, 1.8), 0.85, 2.4, fill=False, ec="#ff5252", ls="--", lw=1.5))
a.text(1.25, 3.0, "라바콘 줄로 보이는\n라이다 점 (모든 런)\n[추정, 확인 필요]", color="#ff8a80", fontsize=9)
a.set_xlim(0, 10); a.set_ylim(0, 6); a.set_aspect("equal"); a.legend(loc="center", fontsize=10)
a.set_title("11-24 주행 중 트랙 위 물체 [계산: 라이다 점을 맵에 겹침, 위치 오차 약 ±0.3 m 추정]", fontsize=11)
b = fig.add_axes([0.67, 0.36, 0.31, 0.6]); b.axis("off")
txt = ["상자(카메라 확인: 검은 몸통+주황 테두리,\n1~2단으로 쌓음)", ""]
for o in sorted(box, key=lambda o: (o["run"], o["cx"])):
    txt.append(f"{o['run'][4:8]}  ({o['cx']:.2f}, {o['cy']:.2f}) m  {o['t0']:.0f}~{o['t1']:.0f} s")
txt += ["", "lo_1, lo_2, hi_1: 아래 구간에 상자 없음", "(그 밖의 묶음은 사람 다리·표지판 받침으로 보임)",
        "", "A 차로 가운데 y 약 0.42, 가운데 차로 y 약 0.94,", "B 차로 y 약 1.46 (도면)"]
b.text(0, 1, "\n".join(txt), va="top", fontsize=10, family="Malgun Gothic")
im = plt.imread(O / "sheet2.jpg")
c = fig.add_axes([0.03, 0.01, 0.94, 0.33]); c.imshow(im[300:600]); c.axis("off")
c.set_title("카메라 확인 (가운데 줄: hi_3 13.5·17·20 s, hi_2 39 s 등은 sheet2.jpg)", fontsize=9)
fig.savefig(O / "장애물_맵.png", dpi=90)
print(len(box), len(cone))

