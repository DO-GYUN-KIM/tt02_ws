import json, pathlib, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
W = pathlib.Path(__file__).resolve().parents[1]; O = W / "out" / "obstacles"
m = np.load(W / "out" / "map_masks.npz"); Y = m["yel"]; R = float(m["res"]); H = Y.shape[0]
iy, ix = np.nonzero(Y); YX = (ix + .5) * R; YY = (H - iy - .5) * R
J = json.load(open(O / "objects.json", encoding="utf-8"))
RUNS = ['run_lo_1_142502', 'run_lo_2_142730', 'run_lo_3_143031', 'run_hi_1_143217', 'run_hi_2_143313', 'run_hi_3_143603']
fig, axs = plt.subplots(3, 2, figsize=(16, 15))
for a, run in zip(axs.flat, RUNS):
    a.set_facecolor("#1b1b1b"); a.plot(YX, YY, ",", color="#e8c100")
    tr = np.load(O / f"traj_map_{run}.npy"); a.plot(tr[:, 1], tr[:, 2], "-", color="#00e5ff", lw=.8)
    P = np.load(O / f"pts_map_{run}.npy")
    a.plot(P[:, 0], P[:, 1], ".", color="#ff5252", ms=1, alpha=.25)
    for o in J["objects"]:
        if o["run"] == run and o["n_scans"] >= 20:
            a.add_patch(plt.Rectangle((o["cx"] - o["size_x"] / 2, o["cy"] - o["size_y"] / 2), max(o["size_x"], .05), max(o["size_y"], .05),
                                      fill=False, ec="w", lw=.8))
            a.text(o["cx"], o["cy"] + o["size_y"] / 2 + .05, f"{o['t0']:.0f}-{o['t1']:.0f}s", color="w", fontsize=6, ha="center")
    a.set_xlim(0, 10); a.set_ylim(0, 6); a.set_aspect("equal"); a.set_title(run + " (빨간 점: 차로 위 라이다 점, 흰 상자: 20스캔 이상 보인 묶음, 글자: 보인 시간)", fontsize=9)
fig.suptitle(f"11-24 bag 라이다 점을 대회 맵에 겹침 [계산]. 궤적-경로 맞춤 오차 중앙 {J['transform']['fit_median_m']:.2f} m", fontsize=11)
fig.tight_layout(); fig.savefig(O / "obs_overview.png", dpi=80)
