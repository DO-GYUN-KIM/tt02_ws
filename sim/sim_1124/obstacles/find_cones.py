"""라바콘 위치 뽑기: 차가 왼쪽 세로 직선(콘 구간 추정)을 지날 때의 스캔만 써서, 그 구간에서 국소 정렬한 맵 좌표로 점을 모음.
콘 1개 = 라이다에 작은 호(지름 ~0.1 m 안팎, 높이 10 cm 단면)로 보임 -> 2.5 cm 격자 봉우리를 묶어 중심을 냄."""
import json, math, pathlib, numpy as np, matplotlib
from scipy import ndimage
from scipy.spatial import cKDTree
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
import find_obstacles as F

W = F.W; O = F.O
TA = np.load(W / "out" / "track_A.npz"); TB = np.load(W / "out" / "track_B.npz")
centre = np.r_[TA["xy"], TB["xy"]]; tree = cKDTree(centre)
J = json.load(open(O / "objects.json", encoding="utf-8")); g = J["transform"]
G0 = (math.radians(g["yaw_deg"]), g["tx"], g["ty"])
BOX = (0.0, 1.9, 1.0, 5.0)   # x0 x1 y0 y1 (왼쪽 세로 직선 주변)


def local(tr_xy, i):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(tr_xy, axis=0).T))]
    m = np.abs(s - s[i]) < 3.0; A0 = tr_xy[m]; th, tx, ty = G0
    for _ in range(8):
        Q = A0 @ F.Rm(th).T + [tx, ty]; d, j = tree.query(Q); k = d < 0.35
        if k.sum() < 10: break
        A, B = A0[k], centre[j[k]]; ca, cb = A.mean(0), B.mean(0)
        U, S_, Vt = np.linalg.svd((A - ca).T @ (B - cb)); Rr = Vt.T @ U.T
        if np.linalg.det(Rr) < 0: Vt[1] *= -1; Rr = Vt.T @ U.T
        th = float(np.clip(math.atan2(Rr[1, 0], Rr[0, 0]), G0[0] - 0.09, G0[0] + 0.09)); tx, ty = cb - ca @ F.Rm(th).T
    return th, tx, ty


res = {}
fig, axs = plt.subplots(1, 6, figsize=(20, 7), sharey=True)
for a, run in zip(axs, F.RUNS):
    P, tr = F.run_points(run, rmax=2.5)
    si = P[:, 3].astype(int)
    trm_all = np.load(O / f"traj_map_{run}.npy")
    on = np.nonzero((trm_all[:, 1] < 1.4) & (trm_all[:, 2] > 1.6) & (trm_all[:, 2] < 4.4))[0]
    pts = []
    for i in on:
        th, tx, ty = local(tr[:, 1:3], i)
        q = P[si == i, :2] @ F.Rm(th).T + [tx, ty]
        pts.append(q)
    Q = np.vstack(pts) if pts else np.zeros((0, 2))
    Q = Q[(Q[:, 0] > BOX[0]) & (Q[:, 0] < BOX[1]) & (Q[:, 1] > BOX[2]) & (Q[:, 1] < BOX[3])]
    # 2.5 cm 격자 밀도 -> 봉우리 묶음
    H2, xe, ye = np.histogram2d(Q[:, 0], Q[:, 1], bins=[int((BOX[1] - BOX[0]) / .025), int((BOX[3] - BOX[2]) / .025)], range=[BOX[:2], BOX[2:]])
    Hs = ndimage.gaussian_filter(H2, 1.0)
    thr = max(3.0, np.percentile(Hs[Hs > 0], 90)) if (Hs > 0).any() else 1e9
    lab, n = ndimage.label(Hs > thr)
    cs = ndimage.center_of_mass(Hs, lab, range(1, n + 1))
    sizes = ndimage.sum(np.ones_like(Hs), lab, range(1, n + 1))
    cones = [(BOX[0] + (c[0] + .5) * .025, BOX[2] + (c[1] + .5) * .025) for c, sz in zip(cs, sizes) if sz >= 2]
    res[run] = dict(n_scans=int(len(on)), cones=[[round(x, 3), round(y, 3)] for x, y in cones])
    a.set_facecolor("#1b1b1b")
    a.plot(F.np.load(W / "out" / "map_masks.npz")["yel"].shape and [], [])
    m_ = np.load(W / "out" / "map_masks.npz"); Y = m_["yel"]; R = float(m_["res"]); Hh = Y.shape[0]
    iy, ix = np.nonzero(Y[int(Hh - BOX[3] / R):int(Hh - BOX[2] / R), :int(BOX[1] / R)])
    a.plot((ix + .5) * R, BOX[3] - (iy + .5) * R, ",", color="#e8c100")
    a.plot(Q[:, 0], Q[:, 1], ".", ms=1, color="#ff5252", alpha=.3)
    if cones: a.plot(*np.array(cones).T, "o", mfc="none", mec="w", ms=8)
    a.plot(trm_all[on, 1], trm_all[on, 2], "-", color="#00e5ff", lw=.8)
    a.set_xlim(BOX[0], BOX[1]); a.set_ylim(BOX[2], BOX[3]); a.set_aspect("equal"); a.set_title(f"{run[4:8]}: 콘 후보 {len(cones)}개", fontsize=9)
fig.suptitle("왼쪽 세로 직선 주변 라이다 점 (빨강) + 콘 후보 (흰 원) [계산, 구간별 정렬]", fontsize=11)
fig.tight_layout(); fig.savefig(O / "cones_by_run.png", dpi=80)
json.dump(res, open(O / "cones.json", "w", encoding="utf-8"), indent=1)
for k, v in res.items(): print(k, v["n_scans"], len(v["cones"]), v["cones"])
