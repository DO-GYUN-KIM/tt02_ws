"""11-24 수동 주행 bag 6개에서 트랙 위 물체(장애물 후보) 찾기 -> 대회 맵 좌표로 표시.
입력(읽기만): analysis_1124/cache (스캔), *_icp.npy (라이다 궤적), results/results.json (런 간 정렬)
방법
 1) 스캔 점을 차 기준(laser를 π 회전) -> 라이다 궤적으로 세계 좌표 -> run_lo_1 기준 정렬 (기존 분석과 같은 변환)
 2) 6회 궤적을 도면 경로(A·B 가운데)에 ICP로 맞춰 lo_1 좌표 -> 대회 맵 좌표 변환을 구함
 3) 맵에서 차로 위(경로 가운데 ±0.40 m)에 찍힌 점만 남김 -> 5 cm 격자에 런별로 쌓음
 4) 여러 스캔(>= MIN_SCANS)에서 보인 칸을 묶어 물체로 봄. 시간에 따라 움직였는지(사람 등)도 봄
라이다 높이 약 10.4 cm [CAD]: 그보다 낮은 물체는 안 보임.
"""
import json, math, pathlib, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

G = pathlib.Path(r"G:\내 드라이브\TT-02 SECOND PROJECT\tt02_bags_1124\analysis_1124")
W = pathlib.Path(__file__).resolve().parents[1]
O = W / "out" / "obstacles"; O.mkdir(parents=True, exist_ok=True)
RUNS = ['run_lo_1_142502', 'run_lo_2_142730', 'run_lo_3_143031', 'run_hi_1_143217', 'run_hi_2_143313', 'run_hi_3_143603']
AMIN = -3.1415927410125732; AINC = 0.008738784119486809
RES = json.load(open(G / "results" / "results.json", encoding="utf-8"))
MIN_SCANS = 5


def Rm(a):
    c, s = math.cos(a), math.sin(a); return np.array([[c, -s], [s, c]])


def run_points(run, rmax=3.0):
    z = np.load(G / "cache" / f"{run}.npz"); o = np.load(G / "cache" / f"{run}_icp.npy")
    al = RES[run]["align_to_lo1"]; RA = Rm(al[2])
    a = AMIN + AINC * np.arange(720)
    out = []; traj = []
    for i in range(len(o)):
        r = z["scan_r"][i]; ok = np.isfinite(r) & (r > 0.15) & (r < rmax)
        q = -np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]          # laser -> 차 (π)
        x, y, yaw = -o[i, 1], -o[i, 2], o[i, 3]
        P = q @ Rm(yaw).T + [x, y]
        P = P @ RA.T + al[:2]
        p0 = np.array([x, y]) @ RA.T + al[:2]
        out.append(np.c_[P, np.full(len(P), o[i, 0]), np.full(len(P), i), r[ok]])
        traj.append([o[i, 0], *p0, yaw + al[2]])
    return np.vstack(out), np.array(traj)


def fit_to_map(trajs, centre):
    """궤적(lo_1 좌표) -> 맵 좌표 강체 변환. 초기값: 출발 = 위쪽 1차로 (1.2, 5.58), +x 방향"""
    P = np.vstack([t[:, 1:3] for t in trajs])
    tree = cKDTree(centre)
    th, tx, ty = 0.0, 1.2, 5.5825
    for it in range(60):
        Q = P @ Rm(th).T + [tx, ty]
        d, j = tree.query(Q)
        m = d < (0.6 if it < 20 else 0.25)
        A, B = P[m], centre[j[m]]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        U, S, Vt = np.linalg.svd(H); Rr = Vt.T @ U.T
        if np.linalg.det(Rr) < 0: Vt[1] *= -1; Rr = Vt.T @ U.T
        th = math.atan2(Rr[1, 0], Rr[0, 0]); t = cb - ca @ Rr.T; tx, ty = t
    Q = P @ Rm(th).T + [tx, ty]; d, _ = tree.query(Q)
    return (th, tx, ty), float(np.median(d)), float(np.percentile(d, 95))


if __name__ == "__main__":
    TA = np.load(W / "out" / "track_A.npz"); TB = np.load(W / "out" / "track_B.npz")
    centre = np.r_[TA["xy"], TB["xy"]]
    data = {r: run_points(r) for r in RUNS}
    (th, tx, ty), med, p95 = fit_to_map([data[r][1] for r in RUNS], centre)
    print("lo_1 -> 맵 변환: yaw %.2f°, t (%.3f, %.3f), 궤적-경로 거리 중앙 %.3f m, 95%% %.3f m" % (math.degrees(th), tx, ty, med, p95))
    Rt = Rm(th)
    tree = cKDTree(centre)
    objs = []; grids = {}

    def local_align(tr_xy, i, g):
        """스캔 i 주변 궤적(앞뒤 호 길이 2.5 m)만 경로에 맞춰 국소 강체 변환 (ICP 누적 오차 보정). g: 전역 변환"""
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(tr_xy, axis=0).T))]
        m = np.abs(s - s[i]) < 2.5
        A0 = tr_xy[m]
        th_, tx_, ty_ = g
        for _ in range(8):
            Q = A0 @ Rm(th_).T + [tx_, ty_]
            d, j = tree.query(Q); k = d < 0.35
            if k.sum() < 10: return g, False
            A, B = A0[k], centre[j[k]]
            ca, cb = A.mean(0), B.mean(0)
            U, S_, Vt = np.linalg.svd((A - ca).T @ (B - cb)); Rr = Vt.T @ U.T
            if np.linalg.det(Rr) < 0: Vt[1] *= -1; Rr = Vt.T @ U.T
            # 회전은 전역에서 ±5°까지만 (직선 구간에서 회전이 안 정해지는 것 방지)
            th_ = float(np.clip(math.atan2(Rr[1, 0], Rr[0, 0]), g[0] - 0.09, g[0] + 0.09))
            t_ = cb - ca @ Rm(th_).T; tx_, ty_ = t_
        return (th_, tx_, ty_), True

    for run in RUNS:
        P, tr = data[run]
        XY = np.zeros((len(P), 2)); trm = np.zeros((len(tr), 2))
        si_all = P[:, 3].astype(int)
        gl = (th, tx, ty)
        for i in range(len(tr)):
            gi, ok_ = local_align(tr[:, 1:3], i, gl)
            m_ = si_all == i
            XY[m_] = P[m_, :2] @ Rm(gi[0]).T + gi[1:]
            trm[i] = tr[i, 1:3] @ Rm(gi[0]).T + gi[1:]
        d, _ = tree.query(XY)
        keep = (d < 0.40) & (XY[:, 0] > 0) & (XY[:, 0] < 10) & (XY[:, 1] > 0) & (XY[:, 1] < 6)
        Q = XY[keep]; ts = P[keep, 2]; si = P[keep, 3].astype(int); rng = P[keep, 4]
        # 5 cm 격자: 칸마다 "몇 개 스캔에서 보였나"
        ij = np.floor(Q / 0.05).astype(int)
        key = ij[:, 0] * 1000 + ij[:, 1]
        uk, inv = np.unique(np.c_[key, si], axis=0, return_inverse=True)
        cell_scans = np.bincount(np.unique(uk[:, 0], return_inverse=True)[1])
        ucell = np.unique(uk[:, 0])
        occ = np.zeros((200, 120), bool)
        for k, n in zip(ucell, cell_scans):
            if n >= MIN_SCANS:
                occ[k // 1000, k % 1000] = True
        grids[run] = occ
        lab, n = ndimage.label(ndimage.binary_dilation(occ, iterations=1))
        for L in range(1, n + 1):
            cells = np.argwhere((lab == L) & occ)
            if len(cells) < 2:
                continue
            c = (cells + 0.5) * 0.05
            inside = np.isin(key, cells[:, 0] * 1000 + cells[:, 1])
            tt = ts[inside]; qq = Q[inside]
            # 시간에 따른 중심 이동 (움직이는 물체 판정)
            tb = np.linspace(tt.min(), tt.max() + 1e-6, 6)
            cents = [qq[(tt >= tb[i]) & (tt < tb[i + 1])].mean(0) for i in range(5) if ((tt >= tb[i]) & (tt < tb[i + 1])).sum() > 3]
            drift = float(np.max(np.linalg.norm(np.array(cents) - np.array(cents).mean(0), axis=1))) if len(cents) > 1 else 0.0
            # 그 물체가 보일 때 차와의 최소 거리
            objs.append(dict(run=run, cx=round(float(c[:, 0].mean()), 3), cy=round(float(c[:, 1].mean()), 3),
                             size_x=round(float(np.ptp(qq[:, 0])), 3), size_y=round(float(np.ptp(qq[:, 1])), 3),
                             n_cells=int(len(cells)), n_scans=int(len(np.unique(si[inside]))),
                             t0=round(float(tt.min() - tr[0, 0]), 1), t1=round(float(tt.max() - tr[0, 0]), 1),
                             min_range=round(float(rng[inside].min()), 2), drift=round(drift, 3)))
        np.save(O / f"traj_map_{run}.npy", np.c_[tr[:, 0], trm, tr[:, 3] + th])
        np.save(O / f"pts_map_{run}.npy", np.c_[Q, ts])
    json.dump(dict(transform=dict(yaw_deg=math.degrees(th), tx=tx, ty=ty, fit_median_m=med, fit_p95_m=p95), objects=objs),
              open(O / "objects.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for o in sorted(objs, key=lambda o: (o["run"], -o["n_scans"])):
        print(o)
