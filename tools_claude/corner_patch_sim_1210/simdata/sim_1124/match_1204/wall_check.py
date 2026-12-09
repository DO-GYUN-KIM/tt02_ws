"""19절: v2 위치를 벽 일관성으로 점검 [측정]. 스캔(LiDAR 점)을 그 시각 위치(fuse, lo_1 좌표)로 옮겨 지도 벽과 비교:
스캔마다 지도까지 거리 중앙값(잔차)과 5 cm 안 비율(inlier). 지도 = 11-24 lo_1 LiDAR 지도(+ 선택: 193800 스캔으로 만든 12-03 벽 지도).
재정합: 135732 등 어긋난 bag 을 'lo_1 + 193800 벽 지도'에 스캔마다 ICP(초기값 = 지금 위치) -> 새 위치로 C1 공식 판정 다시.
python wall_check.py -> out/wall_check.csv (스캔별), out/wall_check_c1.csv, out/realign_<bag>_fuse.npy"""
import math, json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter
import mcommon as M, judge as J

P = M.P
AMIN = -3.1415927410125732; AINC = 0.008738784119486809
MAP = np.load(P / "tt02_bags_1124/analysis_1124/results/maps.npz")["run_lo_1_142502"]
BAGS = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500",
        "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]


def src(bag):
    """(스캔 [t, ranges...], fuse [t, x, y, yaw, inl], 출처)"""
    if (P / f"corner_hva_1203/{bag}_fuse.npy").exists():
        S = np.load(P / f"corner_hva_1203/{bag}.npz")["scan"]; F = np.load(P / f"corner_hva_1203/{bag}_fuse.npy"); w = "corner_hva"
    elif (M.HERE / f"loc/{bag}_fuse.npy").exists():
        z = np.load(P / f"corner_classic_1203/ol_auto/{bag}_scan.npz"); S = np.c_[z["scan_t"][:, 0], z["scan_r"]]; F = np.load(M.HERE / f"loc/{bag}_fuse.npy"); w = "이 폴더 loc"
    else:
        S = np.load(P / f"corner_classic_1203/lat_1204/{bag}.npz")["scan"]; F = np.load(P / f"corner_classic_1203/lat_1204/{bag}_fuse.npy"); w = "lat_1204"
    return S, F, w


def pts(r):
    a = AMIN + AINC * np.arange(len(r)); ok = np.isfinite(r) & (r > 0.3) & (r < 8)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def to_w(Pl, x):
    c, s = math.cos(x[2]), math.sin(x[2]); return Pl @ np.array([[c, s], [-s, c]]) + x[:2]


def icp(tree, Mp, Pl, x, md=0.25, it=25):
    x = np.array(x, float)
    for _ in range(it):
        W = to_w(Pl, x); d, j = tree.query(W); m = d < md
        if m.sum() < 40: break
        A = W[m]; B = Mp[j[m]]; ma, mb = A.mean(0), B.mean(0)
        H = (A - ma).T @ (B - mb); U, _, Vt = np.linalg.svd(H); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[1] *= -1; R = Vt.T @ U.T
        dth = math.atan2(R[1, 0], R[0, 0]); dt = mb - R @ ma
        x = np.array([*(R @ x[:2] + dt), x[2] + dth]); md = max(0.06, md * 0.8)
    d, _ = tree.query(to_w(Pl, x))
    return x, float(np.median(d)), float(np.mean(d < 0.05))


def rear_from_fuse(F):
    D = M.tf(F[:, 1:3], *M.V.ITH_V2); yaw = np.unwrap(F[:, 3] + M.V.ITH_V2[0])
    hd = yaw + M.V.heading_offset_v2(D[:, 0], D[:, 1], yaw)
    return D[:, 0] - M.LX * np.cos(hd), D[:, 1] - M.LX * np.sin(hd), hd


def main():
    tr = M.Track(); T0 = cKDTree(MAP); rows = []
    # 193800 벽 지도 (그 bag 위치가 카메라 일치·벽 잔차 모두 좋음)
    S8, F8, _ = src("lane_run_1203_193800")
    W8 = np.vstack([to_w(pts(S8[i, 1:]), F8[i, 1:4]) for i in range(0, len(S8), 2)])
    key = np.unique(np.floor(W8 / 0.02).astype(int), axis=0); M8 = (key + 0.5) * 0.02
    MAP2 = np.r_[MAP, M8]; T2 = cKDTree(MAP2)
    for bag in BAGS:
        S, F, w = src(bag); n = min(len(S), len(F))
        rx, ry, hd = rear_from_fuse(F[:n])
        ii, _, _ = tr.nearest(rx, ry); s = tr.s[ii]
        for i in range(n):
            Pl = pts(S[i, 1:]); W = to_w(Pl, F[i, 1:4])
            d0, _ = T0.query(W); d2, _ = T2.query(W)
            rows.append(dict(bag=bag, src=w, i=i, t=F[i, 0], s=s[i], res_lo1=float(np.median(d0)), inl_lo1=float(np.mean(d0 < 0.05)),
                             res_2=float(np.median(d2)), inl_2=float(np.mean(d2 < 0.05))))
        print(bag, w, n, flush=True)
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/wall_check.csv", index=False, encoding="utf-8-sig")
    q = (D.s >= 7.0) & (D.s <= 9.6)
    C = D[q].groupby("bag").agg(scan=("i", "size"), 잔차_lo1_cm=("res_lo1", lambda x: 100 * x.median()), inl_lo1=("inl_lo1", "median"),
                                 잔차_합친지도_cm=("res_2", lambda x: 100 * x.median()), inl_합친=("inl_2", "median"),
                                 나쁜스캔비율=("res_2", lambda x: float(np.mean(x > 0.05)))).round(3)
    C.to_csv(M.HERE / "out/wall_check_c1.csv", encoding="utf-8-sig"); print(C.to_string())
    # 재정합: 스캔마다 합친 지도에 ICP (초기값 = 지금 fuse) -> 3 s 중앙값 평활 보정
    out = {}
    for bag in BAGS:
        S, F, w = src(bag); n = min(len(S), len(F)); L = []
        for i in range(n):
            x, med, inl = icp(T2, MAP2, pts(S[i, 1:])[::2], F[i, 1:4]); L.append([F[i, 0], *x, med, inl])
        L = np.array(L); Cc = L[:, 1:4] - F[:n, 1:4]; Cc[:, 2] = np.unwrap(Cc[:, 2])
        good = (L[:, 5] >= 0.45) & (L[:, 4] < 0.05)
        Cs = np.c_[[median_filter(np.interp(np.arange(n), np.nonzero(good)[0], Cc[good, k]) if good.sum() > 3 else Cc[:, k], size=31, mode="nearest") for k in range(3)]].T
        F2 = F[:n].copy(); F2[:, 1:4] = F[:n, 1:4] + Cs; F2[:, 4] = L[:, 5]
        np.save(M.HERE / f"out/realign_{bag}_fuse.npy", F2)
        rx0, ry0, h0 = rear_from_fuse(F[:n]); rx1, ry1, h1 = rear_from_fuse(F2)
        ii, _, _ = tr.nearest(rx0, ry0); s = tr.s[ii]; qq = (s >= 7.0) & (s <= 9.6)
        shift = np.hypot(rx1 - rx0, ry1 - ry0)
        r0 = J.split(tr, rx0, ry0, h0); r1 = J.split(tr, rx1, ry1, h1)
        out[bag] = dict(C1_이동_중앙_cm=round(100 * float(np.median(shift[qq])), 1), C1_이동_최대_cm=round(100 * float(np.max(shift[qq])), 1),
                        출구여유_지금_cm=round(100 * r0["exit_min"], 1), 출구여유_재정합_cm=round(100 * r1["exit_min"], 1),
                        공식이탈_지금=r0["exit_dep"], 공식이탈_재정합=r1["exit_dep"], 재정합_inl_C1=round(float(np.median(L[qq, 5])), 2))
        print(bag, out[bag], flush=True)
    json.dump(out, open(M.HERE / "out/realign.json", "w"), ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
