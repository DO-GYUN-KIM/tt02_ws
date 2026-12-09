"""12-04 녹화 LiDAR 위치: 스캔마다 11-24 lo_1 지도에 ICP (loc_run.icp 그대로), 초기값 = 앞 두 위치로 등속 외삽. 오도메트리 없음.
첫 스캔은 12-03 출발 정합(reg.json) 주변 격자. 결과 loc/<bag>_fuse.npy = [t, x, y, yaw, inlier] (lo_1 좌표, loc_run 과 같은 형식)
python loc26.py BAG1,BAG2"""
import sys, json, math, pathlib
import numpy as np
from scipy.ndimage import median_filter
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import loc_run as LR
def pts(r, amin, ainc):
    a = amin + ainc * np.arange(len(r)); ok = np.isfinite(r) & (r > 0.3) & (r < 8)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])][::2]
def run(bag):
    z = np.load(HERE / "bagx" / f"{bag}_scan.npz"); T = z["scan_t"][:, 0]; R = z["scan_r"]; amin, ainc = float(z["amin"]), float(z["ainc"])
    P0 = pts(R[0], amin, ainc); best = None
    for f in sorted(LR.CH.glob("lane_run_1203_*_reg.json")):
        g = json.load(open(f))
        for dx in (-0.3, 0, 0.3):
            for dy in (-0.3, 0, 0.3):
                for dth in np.radians([-15, 0, 15]):
                    x, med, inl = LR.icp(P0, np.array([g["tx"] + dx, g["ty"] + dy, g["th"] + dth]))
                    if best is None or inl > best[2]: best = (x, med, inl)
    out = [[T[0], *best[0], best[1], best[2]]]
    for i in range(1, len(T)):
        p1 = np.array(out[-1][1:4]); p0 = np.array(out[-2][1:4]) if len(out) > 1 else p1
        dt0 = max(out[-1][0] - (out[-2][0] if len(out) > 1 else out[-1][0] - 0.1), 1e-3); pred = p1 + (p1 - p0) * (T[i] - T[i - 1]) / dt0
        x, med, inl = LR.icp(pts(R[i], amin, ainc), pred)
        if inl < 0.3:      # 놓침: 외삽 대신 앞 위치에서 다시
            x2, m2, i2 = LR.icp(pts(R[i], amin, ainc), p1)
            if i2 > inl: x, med, inl = x2, m2, i2
        out.append([T[i], *x, med, inl])
    L = np.array(out); L[:, 3] = np.unwrap(L[:, 3])
    F = L[:, [0, 1, 2, 3, 5]].copy()
    np.save(HERE / "loc" / f"{bag}_fuse.npy", F)
    good = (L[:, 5] >= 0.45) & (L[:, 4] < 0.05)
    print(bag, "초기 inlier", round(best[2], 2), "res med cm", round(100 * np.median(L[:, 4]), 2), "inlier med", round(np.median(L[:, 5]), 2), "good%", round(100 * good.mean()), flush=True)
if __name__ == "__main__":
    for b in sys.argv[1].split(","): run(b)
