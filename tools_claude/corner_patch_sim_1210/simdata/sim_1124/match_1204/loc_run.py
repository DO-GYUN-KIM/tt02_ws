"""저녁 자율 녹화(지도 위치 없는 것)에 corner_hva_1203 loc_auto.py + fuse.py 와 같은 계산을 사본으로 돌림 (원본 안 건드림).
첫 스캔의 초기 정합은 기존 4개 bag 의 reg(출발선 근처) 주변 격자 + ICP 로 찾음. 결과 match_1204/loc/<bag>_fuse.npy (lo_1 좌표)
python loc_run.py BAG1,BAG2"""
import sys, json, math, pathlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter

HERE = pathlib.Path(__file__).resolve().parent; P = HERE.parent.parent
CH = P / "corner_hva_1203"; CC = P / "corner_classic_1203/ol_auto"; OUT = HERE / "loc"; OUT.mkdir(exist_ok=True)
M = np.load(P / "tt02_bags_1124/analysis_1124/results/maps.npz")["run_lo_1_142502"]; tree = cKDTree(M)
AMIN = -3.1415927410125732; AINC = 0.008738784119486809


def T(x): c, s = math.cos(x[2]), math.sin(x[2]); return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1]])
def V(m): return np.array([m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0])])


def scan_pts(r):
    a = AMIN + AINC * np.arange(len(r)); ok = np.isfinite(r) & (r > 0.3) & (r < 8)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])][::2]


def icp(Pl, x, md=0.3, it=25):
    for _ in range(it):
        c, s = math.cos(x[2]), math.sin(x[2]); W = Pl @ np.array([[c, s], [-s, c]]) + x[:2]
        d, j = tree.query(W); m = d < md
        if m.sum() < 40: break
        A = W[m]; B = M[j[m]]; ma, mb = A.mean(0), B.mean(0)
        H = (A - ma).T @ (B - mb); U, _, Vt = np.linalg.svd(H); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[1] *= -1; R = Vt.T @ U.T
        dth = math.atan2(R[1, 0], R[0, 0]); dt = mb - R @ ma
        x = np.array([*(R @ x[:2] + dt), x[2] + dth]); md = max(0.08, md * 0.8)
    c, s = math.cos(x[2]), math.sin(x[2]); W = Pl @ np.array([[c, s], [-s, c]]) + x[:2]
    d, _ = tree.query(W)
    return x, float(np.median(d)), float((d < 0.05).mean())


def run(bag):
    z = np.load(CC / f"{bag}_scan.npz"); S = np.c_[z["scan_t"][:, 0], z["scan_r"]]
    o = np.load(CC / f"{bag}_in.npz")["icp"]
    P0 = scan_pts(S[0, 1:]); best = None
    for f in sorted(CH.glob("lane_run_1203_*_reg.json")):
        g = json.load(open(f))
        for dx in (-0.3, 0, 0.3):
            for dy in (-0.3, 0, 0.3):
                for dth in np.radians([-15, 0, 15]):
                    x, med, inl = icp(P0, np.array([g["tx"] + dx, g["ty"] + dy, g["th"] + dth]))
                    if best is None or inl > best[2]: best = (x, med, inl)
    print(bag, "초기 정합 inlier", round(best[2], 2), "res cm", round(best[1] * 100, 1), flush=True)
    G = T(best[0]); out = []; prev = None
    for i in range(len(S)):
        Pl = scan_pts(S[i, 1:]); od = T(o[i, 1:4])
        x0 = V(G @ od) if prev is None else V(T(prev[1]) @ np.linalg.inv(prev[0]) @ od)
        x, med, inl = icp(Pl, x0)
        out.append([S[i, 0], *x, med, inl]); prev = (od, x)
    L = np.array(out); L[:, 3] = np.unwrap(L[:, 3])
    C = np.array([V(T(L[i, 1:4]) @ np.linalg.inv(T(o[i, 1:4]))) for i in range(len(o))]); C[:, 2] = np.unwrap(C[:, 2])
    good = (L[:, 5] >= 0.45) & (L[:, 4] < 0.05)
    Cs = C.copy()
    for k in range(3):
        gg = np.interp(np.arange(len(C)), np.nonzero(good)[0], C[good, k]) if good.sum() > 3 else C[:, k]
        Cs[:, k] = median_filter(gg, size=31, mode="nearest")
    F = np.array([[o[i, 0], *V(T(Cs[i]) @ T(o[i, 1:4])), L[i, 5]] for i in range(len(o))])
    np.save(OUT / f"{bag}_loc.npy", L); np.save(OUT / f"{bag}_fuse.npy", F)
    print(bag, "loc res med cm", round(np.median(L[:, 4]) * 100, 2), "inlier med", round(np.median(L[:, 5]), 2), "good%", round(100 * good.mean()), flush=True)


if __name__ == "__main__":
    for b in sys.argv[1].split(","):
        run(b)
