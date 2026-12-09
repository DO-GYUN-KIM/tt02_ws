"""loc26 개선: 스캔-스캔 ICP 오도메트리로 예측 -> 지도 ICP 보정 (inlier>=0.45 이고 보정 < 0.15 m·8° 일 때만 받아들임).
corner_hva fuse 와 같은 생각(오도메트리 + 지도), 계산은 사본. 결과 loc/<bag>_fuse.npy [t, x, y, yaw, 지도 inlier(받아들인 장면만, 아니면 0)]"""
import sys, json, math, pathlib
import numpy as np
from scipy.spatial import cKDTree
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import loc_run as LR, loc26 as L0
def Tm(x): c, s = math.cos(x[2]), math.sin(x[2]); return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1]])
def Vm(m): return np.array([m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0])])
def s2s(A, B, x0):
    """B(새 스캔) 를 A(앞 스캔) 에 맞춤: 반환 B->A 변환"""
    tr = cKDTree(A); x = x0.copy(); md = 0.3
    for _ in range(20):
        c, s = math.cos(x[2]), math.sin(x[2]); W = B @ np.array([[c, s], [-s, c]]) + x[:2]
        d, j = tr.query(W); m = d < md
        if m.sum() < 30: break
        P = W[m]; Q = A[j[m]]; mp, mq = P.mean(0), Q.mean(0); H = (P - mp).T @ (Q - mq); U, _, Vt = np.linalg.svd(H); R = Vt.T @ U.T
        if np.linalg.det(R) < 0: Vt[1] *= -1; R = Vt.T @ U.T
        dth = math.atan2(R[1, 0], R[0, 0]); dt = mq - R @ mp; x = np.array([*(R @ x[:2] + dt), x[2] + dth]); md = max(0.05, md * 0.8)
    return x
def run(bag):
    z = np.load(HERE / "bagx" / f"{bag}_scan.npz"); T = z["scan_t"][:, 0]; R = z["scan_r"]; a0, ai = float(z["amin"]), float(z["ainc"])
    P = [L0.pts(r, a0, ai) for r in R]
    best = None
    for f in sorted(LR.CH.glob("lane_run_1203_*_reg.json")):
        g = json.load(open(f))
        for dx in (-0.3, 0, 0.3):
            for dy in (-0.3, 0, 0.3):
                for dth in np.radians([-15, 0, 15]):
                    x, med, inl = LR.icp(P[0], np.array([g["tx"] + dx, g["ty"] + dy, g["th"] + dth]))
                    if best is None or inl > best[2]: best = (x, med, inl)
    pose = best[0]; out = [[T[0], *pose, best[2]]]; dlt = np.zeros(3); nacc = 0
    for i in range(1, len(T)):
        dlt = s2s(P[i - 1], P[i], dlt)
        pred = Vm(Tm(pose) @ Tm(dlt))
        x, med, inl = LR.icp(P[i], pred.copy())
        dd = np.hypot(*(x[:2] - pred[:2])); da = abs((x[2] - pred[2] + math.pi) % (2 * math.pi) - math.pi)
        if inl >= 0.45 and dd < 0.15 and da < math.radians(8): pose = x; q = inl; nacc += 1
        else: pose = pred; q = 0.0
        out.append([T[i], *pose, q])
    F = np.array(out); F[:, 3] = np.unwrap(F[:, 3]); np.save(HERE / "loc" / f"{bag}_fuse.npy", F)
    print(bag, "지도 보정 받아들인 비율", round(nacc / max(1, len(T) - 1), 2), flush=True)
if __name__ == "__main__":
    for b in sys.argv[1].split(","): run(b)
