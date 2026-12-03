# Jetson에서 LiDAR 스캔 맞추기(ICP) 1장당 처리 시간 측정. 차·PWM과 무관 (bag 파일만 읽음).
# ICP 본체는 학교컴 analysis_1124/scripts/icp_odom.py (11-24)와 같은 코드.
# 사용: python3 icp_timing.py <bag 폴더 (metadata.yaml 있는 곳)>
import sys, time, json, numpy as np
from scipy.spatial import cKDTree
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import LaserScan

RMIN, RMAX = 0.30, 12.0

def read_scans(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=''),
           rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/scan']))
    R = []; meta = None
    while r.has_next():
        _, data, _ = r.read_next()
        m = deserialize_message(data, LaserScan)
        if meta is None: meta = (m.angle_min, m.angle_increment)
        R.append(np.array(m.ranges, dtype=float))
    n = min(len(x) for x in R)
    return np.array([x[:n] for x in R]), meta

def pts(r, amin, ainc):
    a = amin + ainc*np.arange(len(r)); ok = np.isfinite(r) & (r > RMIN) & (r < RMAX)
    return np.c_[r[ok]*np.cos(a[ok]), r[ok]*np.sin(a[ok])]
def normals(P, tree, k=6):
    d, idx = tree.query(P, k=k); N = np.zeros_like(P); good = np.zeros(len(P), bool)
    for i in range(len(P)):
        Q = P[idx[i]]; Q = Q-Q.mean(0); w, v_ = np.linalg.eigh(Q.T@Q)
        N[i] = v_[:, 0]; good[i] = (w[0] < 0.15*w[1]) and d[i, -1] < 0.5
    return N, good
def T(x): c, s = np.cos(x[2]), np.sin(x[2]); return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1]])
def v(M): return np.array([M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0])])
def icp(src, ref, tree, N, good, x0, it=30, maxd=0.5):
    x = x0.copy()
    for k in range(it):
        c, s = np.cos(x[2]), np.sin(x[2]); R = np.array([[c, -s], [s, c]])
        S = src@R.T+x[:2]; d, j = tree.query(S); m = (d < maxd) & good[j]
        if m.sum() < 30: return x, 0, np.inf
        n = N[j[m]]; e = np.sum((S[m]-ref[j[m]])*n, 1)
        h = 0.05; w = np.where(np.abs(e) < h, 1.0, h/np.abs(e))
        dS = src[m]@np.array([[-s, -c], [c, -s]]).T
        J = np.c_[n, np.sum(dS*n, 1)]
        H = (J*w[:, None]).T@J+1e-6*np.eye(3); g = (J*w[:, None]).T@e
        dx = -np.linalg.solve(H, g); x = x+dx
        if np.abs(dx).max() < 1e-5: break
        maxd = max(0.15, maxd*0.8)
    return x, int(m.sum()), float(np.sqrt(np.mean(e**2)))

def main(bag):
    R, (amin, ainc) = read_scans(bag)
    pose = np.eye(3); kf_pose = np.eye(3); kf = pts(R[0], amin, ainc)
    tree = cKDTree(kf); N, good = normals(kf, tree); last_rel = np.zeros(3)
    times = []; kf_count = 0; fails = 0; L = 0.0
    for i in range(1, len(R)):
        t0 = time.perf_counter()
        P = pts(R[i], amin, ainc)
        guess = v(np.linalg.inv(kf_pose)@pose@T(last_rel))
        x, nm, rms = icp(P, kf, tree, N, good, guess)
        if nm < 30: x = guess; fails += 1
        newpose = kf_pose@T(x)
        last_rel = v(np.linalg.inv(pose)@newpose); L += np.hypot(*last_rel[:2]); pose = newpose
        if np.hypot(*x[:2]) > 0.25 or abs(x[2]) > 0.15:
            kf_pose = pose; kf = P; tree = cKDTree(kf); N, good = normals(kf, tree); kf_count += 1
        times.append(time.perf_counter()-t0)
    t = np.array(times)*1000
    res = dict(bag=bag, scans=len(R), points_per_scan=int(R.shape[1]),
               ms_median=round(float(np.median(t)), 1), ms_p95=round(float(np.percentile(t, 95)), 1),
               ms_max=round(float(t.max()), 1), over_100ms=int((t > 100).sum()),
               keyframes=kf_count, fails=fails, path_m=round(L, 2))
    print(json.dumps(res, ensure_ascii=False))

if __name__ == '__main__':
    main(sys.argv[1])
