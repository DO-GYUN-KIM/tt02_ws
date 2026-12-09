import pickle, numpy as np
from scipy.spatial import cKDTree
d = pickle.load(open('data/m141201.pkl','rb')); T = d['topics']
enc = np.array([(t, a[2]) for t, a in T['/encoder/hz'] if len(a) >= 3])
def v_at(t):
    c1 = np.interp(t, enc[:,0], enc[:,1]); c0 = np.interp(t-0.1, enc[:,0], enc[:,1]); return abs(c1-c0)*0.000887/0.1
# scan-to-scan ICP yaw
def pts(sc):
    t, a0, da, r = sc; ang = a0 + da*np.arange(len(r)); ok = np.isfinite(r) & (r > 0.2) & (r < 6)
    return np.c_[r[ok]*np.cos(ang[ok]), r[ok]*np.sin(ang[ok])]
yaw = [0.0]; ts = [T['/scan'][0][0]]
prev = pts(T['/scan'][0])
for sc in T['/scan'][1:]:
    cur = pts(sc); R = np.eye(2); tr = np.zeros(2); tree = cKDTree(prev)
    for _ in range(20):
        q = cur @ R.T + tr; dd, ii = tree.query(q); m = dd < 0.15
        if m.sum() < 30: break
        A = q[m]; Bp = prev[ii[m]]; ca, cb = A.mean(0), Bp.mean(0)
        U, S, Vt = np.linalg.svd((A-ca).T @ (Bp-cb)); Ri = (U @ Vt).T
        if np.linalg.det(Ri) < 0: Vt[1] *= -1; Ri = (U @ Vt).T
        R = Ri @ R; tr = Ri @ tr + cb - Ri @ ca
    yaw.append(yaw[-1] + np.arctan2(R[1,0], R[0,0])); ts.append(sc[0]); prev = cur
yaw = np.array(yaw); ts = np.array(ts)
# laser yaw sign: lidar_yaw = pi (upside? rotation about z by pi keeps yaw rate sign)
T['/odom'] = [(t, 0.0, 0.0, y, 0.0, 0.0) for t, y in zip(ts, yaw)]
T['/lane/points'] = [(t, s, np.zeros((0,2), np.float32)) for (t, s, U, V) in d['frames']]
T['/lane_follow/debug'] = [(t, [0]*7 + [v_at(t)]) for (t, s, U, V) in d['frames']]
T['/lane_follow_raw/steer_rad'] = []; T['/mission/state'] = []
d['enc'] = enc
pickle.dump(d, open('data/m141201p.pkl','wb'))
print('total yaw deg', np.degrees(yaw[-1]-yaw[0]), 'dur', ts[-1]-ts[0])
w = np.gradient(yaw, ts); print('yaw rate pct', np.percentile(w, [5,50,95]).round(2))
