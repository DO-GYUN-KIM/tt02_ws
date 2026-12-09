import sys, pickle, numpy as np, cv2, math
from types import SimpleNamespace
sys.path.insert(0, '/tmp/ev/ver/pre')
from tt02_lane_follow import area_edges as AE
from tt02_lane_follow.park_vision import ground_xy
veh = SimpleNamespace(cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0)
d = pickle.load(open(sys.argv[1], 'rb')); K, Dd = d['K'], d['D']
def ug(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float)
    if not len(u): return u, v
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, Dd, P=K).reshape(-1, 2)
    return ground_xy(K, veh, q[:, 0].astype(float), q[:, 1].astype(float))
rec = {round(s, 6): a for (t, s, a) in d['topics']['/lane/points']}
errs = []
for i, (t, s, U, V) in enumerate(d['frames']):
    am = AE.area_mask_small(U, V)
    G, info = AE.fit_area_lines(am, ug, roi_row=180, x_max=1.6, lshift=0.03)
    X, Y = np.asarray(G[0]), np.asarray(G[1]); ok = np.isfinite(X) & (X - 0.3 <= 1.3) & (abs(Y) <= .6)
    P = np.c_[X[ok], Y[ok]]; R = rec[round(s, 6)].astype(float)
    if len(P) and len(R):
        dd = np.min(np.hypot(R[:, None, 0] - P[None, :, 0], R[:, None, 1] - P[None, :, 1]), axis=1)
        errs.append(np.median(dd))
    if i % 10 == 0:
        print(i, len(U), 'mine', len(P), 'rec', len(R), 'L/R', info['L'] is not None, info['R'] is not None, 'med nn', round(float(np.median(dd)), 3) if len(P) and len(R) else None)
print('median of median nn dist', np.median(errs), 'p90', np.quantile(errs, .9))
