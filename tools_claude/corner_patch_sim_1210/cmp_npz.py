import sys, pickle, numpy as np, cv2
from types import SimpleNamespace
sys.path.insert(0, '/tmp/ev/ver/pre')
from tt02_lane_follow import area_edges as AE
from tt02_lane_follow.park_vision import ground_xy
veh = SimpleNamespace(cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0)
d = pickle.load(open('data/143933.pkl', 'rb')); K, Dd = d['K'], d['D']
z = np.load('/tmp/ev/patch/validation/143933.npz')
print('npz t range', z['t'][:3], z['receive'][:3], len(z['t']))
print('mine stamps', [f[1] for f in d['frames'][:3]], [f[0] for f in d['frames'][:3]])
def ug(u, v):
    u = np.asarray(u, float); v = np.asarray(v, float)
    if not len(u): return u, v
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, Dd, P=K).reshape(-1, 2)
    return ground_xy(K, veh, q[:, 0].astype(float), q[:, 1].astype(float))
rec = {round(s, 6): (t,a) for (t, s, a) in d['topics']['/lane/points']}
t0 = d['topics']['/lane/points'][0][0]
b0 = d['frames'][0][0] - z['t'][0]
mine = {round(f[0]-b0, 3): f for f in d['frames']}
for i in range(0, len(z['t']), 1):
    key = round(z['t'][i], 3)
    f = mine.get(key)
    if f is None: continue
    am = AE.area_mask_small(f[2], f[3])
    m2 = cv2.morphologyEx(z['mask'][i], cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m2, 8)
    if n > 2: m2 = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    inter = (am & m2).sum(); uni = (am | m2).sum()
    R = rec[round(f[1], 6)][1].astype(float)
    out = []
    for m in (am, m2):
        G, info = AE.fit_area_lines(m, ug, roi_row=180, x_max=1.6, lshift=0.03)
        X, Y = np.asarray(G[0]), np.asarray(G[1]); ok = np.isfinite(X) & (X - 0.3 <= 1.3) & (abs(Y) <= .6)
        P = np.c_[X[ok], Y[ok]]
        nn = np.median(np.min(np.hypot(R[:, None, 0]-P[None, :, 0], R[:, None, 1]-P[None, :, 1]), axis=1)) if len(P) and len(R) else (0 if len(P)==len(R) else 9)
        out.append((len(P), round(float(nn),3)))
    if i % 4 == 0 or out[0][1] > .02:
        print(i, round(z['t'][i],2), 'IoU', round(inter/max(uni,1),3), 'rec', len(R), 'mine', out[0], 'theirs', out[1])
