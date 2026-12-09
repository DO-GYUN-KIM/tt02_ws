"""replay saved masks (from a sim run) through VERDIR open-loop -> steer per frame"""
import sys, pickle, numpy as np
ver, src = sys.argv[1], sys.argv[2]
exec(open('/tmp/cs/sim.py').read().replace("ver, cond, seed, out = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), sys.argv[4]","ver, cond, seed, out = sys.argv[1], {}, 0, '/dev/null'").split('S0, S1 =')[0])
r = pickle.load(open(src, 'rb')); out = []
for (tn, vm, v_set, side, pk) in r['masks']:
    am = np.unpackbits(pk)[:150*320].reshape(150, 320) if False else np.unpackbits(pk, count=AE.area_mask_small(np.zeros(0),np.zeros(0)).size).reshape(240,320)
    F.est.prefer = side or None; F.est.prefer_force = side in ("L", "R")
    G, info = AE.fit_area_lines(am, ug, roi_row=180, x_max=veh.cam_x + 1.30, tol=0.025, w_min=0.35, w_max=0.85, lshift=0.03, lshift_rmax=2.0, par_tol=0.0, prefer=side)
    X_, Y_ = np.asarray(G[0], float), np.asarray(G[1], float)
    ok = np.isfinite(X_) & (X_ - veh.cam_x <= 1.30) & (np.abs(Y_) <= 0.60)
    d, vc, inf = F.on_frame(np.c_[X_[ok], Y_[ok]], tn - g["tau_cam"], tn, vm, v_set)
    out.append((tn, d))
pickle.dump(np.array(out), open(sys.argv[3], 'wb'))
