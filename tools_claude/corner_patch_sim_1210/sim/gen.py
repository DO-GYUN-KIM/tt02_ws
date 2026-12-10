import glob, pickle, json, numpy as np, sys, re, cv2
sys.path.insert(0, '/tmp/simroot/sim_1124/match_1204'); import mcommon as M, judge as J
TR = M.Track()
Z = [("C1", 7.0, 9.6), ("zig", 9.6, 11.2), ("C2", 11.4, 13.0), ("C3", 20.4, 22.6), ("C4", 23.8, 26.0)]
runs = {}
for f in sorted(glob.glob('o/grid/*.pkl')):
    key = f.split('/')[-1][:-4]
    r = pickle.load(open(f, 'rb')); P = r['path']
    idx = np.arange(0, len(P), 5)          # 0.1 s
    pts = []; zm = {}
    for k in idx:
        t, x, y, h, dw, s, v, e = P[k]
        mg, sc = J.tire_margins(TR, x, y, h); m = min(mg.values())
        z = next((n for n, a, b in Z if a <= sc < b), None)
        if z and m < zm.get(z, (9,))[0]: zm[z] = (m, 'in' if min(mg, key=mg.get)[1] == 'R' else 'out')
        pts.append([round(x, 3), round(y, 3), round(h, 3), round(float(np.degrees(dw)), 1), round(v, 2), round(100 * m, 1)])
    runs[key] = dict(p=pts, end=r['reason'] or 'ok', z={k: [round(100 * v[0], 1), v[1]] for k, v in zm.items()})
json.dump(dict(runs=runs, thr=round(100 * J.THR, 2)), open('/tmp/web/data.json', 'w'), separators=(',', ':'))
# background map 5 mm -> 1 cm px, colours
m = np.load('/tmp/simroot/sim_1124/rl_1203/simdata/out/map_masks.npz'); RD = np.load('/tmp/cs/road.npz')['road']
H, W = m['yel'].shape
img = np.full((H, W, 3), (236, 238, 240), np.uint8)
img[RD > 0] = (52, 50, 48); img[m['wht'] > 0] = (225, 225, 225); img[m['yel'] > 0] = (20, 190, 245)
img = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite('/tmp/web/map.png', img)
print(len(runs), 'runs', W * 0.005, H * 0.005)
