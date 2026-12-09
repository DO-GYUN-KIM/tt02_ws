import glob, pickle, numpy as np, sys, collections
sys.path.insert(0, '/tmp/simroot/sim_1124/match_1204')
import mcommon as M, judge as J
TR = M.Track()
Z = [("C1", 7.0, 9.6), ("zig", 9.6, 11.2), ("C2", 11.4, 13.0), ("C3", 20.4, 22.6), ("C4", 23.8, 26.0)]
STR = [(1.0, 6.5), (26.5, 29.5)]
rows = []
for f in sorted(glob.glob('o/r_*.pkl')):
    _, v, c, sg, sd = f[:-4].split('/')[-1].split('_')
    r = pickle.load(open(f, 'rb')); P = r['path']; fr = np.array([[x[0], x[1]] for x in r['frames']])
    sf = np.interp(fr[:, 0], P[:, 0], P[:, 5])
    zm = {}
    for k in range(0, len(P), 3):
        mg, sc = J.tire_margins(TR, P[k, 1], P[k, 2], P[k, 3]); m = min(mg.values())
        z = next((n for n, a, b in Z if a <= sc < b), None)
        if z: zm[z] = min(zm.get(z, 9), m)
    d = dict(v=v, c=c, sg=sg, seed=sd, done=r['reason'] == '', reason=r['reason'], s_end=r['s_end'])
    for n, a, b in Z:
        if n in zm:
            q = (sf >= a) & (sf < b)
            d[n] = zm[n]; d[n + '_wrong'] = float((np.degrees(fr[q, 1]) > 2).mean()) if q.any() else np.nan
            d[n + '_maxL'] = float(np.degrees(fr[q, 1]).max()) if q.any() else np.nan
    q = np.zeros(len(P), bool)
    for a, b in STR: q |= (P[:, 5] >= a) & (P[:, 5] < b)
    d['str_e_sd'] = float(np.std(P[q, 7])) * 100 if q.sum() > 50 else np.nan
    rows.append(d)
pickle.dump(rows, open('rows.pkl', 'wb'))
G = collections.defaultdict(list)
for d in rows: G[(d['c'], d['sg'], d['v'])].append(d)
THR = J.THR
print("cond seg ver | 완주 | zone: 이탈수/n 최소여유cm(중앙) 반대조향% 최대왼°")
for k in sorted(G):
    L = G[k]; s = f"{k[0]:6s} {k[1]} {k[2]:4s} | done {sum(d['done'] for d in L)}/{len(L)} |"
    for n, _, _ in Z:
        vals = [d[n] for d in L if n in d]
        if not vals: continue
        ex = sum(x < -THR for x in vals)
        s += f" {n}: {ex}/{len(vals)} {100*np.median(vals):+.0f} w{100*np.nanmean([d[n+'_wrong'] for d in L if n in d]):.0f}% L{np.nanmax([d[n+'_maxL'] for d in L if n in d]):.0f} |"
    s += f" 직선흔들림sd {np.nanmean([d['str_e_sd'] for d in L]):.1f}cm"
    print(s)
