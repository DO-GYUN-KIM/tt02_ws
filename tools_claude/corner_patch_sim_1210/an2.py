import pickle, numpy as np, pandas as pd
from mcap.reader import make_reader
B='/mnt/user-data/uploads/TT-02/tt02_ws_song4/run_snapshot_1208/bags_1209/bags_song5/race_run_1209_%s/race_run_1209_%s_0.mcap'
M='/mnt/user-data/uploads/TT-02/tt02_ws_song4/run_snapshot_1208/manual_1203_141201/manual_1203_141201_0.mcap'
PARK = {'143842': 16.60, '143933': 11.64, 'm141201': 1e9}
res = []; keep = {}
for b in ['143842','143933','m141201']:
    path = M if b.startswith('m') else B%(b,b)
    st = make_reader(open(path,'rb')).get_summary().statistics.message_start_time*1e-9
    d = pickle.load(open(f'data/{b}p.pkl' if b.startswith('m') else f'data/{b}.pkl','rb')); T = d['topics']; t0 = T['/lane/points'][0][0]
    od = np.array(T['/odom']); yaw = np.unwrap(od[:,3]); to = od[:,0]
    wz = lambda t, h=0.25: (np.interp(t+h, to, yaw) - np.interp(t-h, to, yaw))/(2*h)
    vs = {v: pd.read_csv(f'out/{b}_{v}.csv') for v in (['pre','post'] if b.startswith('m') else ['pre','post','pre_rec','post_rec'])}
    x0 = vs['pre']; ta = x0.t.values + t0; rel = ta - st
    sp = x0.v_meas.values
    w = wz(ta)
    valid = (rel < PARK[b]) & (sp > 0.15)
    corner = valid & (w < -0.5); straight = valid & (np.abs(w) < 0.15)
    keep[b] = (rel, w, valid)
    sets = dict(vs); 
    if not b.startswith('m'): sets['CAR'] = x0.assign(steer=x0.rec)
    for v, x in sets.items():
        s = x.steer.values
        res.append(dict(bag=b, ver=v, sec=round(valid.sum()/max(1,len(s))*(rel[-1]-rel[0]),1), n_c=int(corner.sum()), n_s=int(straight.sum()),
            c_left2=100*np.nanmean(s[corner] > 2.0), c_left5=100*np.nanmean(s[corner] > 5.0), c_maxleft=(np.nanmax(s[corner]) if corner.any() else np.nan),
            s_std=np.nanstd(s[straight]), s_gt10=100*np.nanmean(np.abs(s[straight]) > 10),
            lost=int(np.sum(x['mode'].values[valid] == 'lost')) if v != 'CAR' else np.nan,
            vs_car=np.nanmedian(np.abs(s - x0.rec.values)[valid]) if v != 'CAR' and not b.startswith('m') else np.nan))
pd.set_option('display.width', 250)
print(pd.DataFrame(res).round(2).to_string())
# external windows
for b, lo, hi in [('143933', 11.41, 13.5), ('143842', 16.25, 18.4), ('m141201', 20, 21.3)]:
    rel, w, valid = keep[b]
    for v in ['pre', 'post']:
        x = pd.read_csv(f'out/{b}_{v}.csv'); m = (rel >= lo) & (rel <= hi)
        print(b, v, 'window', lo, hi, 'n', m.sum(), 'max left', round(x.steer[m].max(),1), 'n left>2', int((x.steer[m] > 2).sum()), 'lost', int((x['mode'][m]=='lost').sum()), 'yawrate med', round(np.median(w[m]),2))
