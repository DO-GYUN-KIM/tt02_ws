import pickle, numpy as np, pandas as pd
from mcap.reader import make_reader
B='/mnt/user-data/uploads/TT-02/tt02_ws_song4/run_snapshot_1208/bags_1209/bags_song5/race_run_1209_%s/race_run_1209_%s_0.mcap'
PARK = {'143842': 16.60, '143933': 11.64, '142622': 1e9}
res = []
for b in ['142622','143842','143933']:
    st = make_reader(open(B%(b,b),'rb')).get_summary().statistics.message_start_time*1e-9
    d = pickle.load(open(f'data/{b}.pkl','rb')); T = d['topics']; t0 = T['/lane/points'][0][0]
    od = np.array(T['/odom']); yaw = np.unwrap(od[:,3]); to = od[:,0]
    def wz(t, h=0.25):
        a = np.interp(t+h, to, yaw); c = np.interp(t-h, to, yaw); return (a-c)/(2*h)
    vel = lambda t: np.hypot(np.interp(t+.2,to,od[:,1])-np.interp(t-.2,to,od[:,1]), np.interp(t+.2,to,od[:,2])-np.interp(t-.2,to,od[:,2]))/.4
    D = {v: pd.read_csv(f'out/{b}_{v}.csv') for v in ['pre','post','pre_rec','post_rec']}
    ta = D['pre'].t.values + t0
    rel = ta - st
    w = wz(ta); sp = vel(ta)
    valid = (rel < PARK[b]) & (sp > 0.15)
    corner = valid & (w < -0.5)
    straight = valid & (np.abs(w) < 0.15)
    for v, x in D.items():
        s = x.steer.values
        row = dict(bag=b, ver=v, n=int(valid.sum()), n_c=int(corner.sum()), n_s=int(straight.sum()),
                   corner_left_pct=100*np.mean(s[corner] > 2.0), corner_maxleft=s[corner].max(),
                   corner_left5_pct=100*np.mean(s[corner] > 5.0),
                   str_std=np.std(s[straight]), str_gt10=100*np.mean(np.abs(s[straight]) > 10),
                   lost=int(np.sum(x['mode'].values[valid] == 'lost')), hold=int(np.sum(x['mode'].values[valid] == 'hold')),
                   valid_maxleft=s[valid].max())
        if v == 'pre':
            r = x.rec.values; e = np.abs(s - r)[valid]
            row['vs_car_med'] = np.nanmedian(e); row['vs_car_p90'] = np.nanquantile(e, .9)
        if v == 'pre_rec':
            r = x.rec.values; e = np.abs(s - r)[valid]
            row['vs_car_med'] = np.nanmedian(e); row['vs_car_p90'] = np.nanquantile(e, .9)
        res.append(row)
    car = D['pre'].rec.values
    res.append(dict(bag=b, ver='CAR', n=int(valid.sum()), n_c=int(corner.sum()), n_s=int(straight.sum()),
               corner_left_pct=100*np.nanmean(car[corner] > 2.0), corner_maxleft=np.nanmax(car[corner]), corner_left5_pct=100*np.nanmean(car[corner] > 5.0),
               str_std=np.nanstd(car[straight]), str_gt10=100*np.nanmean(np.abs(car[straight]) > 10), valid_maxleft=np.nanmax(car[valid])))
pd.set_option('display.width', 250)
print(pd.DataFrame(res).round(2).to_string())
