import pickle, glob, numpy as np, math, sys, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'); plt.rcParams['font.family'] = 'WenQuanYi Zen Hei'
sys.path.insert(0, '/tmp/simroot/sim_1124/match_1204'); import mcommon as M, judge as J
TR = M.Track()
m = np.load('/tmp/simroot/sim_1124/rl_1203/simdata/out/map_masks.npz'); R = float(m['res']); H, W = m['yel'].shape
RD = np.load('/tmp/cs/road.npz')['road']
BG = np.ones((H, W, 3)); BG[RD > 0] = (0.25, 0.25, 0.27); BG[m['wht'] > 0] = (0.85, 0.85, 0.85); BG[m['yel'] > 0] = (1.0, 0.8, 0.1)
EXT = (0, W * R, 0, H * R)
def exits(P):
    out = []
    for k in range(0, len(P), 3):
        mg, sc = J.tire_margins(TR, *P[k, 1:4])
        if min(mg.values()) < -J.THR and not (13.0 < sc < 20.3): out.append((P[k, 1], P[k, 2]))
    return np.array(out)
def panel(ax, cond, seg, lim, title):
    ax.imshow(BG, extent=EXT, origin='upper')
    for v, c in (('pre', '#ff4040'), ('post', '#30e030')):
        for f in sorted(glob.glob(f'o/r_{v}_{cond}_{seg}_*.pkl')):
            P = pickle.load(open(f, 'rb'))['path']; ax.plot(P[:, 1], P[:, 2], c, lw=1.0, alpha=0.8)
            E = exits(P)
            if len(E): ax.plot(E[:, 0], E[:, 1], 'x', c=c, ms=5, mew=1.5)
    ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3]); ax.set_aspect('equal'); ax.set_title(title, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
if __name__ == '__main__':
    cond = sys.argv[1]; name = sys.argv[2]
    fig = plt.figure(figsize=(16, 10))
    ax0 = fig.add_axes([0.02, 0.36, 0.62, 0.62]); panel(ax0, cond, 'A', (0, 10.2, 0, 6.2), ''); panel(ax0, cond, 'B', (0, 10.2, 0, 6.2), f'트랙 전체: 빨강 = 패치 전, 초록 = 패치 후 (각 8번, 출발 위치 조금씩 다름), x = 바퀴가 선 밖으로 나간 곳')
    ax1 = fig.add_axes([0.66, 0.52, 0.33, 0.46]); panel(ax1, cond, 'A', (7.6, 10.2, 4.0, 6.0), 'C1 (오른쪽 위 코너) 확대')
    ax2 = fig.add_axes([0.66, 0.03, 0.33, 0.46]); panel(ax2, cond, 'A', (8.0, 10.2, 0.6, 2.8), 'C2 (오른쪽 아래 코너) 확대')
    ax3 = fig.add_axes([0.02, 0.03, 0.30, 0.31]); panel(ax3, cond, 'B', (0.2, 2.8, 0.4, 2.6), 'C3 (왼쪽 아래 코너) 확대')
    ax4 = fig.add_axes([0.34, 0.03, 0.30, 0.31]); panel(ax4, cond, 'B', (0.2, 2.8, 3.4, 5.6), 'C4 (왼쪽 위 코너) 확대')
    fig.savefig(name, dpi=80)
