import pickle, numpy as np, math, sys, imageio.v2 as iio, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
exec(open('/tmp/cs/viz.py').read().split("if __name__")[0])
cond, seed, out = sys.argv[1], sys.argv[2], sys.argv[3]
RS = {v: pickle.load(open(f'o/r_{v}_{cond}_A_{seed}.pkl', 'rb')) for v in ('pre', 'post')}
def box(x, y, h):
    c, s = math.cos(h), math.sin(h); pts = [(-0.08, 0.095), (0.36, 0.095), (0.36, -0.095), (-0.08, -0.095)]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]
t0 = min(r['path'][np.argmax(r['path'][:, 5] > 6.0), 0] for r in RS.values())
t1 = max(r['path'][-1, 0] for r in RS.values())
frames = []
fig, axs = plt.subplots(1, 2, figsize=(9, 7.5))
for tt in np.arange(t0, t1 + 0.6, 0.1):
    for ax, (v, c, nm) in zip(axs, (('pre', '#ff4040', '패치 전'), ('post', '#30e030', '패치 후'))):
        ax.clear(); ax.imshow(BG, extent=EXT, origin='upper')
        P = RS[v]['path']; k = min(np.searchsorted(P[:, 0], tt), len(P) - 1)
        ax.plot(P[:k, 1], P[:k, 2], c, lw=2)
        x, y, h, dw = P[k, 1:5]
        ax.add_patch(Polygon(box(x, y, h), closed=True, fc=c, ec='w', lw=1))
        mg, sc = J.tire_margins(TR, x, y, h); mm = min(mg.values())
        out_ = mm < -J.THR and not (13.0 < sc < 20.3)
        ax.set_title(f"{nm}   조향 {math.degrees(dw):+5.1f}°   선까지 {100*mm:+.0f} cm" + ("  이탈!" if out_ else ""), fontsize=11, color='red' if out_ else 'black')
        ax.set_xlim(7.4, 10.3); ax.set_ylim(0.6, 6.1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'시뮬 {cond} 출발 {seed}번, 속도 설정 0.65 m/s, 시간 {tt - t0:4.1f} s  (+ = 왼쪽 조향)', fontsize=12)
    fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
iio.mimsave(out, frames[::1], duration=0.1, loop=0)
print(out, len(frames))
