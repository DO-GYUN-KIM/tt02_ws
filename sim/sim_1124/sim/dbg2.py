import numpy as np, math, world, lane_core as lc
r = world.run('B', 'PP0', 0.8, 'A_고전', 0, log=True)
q = [q for q in r['rows'] if q['t'] > 8.02][0]
x, y, th = q['x'], q['y'], q['th']
P = q['pts'] - [x, y]; cs, sn = math.cos(th), math.sin(th)
pts = np.c_[P[:, 0] * cs + P[:, 1] * sn, -P[:, 0] * sn + P[:, 1] * cs]
print('t', q['t'], 'lp', q['lp'], 'npts', len(pts))
print('x range', pts[:, 0].min(), pts[:, 0].max(), 'y hist', np.histogram(pts[:, 1], bins=12, range=(-0.6, 0.6)))
C, psi = lc.LaneModel.samples(q['lp'])
d, sidx = lc.signed_dist(pts, C, psi)
print('d hist', np.histogram(d, bins=12, range=(-0.6, 0.6)))
print('sidx range', sidx.min(), sidx.max())
