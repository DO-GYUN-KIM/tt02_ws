import json, numpy as np
from montecarlo import mc
import park_geom as G
OPTS = {
 'A 전진 한 번(차로 가운데)':      dict(kind='F', Rc=0.74, psi=65, L2=0.02, y0=G.LANE_Y),
 'A2 전진 한 번(왼쪽 6 cm 붙여)':  dict(kind='F', Rc=0.74, psi=70, L2=0.02, y0=G.LANE_Y + 0.06),
 'B 후진 한 번(지나쳐 서고 후진)':   dict(kind='R', Rc=0.74, psi=85, L2=0.02, y0=G.LANE_Y),
}
CASES = {
 '기본 오차':            dict(),
 '오차 2배':             dict(err=dict(y=0.06, th=4.0, x=0.04, R=(0.90, 1.15), yaw_end=4.0, stop=0.04)),
 '실제 선 5 cm 굵기':     dict(shrink=0.015),
 '옆 상자 40 cm':         dict(box_half=0.20),
}
rows = []
for on, o in OPTS.items():
    for cn, c in CASES.items():
        m = mc(o['kind'], o['Rc'], o['psi'], o['L2'], o['y0'], N=1200, **c)
        m.update(option=on, case=cn); rows.append(m); print(on, cn, m['p_full'], m['mean_score'], m['p_lane_out'], m['p_box_hit'])
    for cn, e in {'폐루프 끝오차 1.5 cm·2°': dict(cl_xy=0.015, cl_th=2.0), '폐루프 끝오차 3 cm·4°': dict(cl_xy=0.03, cl_th=4.0)}.items():
        m = mc(o['kind'], o['Rc'], o['psi'], o['L2'], o['y0'], N=1200, err=e, closed=True)
        m.update(option=on + ' + LiDAR 폐루프', case=cn); rows.append(m); print(on, '폐루프', cn, m['p_full'], m['mean_score'])
json.dump(rows, open('compare.json', 'w'), ensure_ascii=False, indent=1)
