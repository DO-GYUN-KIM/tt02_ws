# 각 방식의 명목(오차 0) 최적 조합: 끝 자세는 시작 x 와 무관한 형태이므로, 차체 가운데가 칸 가운데 x 에 오도록 시작 x 를 정함
import numpy as np, json
from park_geom import *
SCX = (SLOT['x0'] + SLOT['x1']) / 2
def run(kind, Rc, psi, L2, y0):
    d = 1 if kind == 'F' else -1
    segs = [('arc', d, -Rc, -psi if kind == 'F' else psi), ('line', d, L2)]
    r0 = simulate(0.0, y0, 0.0, segs, ds=0.01)
    P = corners(*r0['end'][:2], np.radians(r0['end'][2]))
    xs = SCX - (P[:, 0].min() + P[:, 0].max()) / 2
    r = simulate(xs, y0, 0.0, segs, ds=0.01)
    return r, xs, segs
out = {}
for kind in ['F', 'R']:
    rows = []
    for Rc in [0.74, 0.80, 0.90, 1.0, 1.2]:
        for psi in range(50, 91, 5):
            for L2 in np.arange(0, 0.41, 0.02):
                for y0 in [LANE_Y, LANE_Y + 0.06, LANE_Y + 0.12]:
                    r, xs, segs = run(kind, Rc, psi, L2, y0)
                    rows.append(dict(kind=kind, Rc=Rc, psi=psi, L2=round(L2, 2), y0=round(y0, 4), xs=round(xs, 3),
                                     margin=round(r['margin'], 4), out=r['out'], hit=r['hit'], end=[round(v, 3) for v in r['end']]))
    ok = [r for r in rows if r['margin'] > 0 and not r['out'] and not r['hit']]
    ok.sort(key=lambda r: -r['margin'])
    print(kind, '성공 조합', len(ok), '/', len(rows))
    for r in ok[:6]: print('  ', r)
    # 차로 가운데(y0=LANE_Y) 에서 출발하는 경우만
    oc = [r for r in ok if r['y0'] == LANE_Y]
    print('  차로 가운데 출발 최고:', oc[0] if oc else None)
    out[kind] = rows
json.dump(out, open('search_result.json', 'w'), ensure_ascii=False)
