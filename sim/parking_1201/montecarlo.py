# 오차를 넣어 각 방식의 만점 확률·평균 점수를 구함 (차 없이, 도면+CAD 기준)
import numpy as np, json, sys
import park_geom as G
from park_geom import corners, simulate
rng = np.random.default_rng(1201)
SCX = (G.SLOT['x0'] + G.SLOT['x1']) / 2
LINES = None
def penalty(x, y, th, shrink=0.0):
    """끝 자세에서 차체가 겹치는 선 개수 -> 감점 3점씩. shrink: 실제 선이 도면보다 굵을 때 칸 안쪽이 줄어드는 양(한쪽)"""
    P = corners(x, y, th); s = G.SLOT; n = 0
    if P[:, 0].min() < s['x0'] + shrink: n += 1
    if P[:, 0].max() > s['x1'] - shrink: n += 1
    if P[:, 1].min() < s['y0'] + shrink: n += 1
    if P[:, 1].max() > s['y1'] - shrink: n += 1
    return n
def nominal_xs(kind, segs, y0):
    r0 = simulate(0.0, y0, 0.0, segs, ds=0.01)
    P = corners(r0['end'][0], r0['end'][1], np.radians(r0['end'][2]))
    return SCX - (P[:, 0].min() + P[:, 0].max()) / 2
def mc(kind, Rc, psi, L2, y0, N=1500, err=None, closed=False, shrink=0.0, box_half=0.15):
    e = dict(y=0.03, th=2.0, x=0.02, R=(0.95, 1.08), yaw_end=2.0, stop=0.02)
    if err: e.update(err)
    d = 1 if kind == 'F' else -1
    tgt = -psi if kind == 'F' else psi
    segs = [('arc', d, -Rc, tgt), ('line', d, L2)]
    xs = nominal_xs(kind, segs, y0)
    nom = simulate(xs, y0, 0.0, segs, ds=0.01)
    pens = []; outs = 0; hits = 0
    for _ in range(N):
        if closed:
            # 폐루프 [추정 모형]: 마지막 접근 중 LiDAR로 칸(옆 상자) 위치를 다시 재서 경로를 고침 -> 끝 자세 오차만 남음
            ex, ey, eth = nom['end']
            x = ex + rng.normal(0, e['cl_xy']); y = ey + rng.normal(0, e['cl_xy']); th = np.radians(eth + rng.normal(0, e['cl_th']))
            r = dict(out=nom['out'], hit=nom['hit']); fx, fy, fth = x, y, th
        else:
            sg = [('arc', d, -Rc, tgt + rng.normal(0, e['yaw_end'])), ('line', d, L2)]
            r = simulate(xs + rng.normal(0, e['x']), y0 + rng.normal(0, e['y']), np.radians(rng.normal(0, e['th'])), sg,
                         R_scale=rng.uniform(*e['R']), ds=0.01, stop_err=rng.normal(0, e['stop']), box_half=box_half)
            fx, fy, fth = r['end'][0], r['end'][1], np.radians(r['end'][2])
        n = penalty(fx, fy, fth, shrink)
        pens.append(n); outs += r['out']; hits += r['hit']
    pens = np.array(pens)
    score = 10 - 3 * pens
    return dict(kind=kind, Rc=Rc, psi=psi, L2=L2, y0=round(y0, 4), xs=round(xs, 3), nominal_margin=round(nom['margin'], 3),
                p_full=round(float((pens == 0).mean()), 3), mean_score=round(float(score.mean()), 2),
                p_lane_out=round(outs / N, 3), p_box_hit=round(hits / N, 3))
if __name__ == '__main__':
    res = json.load(open('search_result.json'))
    out = []
    for kind in ['F', 'R']:
        ok = [r for r in res[kind] if r['margin'] > 0.04 and not r['out'] and not r['hit']]
        ok.sort(key=lambda r: -r['margin'])
        cands = ok[:12]
        best = []
        for c in cands:
            m = mc(kind, c['Rc'], c['psi'], c['L2'], c['y0'], N=400)
            best.append(m)
        best.sort(key=lambda m: (-m['p_full'] + m['p_lane_out'] + m['p_box_hit']))
        print(kind, '오차 넣은 상위 3'); [print('  ', b) for b in best[:3]]
        out += best
    json.dump(out, open('mc_candidates.json', 'w'), ensure_ascii=False, indent=1)
