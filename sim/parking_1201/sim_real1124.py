# 11-24 녹화(hi_2)로 잰 실제 칸 치수로 폐루프 전진 주차 시뮬을 다시 돌림 (12-01)
# 녹화 실측 [측정: BEV+ICP, 선 가운데 기준, ±2~3 cm]: 흰 가로선→칸 영역 시작 0.425, 1/2열 경계 0.88, 2/3열 1.385, 3열 끝 1.865,
#   입구선 = 차로 가운데 오른쪽 0.245, 1행/2행 경계 = 0.725. 선 굵기 2 cm [가정].
import sys, json, numpy as np
sys.path.insert(0, 'ros2/tt02_park')
import park_geom as G, sim_closed as S, montecarlo as MC
from tt02_park.park_core import DEFAULT_CFG
LX = S.LINE_X; LW = 0.02
REAL = dict(x0=LX + 0.88 + LW / 2, x1=LX + 1.385 - LW / 2, y1=G.LANE_Y - 0.245 - LW / 2, y0=G.LANE_Y - 0.725 + LW / 2)
REAL_NEIGH = [dict(x0=LX + 0.425 + LW / 2, x1=LX + 0.88 - LW / 2), dict(x0=LX + 1.385 + LW / 2, x1=LX + 1.865 - LW / 2)]
def set_track(real):
    G.SLOT.clear(); G.NEIGH.clear()
    if real: G.SLOT.update(REAL); G.NEIGH.extend(REAL_NEIGH)
    else:
        G.SLOT.update(dict(x0=6.626, x1=7.126, y0=3.970, y1=4.570)); G.NEIGH.extend([dict(x0=6.106, x1=6.606), dict(x0=7.146, x1=7.646)])
    S.BOX[:] = [((n['x0'] + n['x1']) / 2, (G.SLOT['y0'] + G.SLOT['y1']) / 2) for n in G.NEIGH]
REAL_CFG = dict(slot_w=REAL['x1'] - REAL['x0'], slot_d=REAL['y1'] - REAL['y0'], line_to_slot_x0=REAL['x0'] - LX,
                lane_to_slot_y1=G.LANE_Y - REAL['y1'], neigh_pitch=round(sum(S.BOX[i][0] for i in [1]) - 0, 3))
if __name__ == '__main__':
    set_track(True)
    REAL_CFG['neigh_pitch'] = round(S.BOX[1][0] - S.BOX[0][0], 3)
    print('real slot', {k: round(v, 3) for k, v in REAL.items()}, 'cfg', {k: round(v, 3) for k, v in REAL_CFG.items()})
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rows = []
    for name, e in [('기본 오차', S.BASE), ('오차 2배', S.X2)]:
        for cname, cfg in [('설정=도면값', None), ('설정=실측값', dict(DEFAULT_CFG, **REAL_CFG))]:
            m = S.mc(N, e, cfg=cfg); m.update(case=name, cfg=cname); print(m); rows.append(m)
    # 끝 자세 분포 (실측 설정, 기본 오차)
    rng = np.random.default_rng(7); ends = [S.run(rng, S.BASE, cfg=dict(DEFAULT_CFG, **REAL_CFG))['end'] for _ in range(200)]
    yaw = np.array([e[2] for e in ends]); print('end yaw deg mean %.1f sd %.1f' % (yaw.mean(), yaw.std()))
    rows.append(dict(end_yaw_mean=float(yaw.mean()), end_yaw_sd=float(yaw.std())))
    json.dump(dict(real=REAL, cfg=REAL_CFG, rows=rows), open('real1124_result.json', 'w'), ensure_ascii=False, indent=1)
