"""차 코드(tt02_control/pursuit.py RearPursuit)를 시뮬에 그대로 끼워 지금 Stanley와 비교 [시뮬, 상대 비교용]."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'src', 'tt02_control'))
from lane_sim import Sim, Params, TRACKS                      # noqa: E402
from tt02_control.pursuit import RearPursuit                  # noqa: E402


class CarPursuitSim(Sim):
    def __init__(self, track, p, **kw):
        super().__init__(track, p)
        self.rp = RearPursuit(**kw)

    def steer_cmd(self, lane):
        return self.rp.step(lane['lateral'], lane['heading'], lane['curvature'], self.p.lookahead,
                            self.p.speed, 1.0 / self.p.ctrl_hz)


R125 = [('S', 2.0), ('L', 1.25, 90), ('S', 1.5), ('R', 1.25, 90), ('S', 2.0)]
TR = {'R1.25': R125, 'R1.0': 'corner_R1.0', 'S자': 'scurve_R1.0', 'R0.75': 'corner_R0.75'}
DIST = {'없음': {}, 'µs비대칭': dict(left_gain=1.127, right_gain=0.873)}


def score(make):
    rows = {}
    for tn, tr in TR.items():
        c2, c4, ce, fin, n = [], [], [], 0, 0
        for vy in (0.6, 0.8):
            for dk in DIST.values():
                for sp in (0.5, 0.7, 1.0):
                    for seed in range(2):
                        r = make(tr, Params(view_y=vy, seed=seed, speed=sp, **dk)).run()
                        n += 1
                        m = r.metrics()
                        if not m['finished']:
                            c2.append(0); c4.append(0); continue
                        fin += 1
                        s = r.arr('s'); e = r.arr('e_centre')[s >= 1.0]; e = e[~np.isnan(e)]
                        c2.append(np.mean(np.abs(e) <= 0.02) * 100); c4.append(np.mean(np.abs(e) <= 0.04) * 100)
                        ce.append(np.mean(np.abs(e)) * 100)
        rows[tn] = (np.mean(c2), np.mean(c4), np.mean(ce) if ce else float('nan'), 100.0 * fin / n)
    return rows


if __name__ == '__main__':
    designs = {
        '지금 stanley (k_head 0.3)': lambda tr, p: Sim(tr, p),
        'stanley k_head 0.15': lambda tr, p: Sim(tr, Params(**{**p.__dict__, 'k_head': 0.15})),
        'pursuit_rear (차 코드 기본값)': lambda tr, p: CarPursuitSim(tr, p),
        'pursuit_rear a 0.25': lambda tr, p: CarPursuitSim(tr, p, lookahead_a=0.25),
    }
    print('트랙: ±2cm% / ±4cm% / 평균|e|cm / 완주%   (시야 0.6+0.8 x 외란 2 x 속도 0.5/0.7/1.0 x 시드 2)')
    for name, mk in designs.items():
        rows = score(mk)
        print(f'{name:28s} ' + ' | '.join(f'{t}: {a:4.0f}/{b:4.0f}/{c:4.1f}/{d:4.0f}' for t, (a, b, c, d) in rows.items()))
