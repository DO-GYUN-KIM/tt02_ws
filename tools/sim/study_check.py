"""lane_sim.py 검증: 정상 동작(sanity) 시험 + 가정 민감도. lane_sim.py는 고치지 않는다.

python3 tools/sim/study_check.py  -> tools/sim/results/check/ 에 sanity.json, sensitivity.csv, 그림
"""
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_sim as ls  # noqa: E402
from lane_sim import Params, Sim, WHEELBASE as L, AXLE_BEHIND_BUMPER as AB, MAX_STEER  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'check')
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- helpers
def osc_hyst(cmd, t, thr=0.03):
    """제안 흔들림 지표: 히스테리시스 thr(rad) 꼭짓점 검출. 방향이 바뀐 뒤 thr 이상 되돌아가야 1회."""
    if len(cmd) < 2:
        return 0.0
    flips, dirn = 0, 0
    hi = lo = cmd[0]
    for v in cmd[1:]:
        if dirn == 0:                     # 처음: 시작점에서 thr 넘게 움직인 방향으로 정함
            hi, lo = max(hi, v), min(lo, v)
            if hi - v > thr:
                dirn, lo = -1, v
            elif v - lo > thr:
                dirn, hi = 1, v
        elif dirn > 0:
            hi = max(hi, v)
            if hi - v > thr:
                flips += 1; dirn, lo = -1, v
        else:
            lo = min(lo, v)
            if v - lo > thr:
                flips += 1; dirn, hi = 1, v
    return flips / max(t[-1] - t[0], 1e-3)


def window(res, s0, s1):
    s = res.arr('s')
    return (s >= s0) & (s <= s1)


# ---------------------------------------------------------------- 1. 회전원
def test_turn_circle():
    sim = Sim('straight', Params(noise_m=0.0))
    sim.perceive = lambda *a, **k: dict(lateral=0.0, heading=0.0, curvature=0.0)
    sim.steer_cmd = lambda lane: 10.0           # 클립되어 MAX_STEER
    sim.s_end = 1e9
    r = sim.run(t_max=12.0)
    x, y, th = r.arr('x'), r.arr('y'), r.arr('th')
    m = r.arr('t') > 2.0
    x, y, th = x[m], y[m], th[m]

    def diam(px, py):
        A = np.column_stack((px, py, np.ones_like(px)))
        b = -(px ** 2 + py ** 2)
        c = np.linalg.lstsq(A, b, rcond=None)[0]
        return 2 * math.sqrt(c[0] ** 2 / 4 + c[1] ** 2 / 4 - c[2])
    rear = diam(x, y)
    # 바깥 앞바퀴 바깥면 (오른쪽, 왼쪽 회전), 바깥 앞범퍼 모서리
    fx = x + L * np.cos(th) + ls.FRONT_OUTER * np.sin(th)
    fy = y + L * np.sin(th) - ls.FRONT_OUTER * np.cos(th)
    return dict(rear_axle_diam_m=rear, analytic_rear_axle_diam_m=2 * L / math.tan(MAX_STEER),
                outer_front_wheel_diam_m=diam(fx, fy),
                analytic_outer_front_wheel_diam_m=2 * math.hypot(L / math.tan(MAX_STEER) + ls.FRONT_OUTER, L))


# ---------------------------------------------------------------- 2. 직선
def test_straight():
    out = {}
    for noise in (0.0, 0.005):
        r = Sim('straight', Params(noise_m=noise)).run()
        m = r.metrics()
        ef = r.arr('e_front')[r.arr('s') > 1.0]
        c = r.arr('cmd')[r.arr('s') > 1.0]
        out[f'noise_{noise}'] = dict(front_max_abs_cm=float(np.nanmax(np.abs(ef)) * 100), cmd_std=float(np.std(c)),
                                     osc_per_s_sim=m['osc_per_s'],
                                     osc_per_s_hyst003=osc_hyst(r.arr('cmd')[r.arr('s') > 1], r.arr('t')[r.arr('s') > 1]))
    return out


# ---------------------------------------------------------------- 3. 원 정상상태 (해석)
def ss_terms(Rr, R, p):
    """뒷축 반지름 Rr로 반지름 R(선) 원을 동심으로 왼쪽으로 돌 때 lane/제어 값 (잡음 없음, 같은 윈도우·맞춤)."""
    yl = lambda xr: Rr - math.sqrt(R * R - xr * xr)       # 뒷축 좌표 선 (가까운 가지)
    xs, ys = [], []
    for i in range(ls.N_WIN):
        xc = (i + 0.5) * 1.5 / ls.N_WIN
        xr = xc + L + AB
        if not (ls.VIEW_X[0] <= xc <= ls.VIEW_X[1]) or xr >= R:
            continue
        yy = yl(xr)
        if abs(yy) > ls.VIEW_Y:
            continue
        xs.append(xc); ys.append(yy)
    if len(xs) < 3:
        return None
    coef = np.polyfit(xs, ys, 2) if len(xs) >= 4 else np.concatenate([[0.0], np.polyfit(xs, ys, 1)])
    la = p.lookahead
    lat, head, k = np.polyval(coef, la), math.atan(2 * coef[0] * la + coef[1]), 2 * coef[0]
    d = p.lookahead + p.axle_behind
    e = lat - 0.5 * k * d * d if p.at_axle else lat
    cmd = p.k_head * head + math.atan(p.k_lat * e) + p.k_ff * math.atan(L * k)
    return dict(cmd=cmd, e=e, lat=lat, head=head, k=k, n=len(xs),
                e_front=yl(L), e_centre=yl(L / 2), e_rear=yl(0.0))


def ss_solve(R, p):
    """cmd(Rr) = atan(L/Rr) 근 (뒷축 반지름). 격자에서 부호 바뀌는 곳을 찾아 이분법."""
    def f(Rr):
        t = ss_terms(Rr, R, p)
        return None if t is None else t['cmd'] - math.atan(L / Rr)
    grid = np.linspace(R - 0.35, R + 0.35, 141)
    vals = [f(g) for g in grid]
    br = None
    for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if fa is not None and fb is not None and (fa > 0) != (fb > 0):
            br = (a, b, fa); break
    if br is None:
        return math.nan, dict(e_front=math.nan, e_centre=math.nan, e=math.nan, cmd=math.nan, n=0, head=math.nan, k=math.nan)
    lo, hi, flo = br
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    Rr = 0.5 * (lo + hi)
    return Rr, ss_terms(Rr, R, p)


def ss_smallangle(R, p):
    """작은 각 근사 닫힌 식. y(x) ~ D + x^2/(2R), 곡률 1/R, 방향 = atan(x_l/R)."""
    d = p.lookahead + p.axle_behind
    xl = L + d
    rhs = math.atan(L / R) - p.k_ff * math.atan(L / R) - p.k_head * math.atan(xl / R)
    e = math.tan(rhs) / p.k_lat
    D = e - (L * L + 2 * L * d) / (2 * R)              # e = lat - k d^2/2 = D + (L^2 + 2 L d)/(2R)
    return dict(e=e, e_front=D + L * L / (2 * R), note='e_front = e - L*d/R')


def test_circle():
    out = {}
    for R in (1.0, 1.25, 1.5):
        p = Params(noise_m=0.0)
        Rr, t = ss_solve(R, p)
        segs = [('S', 1.5), ('L', R, 270)]
        r = Sim(segs, p).run()
        s_c = 1.5 + R * math.radians(270)
        w = window(r, s_c - 1.5, s_c - 0.3)
        out[f'R{R}'] = dict(
            analytic_Rr=Rr, analytic_e_front_cm=t['e_front'] * 100, analytic_e_centre_cm=t['e_centre'] * 100,
            analytic_e_ctrl_cm=t['e'] * 100, analytic_cmd=t['cmd'], analytic_points=t['n'],
            analytic_heading_term=p.k_head * t['head'], analytic_ff_term=p.k_ff * math.atan(L * t['k']),
            smallangle_e_front_cm=ss_smallangle(R, p)['e_front'] * 100,
            sim_e_front_cm=float(np.nanmedian(r.arr('e_front')[w]) * 100),
            sim_e_centre_cm=float(np.nanmedian(r.arr('e_centre')[w]) * 100),
            sim_cmd=float(np.median(r.arr('cmd')[w])), sim_cmd_std=float(np.std(r.arr('cmd')[w])),
            sim_sat_pct=float(np.mean(r.arr('sat')[w]) * 100), sim_stopped=r.stopped)
        # 같은 원, at_axle 끔 / k_head 0 일 때 해석 정상상태 (설계 이해용)
        for tag, kw in (('at_axle_off', dict(at_axle=False)), ('k_head0', dict(k_head=0.0)),
                        ('repo_yaml_ff015_ab020', dict(k_ff=0.15, axle_behind=0.20))):
            _, t2 = ss_solve(R, replace_p(p, **kw))
            out[f'R{R}'][f'analytic_e_front_cm_{tag}'] = t2['e_front'] * 100
    return out


def replace_p(p, **kw):
    from dataclasses import replace
    return replace(p, **kw)


# ---------------------------------------------------------------- 4. 쏠림
def test_pull():
    out = {}
    for pull in (0.05, -0.05):
        p = Params(noise_m=0.0, steer_pull=pull)
        r = Sim([('S', 8.0)], p).run()
        w = window(r, 5.0, 7.8)
        out[f'pull_{pull:+.2f}'] = dict(analytic_e_cm=math.tan(-pull) / p.k_lat * 100,
                                        sim_e_front_cm=float(np.nanmedian(r.arr('e_front')[w]) * 100),
                                        sim_e_rear_cm=float(np.nanmedian(r.arr('e_rear')[w]) * 100),
                                        sim_cmd=float(np.median(r.arr('cmd')[w])))
    return out


# ---------------------------------------------------------------- 5. 민감도
def corner_track(R):
    return [('S', 2.0), ('L', R, 90), ('S', 1.5), ('R', R, 90), ('S', 2.0)]


KEYS = ['between_front', 'min_ok', 'front_max_abs_cm', 'sat', 'straight_med_cm', 'left_med_cm', 'right_med_cm',
        'left_sat', 'right_sat', 'osc_per_s']
SEEDS = (0, 1, 2)


def run_avg(track, **kw):
    acc = {}
    oh = []
    for sd in SEEDS:
        r = Sim(track, Params(seed=sd, **kw)).run()
        m = r.metrics()
        for k in KEYS + ['stopped']:
            acc.setdefault(k, []).append(float(m.get(k, math.nan)))
        s = r.arr('s')
        oh.append(osc_hyst(r.arr('cmd')[s >= 1.0], r.arr('t')[s >= 1.0]))
    out = {k: float(np.mean(v)) for k, v in acc.items()}
    out['osc_hyst'] = float(np.mean(oh))
    return out


SWEEP = [('speed', (0.5, 0.7, 1.0)), ('delay_s', (0.04, 0.08, 0.15)), ('servo_tau', (0.03, 0.06, 0.12)),
         ('noise_m', (0.002, 0.005, 0.01)), ('radius', (0.75, 1.0, 1.25)), ('view_y', (0.4, 0.6, 0.8))]


def sensitivity():
    rows = []
    for mode in ('stanley', 'pure_pursuit'):
        for pull in (0.0, 0.05):
            for name, vals in SWEEP:
                for v in vals:
                    kw = dict(mode=mode, steer_pull=pull)
                    R = 1.0
                    vy0 = ls.VIEW_Y
                    if name == 'radius':
                        R = v
                    elif name == 'view_y':
                        ls.VIEW_Y = v                 # perceive가 모듈 전역을 읽음
                    else:
                        kw[name] = v
                    try:
                        m = run_avg(corner_track(R), **kw)
                    finally:
                        ls.VIEW_Y = vy0
                    rows.append(dict(mode=mode, pull=pull, param=name, value=v, **m))
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, len(SWEEP), figsize=(17, 6.5), sharey='row')
    for j, (name, vals) in enumerate(SWEEP):
        for pull, ls_ in ((0.0, '-'), (0.05, '--')):
            sel = [r for r in rows if r['param'] == name and r['pull'] == pull and r['mode'] == 'stanley']
            xv = [r['value'] for r in sel]
            for key, col in (('left_med_cm', '#2a6fdb'), ('right_med_cm', '#d9534f'), ('straight_med_cm', '#555555')):
                axs[0, j].plot(xv, [r[key] for r in sel], ls_, color=col, marker='o',
                               label=f"{key.split('_')[0]} pull={pull}" if j == 0 else None)
            axs[1, j].plot(xv, [r['min_ok'] for r in sel], ls_, color='#2a6fdb', marker='o',
                           label=f'stanley pull={pull}' if j == 0 else None)
            selp = [r for r in rows if r['param'] == name and r['pull'] == pull and r['mode'] == 'pure_pursuit']
            axs[1, j].plot(xv, [r['min_ok'] for r in selp], ls_, color='#e08a00', marker='s',
                           label=f'pure_pursuit pull={pull}' if j == 0 else None)
        axs[0, j].set_title(name); axs[1, j].set_xlabel(name)
        axs[0, j].axhline(0, color='k', lw=0.5)
    axs[0, 0].set_ylabel('front-axle e median (cm, +=line left)')
    axs[1, 0].set_ylabel('min_ok (%)')
    axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'sensitivity.png'), dpi=110)


if __name__ == '__main__':
    san = dict(turn_circle=test_turn_circle(), straight=test_straight(), circle=test_circle(), pull=test_pull())
    with open(os.path.join(OUT, 'sanity.json'), 'w') as f:
        json.dump(san, f, indent=1, ensure_ascii=False)
    print(json.dumps(san, indent=1))
    rows = sensitivity()
    with open(os.path.join(OUT, 'sensitivity.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['mode'][:4]} pull={r['pull']:.2f} {r['param']:9s}={r['value']:<5} min_ok={r['min_ok']:5.1f} "
              f"btw={r['between_front']:5.1f} L={r['left_med_cm']:6.2f} R={r['right_med_cm']:6.2f} "
              f"S={r['straight_med_cm']:6.2f} max={r['front_max_abs_cm']:5.1f} sat={r['sat']:4.1f} "
              f"osc={r['osc_per_s']:4.1f} oscH={r['osc_hyst']:4.1f} stop={r['stopped']:.0f}")
    plot(rows)
