"""TT-02 쏠림(외란) 가설 비교 (10-20). lane_sim.py 는 바꾸지 않고 상속해서 씀. 상대 비교용, 절대값 아님.

bag 1511/1451: 커브 좌/우 모두 '선이 차 오른쪽'(e < 0) 2~4 cm, 직선은 ~0.
bag 값은 카메라를 거쳐 계산됨: 인식한 2차식을 앞축(x = -axle_behind, BEV 원점 기준)까지 연장한 e2.
그래서 sim 에서도 같은 '인식 좌표 e2'를 계산해 맞추고(1차), 실제 바퀴 기준 참 e 도 같이 보고한다.

가설: steer_pull / cam_lat_bias / cam_yaw_bias / 좌우 조향 배율 비대칭(1561 중앙 µs 표) /
      BEV 원점(범퍼 vs 앞축) / BEV 횡 배율 오차, 그리고 조합.

실행: python3 tools/sim/study_bias.py   (4코어 약 10분) -> tools/sim/results/bias/
"""
import json
import math
import os
import sys
from dataclasses import fields
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_sim as L  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'bias')
SEEDS = (0, 1, 2, 3)
FIT_TRACKS = ['corner_R1.0', 'corner_R0.75', 'scurve_R1.0']
EXTRA_TRACKS = {  # 민감도/검증용 [가정]
    'corner_R1.5': [('S', 2.0), ('L', 1.5, 90), ('S', 1.5), ('R', 1.5, 90), ('S', 2.0)],
    'corner_R1.25': [('S', 2.0), ('L', 1.25, 90), ('S', 1.5), ('R', 1.25, 90), ('S', 2.0)],
    'scurve_R1.25': [('S', 2.0), ('L', 1.25, 90), ('R', 1.25, 90), ('S', 1.0), ('R', 1.25, 90), ('L', 1.25, 90),
                     ('S', 2.0)],
}
# R<=1.0 은 BEV 폭 ±0.6 m 때문에 4번째 점이 들락날락 (2차<->1차 맞춤 전환) -> 검증은 R1.25 + view_y 0.6/0.8
VAL_TRACKS = ['corner_R1.25', 'scurve_R1.25']
VAL_CASES = ['none', 'table c0=1561', 'gain L1.2/R0.8', 'gain L1.3/R0.7', 'rgain 0.8', 'lat -5cm', 'lat -3cm',
             'lat +5cm', 'lat +8cm', 'yaw -1deg', 'yaw -4deg', 'pull +0.02', 'pull +0.04', 'yaw +5.6deg + lat +4.9cm',
             'none @origin=axle', 'table c0=1561 @origin=axle', 'gain L1.2/R0.8 @origin=axle',
             'lat +5cm @origin=axle', 'table c0=1561 + lat +5cm', 'none @v0.5', 'table c0=1561 @v0.5']
ALL_TRACKS = FIT_TRACKS + ['straight', 'corner_R1.5']
ENTRY_M = 0.3   # 커브 구간에 진입/탈출 0.3 m 포함 [가정] (bag 구간 나눔 방식 모름)

# [bag 추정] 인식 좌표 e2, cm
BAG = {'1511': dict(left=-1.9, right=-2.1, left_p10=-8.5, right_p10=-8.5, left_sat=21.0, right_sat=1.2),
       '1451': dict(left=-3.0, right=-3.9, left_p10=-12.8, right_p10=-12.8, left_sat=18.0, right_sat=7.0)}
TGT_CM = -2.0      # [bag 추정] 1511 (좌+우)/2
TGT_STRAIGHT = 0.0  # [bag 추정] 1511 직선 횡 +0.5 cm, 방향 +0.4 deg, 조향 평균 -1 µs

# ---- µs 표 -> 좌우 배율 + 쏠림 [가정] ----
# 표 [설정 1511]: -0.33 rad -> 1345, 0 -> 1561, +0.33 -> 1840 µs.
# 실제 바퀴각이 µs 에 선형이고 좌우 기울기가 같다고 가정: 750 µs/rad (= 495 µs / 0.66 rad). 실제 직진 µs = c0.
SLOPE = (1840 - 1345) / 0.66
LG = (1840 - 1561) / 0.33 / SLOPE      # 1.127
RG = (1561 - 1345) / 0.33 / SLOPE      # 0.873


def table_case(c0):
    return dict(left_gain=LG, right_gain=RG, steer_pull=(1561 - c0) / SLOPE)


PARAM_NAMES = {f.name for f in fields(L.Params)}


class SimX(L.Sim):
    """lane_sim.Sim + (1) 인식 시점마다 bag 식 e2 기록 (2) BEV 원점 위치 (3) BEV 횡 배율.

    origin_ahead: 실제 BEV 원점이 앞축보다 앞쪽에 있는 거리 (lane_sim 은 범퍼 = 0.06 고정).
    제어기와 bag 분석은 계속 axle_behind(0.06 [설정])를 쓴다 -> 원점이 앞축이면 6 cm 어긋남.
    """

    def __init__(self, track, p, origin_ahead=L.AXLE_BEHIND_BUMPER, lat_scale=1.0):
        super().__init__(track, p)
        self.origin_ahead = origin_ahead
        self.lat_scale = lat_scale
        self.cap = []   # (s, e2 인식, e 참 앞축)

    def perceive(self, x, y, th, near):
        # lane_sim.Sim.perceive 와 같음. 원점 위치, 횡 배율, e2 기록만 추가
        p = self.p
        off = L.WHEELBASE + self.origin_ahead
        bx, by = x + off * math.cos(th), y + off * math.sin(th)
        lc = L.line_in_car(self.pts, bx, by, th + p.cam_yaw_bias)
        win_h = 1.5 / L.N_WIN
        xs, ys = [], []
        for i in range(L.N_WIN):
            xc = (i + 0.5) * win_h
            if xc < L.VIEW_X[0] or xc > L.VIEW_X[1]:
                continue
            yy = L.lateral_at(lc, xc, near, win=600)
            if math.isnan(yy) or abs(yy) > getattr(p, 'view_y', L.VIEW_Y):
                continue
            xs.append(xc)
            ys.append(self.lat_scale * yy + p.cam_lat_bias + self.rng.normal(0, p.noise_m))
        lc_true = L.line_in_car(self.pts, x, y, th)
        e_true = L.lateral_at(lc_true, L.WHEELBASE, near)
        if len(xs) < 3:
            self.cap.append((self.s[near], math.nan, e_true))
            return None
        coef = np.polyfit(xs, ys, 2) if len(xs) >= 4 else np.concatenate([[0.0], np.polyfit(xs, ys, 1)])
        # bag 식: 미리보기 점의 횡/접선/곡률로 앞축까지 연장 = 2차식을 x = -axle_behind 에서 평가 (테일러 정확)
        self.cap.append((self.s[near], float(np.polyval(coef, -p.axle_behind)), e_true))
        la = p.lookahead
        return dict(lateral=float(np.polyval(coef, la)),
                    heading=float(math.atan(2 * coef[0] * la + coef[1])),
                    curvature=float(2 * coef[0]), n=len(xs))


def segments_of(tr):
    if isinstance(tr, str):
        return EXTRA_TRACKS.get(tr) or L.TRACKS[tr]
    return list(tr)


def curve_labels(sim, s_arr):
    """s -> ('left'|'right'|'straight', 'entry'|'exit'|'body'). 커브 구간을 앞뒤 ENTRY_M 넓힘."""
    lab, s = sim.lab, sim.s
    change = np.where(lab[1:] != lab[:-1])[0] + 1
    bounds = np.concatenate([[0], change, [len(lab)]])
    out = np.array(['straight'] * len(s_arr), dtype=object)
    ph = np.array(['body'] * len(s_arr), dtype=object)
    for a, b in zip(bounds[:-1], bounds[1:]):
        if lab[a] not in ('left', 'right'):
            continue
        s0, s1 = s[a], s[b - 1]
        m = (s_arr >= s0 - ENTRY_M) & (s_arr <= s1 + ENTRY_M)
        out[m] = lab[a]
        ph[m & (s_arr < s0 + ENTRY_M)] = 'entry'
        ph[m & (s_arr > s1 - ENTRY_M)] = 'exit'
    return out, ph


def split_kw(kw):
    pk = {k: v for k, v in kw.items() if k in PARAM_NAMES}
    xk = {k: v for k, v in kw.items() if k not in PARAM_NAMES}
    return pk, xk


def one(job):
    tr, kw, seed = job
    pk, xk = split_kw(kw)
    sim = SimX(segments_of(tr), L.Params(seed=seed, **pk), **xk)
    r = sim.run()
    o = dict(stopped=float(r.stopped))
    # 인식 시점 기록 (bag 비교용 e2 + 참 e)
    cap = np.array(sim.cap, dtype=float)
    cap = cap[cap[:, 0] >= 1.0]
    lab, ph = curve_labels(sim, cap[:, 0])
    # 10 ms 기록 (포화)
    s = r.arr('s'); m = s >= 1.0
    sat = r.arr('sat')[m].astype(bool)
    lab_log, _ = curve_labels(sim, s[m])
    for name in ('straight', 'left', 'right'):
        sel = (lab == name)
        if sel.sum() == 0:
            continue
        for tag, col in (('p', 1), ('t', 2)):   # p = 인식(bag 식) e2, t = 참 e
            v = cap[sel, col] * 100
            v = v[~np.isnan(v)]
            if len(v) == 0:
                continue
            o[f'{tag}_{name}_med'] = float(np.median(v))
            o[f'{tag}_{name}_p10'] = float(np.percentile(v, 10))
            o[f'{tag}_{name}_p90'] = float(np.percentile(v, 90))
            o[f'{tag}_{name}_between'] = float(np.mean(np.abs(v) <= L.FRONT_INNER * 100) * 100)
            if name != 'straight':
                for q in ('entry', 'exit', 'body'):
                    vq = cap[sel & (ph == q), col] * 100
                    vq = vq[~np.isnan(vq)]
                    if len(vq):
                        o[f'{tag}_{name}_{q}'] = float(np.median(vq))
        sl = lab_log == name
        if sl.sum():
            o[f'{name}_sat'] = float(np.mean(sat[sl]) * 100)
    return o


def mean_dicts(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


def derived(m):
    m = dict(m)
    for tag in ('p', 't'):
        if f'{tag}_left_med' in m:
            m[f'{tag}_cm'] = (m[f'{tag}_left_med'] + m[f'{tag}_right_med']) / 2   # 좌우 공통 (방향 무관 쏠림)
            m[f'{tag}_dm'] = (m[f'{tag}_left_med'] - m[f'{tag}_right_med']) / 2   # 좌우 차 (안쪽 파고들기 등)
    return m


def score(m, m_straight):
    """작을수록 bag 1511 에 가까움 (인식 좌표 e2 기준).
    공통분(좌+우)/2 -> -2.0 cm, 직선 트랙 e2 -> 0, 포화 비대칭 부호(좌>우) 가중 작게, 멈춤 벌점.
    좌우 차(dm)는 sim 모델(지연, 속도, 반지름 [가정])에 크게 좌우돼 점수에서 뺌 -> 따로 보고."""
    s = ((m['p_cm'] - TGT_CM) / 0.5) ** 2
    s += ((m_straight.get('p_straight_med', 0.0) - TGT_STRAIGHT) / 0.5) ** 2
    s += ((m['left_sat'] - m['right_sat'] - 20.0) / 20.0) ** 2
    s += 25.0 * m.get('stopped', 0)
    return s


def build_cases():
    c = {'none': {}}
    for v in (-0.04, -0.02, 0.02, 0.04, 0.06):
        c[f'pull {v:+.2f}'] = dict(steer_pull=v)
    for v in (-0.05, -0.03, 0.02, 0.03, 0.05, 0.08):
        c[f'lat {v * 100:+.0f}cm'] = dict(cam_lat_bias=v)
    for v in (-6, -5.6, -4, -3, -2, -1, 1, 2, 3, 4, 5.6, 6):
        c[f'yaw {v:+g}deg'] = dict(cam_yaw_bias=math.radians(v))
    for ys in (5.6, -5.6):
        for ls in (0.049, -0.049):
            c[f'yaw {ys:+g}deg + lat {ls * 100:+.1f}cm'] = dict(cam_yaw_bias=math.radians(ys), cam_lat_bias=ls)
    for g in (0.8, 0.9, 1.1, 1.2):
        c[f'lgain {g:.1f}'] = dict(left_gain=g)
        c[f'rgain {g:.1f}'] = dict(right_gain=g)
    c['gain L1.2/R0.8'] = dict(left_gain=1.2, right_gain=0.8)
    c['gain L1.3/R0.7'] = dict(left_gain=1.3, right_gain=0.7)
    c['gain L0.8/R1.2'] = dict(left_gain=0.8, right_gain=1.2)
    for c0 in (1520, 1540, 1561, 1580, 1600):
        c[f'table c0={c0}'] = table_case(c0)
    for lb in (0.05, 0.08):
        c[f'table c0=1561 + lat {lb * 100:+.0f}cm'] = dict(cam_lat_bias=lb, **table_case(1561))
        c[f'gain L1.3/R0.7 + lat {lb * 100:+.0f}cm'] = dict(cam_lat_bias=lb, left_gain=1.3, right_gain=0.7)
    for sc in (0.85, 1.15):
        c[f'lat_scale {sc:.2f}'] = dict(lat_scale=sc)
    # BEV 원점이 실제로는 앞축 (제어기/bag 은 0.06 가정 유지)
    for n in ('none', 'table c0=1561', 'gain L1.3/R0.7', 'gain L1.2/R0.8', 'lat +5cm', 'yaw +5.6deg + lat +4.9cm'):
        c[f'{n} @origin=axle'] = dict(c[n], origin_ahead=0.0)
    # 모델 민감도 (dm 이 모델에 얼마나 좌우되나)
    for n in ('none', 'table c0=1561', 'gain L1.3/R0.7'):
        c[f'{n} @v0.5'] = dict(c[n], speed=0.5)
        c[f'{n} @delay0.12'] = dict(c[n], delay_s=0.12)
    return c


def run_all(cases, tracks=None):
    jobs, keys = [], []
    for name, kw in cases.items():
        for tr in (tracks or ALL_TRACKS):
            for sd in SEEDS:
                jobs.append((tr, kw, sd)); keys.append((name, tr))
    with Pool() as pool:
        outs = pool.map(one, jobs, chunksize=4)
    res = {}
    for (name, tr), o in zip(keys, outs):
        res.setdefault(name, {}).setdefault(tr, []).append(o)
    return {n: {t: derived(mean_dicts(v)) for t, v in d.items()} for n, d in res.items()}


def plot(cases, names, path, track='corner_R1.0', seed=0):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True)
    cols = ['#444444', '#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']
    sim0 = None
    for i, n in enumerate(names):
        pk, xk = split_kw(cases[n])
        sim = SimX(segments_of(track), L.Params(seed=seed, **pk), **xk)
        r = sim.run(); sim0 = sim
        cap = np.array(sim.cap)
        kw = dict(color=cols[i % len(cols)], lw=1.8 if i == 0 else 1.2, ls='--' if i == 0 else '-')
        ax[0].plot(cap[:, 0], cap[:, 1] * 100, label=n, **kw)
        ax[1].plot(cap[:, 0], cap[:, 2] * 100, **kw)
        ax[2].plot(r.arr('s'), r.arr('cmd'), **kw)
    lab = sim0.lab
    ch = np.where(lab[1:] != lab[:-1])[0] + 1
    b = np.concatenate([[0], ch, [len(lab) - 1]])
    for a, c in zip(b[:-1], b[1:]):
        if lab[a] in ('left', 'right'):
            for x in ax:
                x.axvspan(sim0.s[a], sim0.s[c], color='#e6e6f7' if lab[a] == 'left' else '#f7e6e6', zorder=0)
            ax[0].text((sim0.s[a] + sim0.s[c]) / 2, 8.5, 'L curve' if lab[a] == 'left' else 'R curve',
                       ha='center', fontsize=8, color='#555')
    for x in ax[:2]:
        x.axhline(0, color='k', lw=0.6)
        x.axhspan(-4.0, -2.0, color='#ffd27f', alpha=0.5, zorder=0)
        x.set_ylim(-14, 11)
    ax[0].set_ylabel('perceived e2 [cm]\n(bag metric)')
    ax[1].set_ylabel('true e front axle [cm]')
    ax[0].legend(fontsize=7.5, loc='lower left', ncol=2)
    ax[0].set_title(f'[sim] {track}, seed {seed}. + = line left of car. orange = bag curve median -2..-4 cm. '
                    'Relative comparison only', fontsize=9)
    ax[2].axhline(L.MAX_STEER, color='#999', lw=0.6, ls=':'); ax[2].axhline(-L.MAX_STEER, color='#999', lw=0.6, ls=':')
    ax[2].set_ylabel('steer cmd [rad]'); ax[2].set_xlabel('distance s [m]')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = build_cases()
    res = run_all(cases)
    table = {}
    for n in cases:
        pc = derived(mean_dicts([res[n][t] for t in FIT_TRACKS]))
        table[n] = dict(pooled=pc, straight=res[n]['straight'], score=score(pc, res[n]['straight']),
                        score_R15=score(res[n]['corner_R1.5'], res[n]['straight']), per_track=res[n])
    with open(os.path.join(OUT, 'sweep.json'), 'w') as f:
        json.dump(dict(cases={k: {kk: float(vv) for kk, vv in v.items()} for k, v in cases.items()},
                       table=table), f, ensure_ascii=False, indent=1)
    nan = float('nan')
    hdr = (f"{'case':40s} {'score':>6s} {'sR1.5':>6s} | perceived e2: {'cm':>5s} {'dm':>5s} {'L':>5s} {'R':>5s} "
           f"{'Lp10':>5s} {'Rp10':>5s} {'strT':>5s} | true e: {'cm':>5s} {'L':>5s} {'R':>5s} {'strT':>5s} | "
           f"{'Lsat':>5s} {'Rsat':>5s} | {'Lent':>5s} {'Lex':>5s} {'Rent':>5s} {'Rex':>5s} stop")
    lines = [hdr]
    for n, t in sorted(table.items(), key=lambda kv: kv[1]['score']):
        p, st = t['pooled'], t['straight']
        lines.append(
            f"{n:40s} {t['score']:6.1f} {t['score_R15']:6.1f} | {'':14s}{p['p_cm']:5.1f} {p['p_dm']:5.1f} "
            f"{p['p_left_med']:5.1f} {p['p_right_med']:5.1f} {p['p_left_p10']:5.1f} {p['p_right_p10']:5.1f} "
            f"{st.get('p_straight_med', nan):5.1f} | {'':8s}{p['t_cm']:5.1f} {p['t_left_med']:5.1f} "
            f"{p['t_right_med']:5.1f} {st.get('t_straight_med', nan):5.1f} | {p['left_sat']:5.1f} {p['right_sat']:5.1f} | "
            f"{p.get('p_left_entry', nan):5.1f} {p.get('p_left_exit', nan):5.1f} {p.get('p_right_entry', nan):5.1f} "
            f"{p.get('p_right_exit', nan):5.1f} {p['stopped'] * 100:.0f}")
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'sweep_table.txt'), 'w') as f:
        f.write('[시뮬] 3트랙(corner_R1.0, corner_R0.75, scurve_R1.0) x 시드4 평균. cm, sat %. '
                'cm=(좌+우)/2, dm=(좌-우)/2, strT=straight 트랙 중앙값, sR1.5=corner_R1.5 단독 점수, '
                'Lent..Rex = 인식 e2 진입/탈출 중앙값\n' + txt + '\n')
    print(txt)
    best = sorted(table, key=lambda n: table[n]['score'])
    print('\nbest:', best[:8])
    sig = ['none', 'pull +0.04', 'lat +5cm', 'yaw -4deg', 'table c0=1561', 'gain L1.3/R0.7']
    plot(cases, sig, os.path.join(OUT, 'e_signatures_corner_R1.0.png'), 'corner_R1.0')
    plot(cases, sig, os.path.join(OUT, 'e_signatures_scurve_R1.0.png'), 'scurve_R1.0')
    pick = ['none'] + [n for n in best if '@' not in n][:3]
    plot(cases, pick, os.path.join(OUT, 'e_best_corner_R1.0.png'), 'corner_R1.0')
    plot(cases, ['none', 'yaw +5.6deg + lat +4.9cm', 'yaw -5.6deg + lat -4.9cm', 'yaw +5.6deg + lat -4.9cm',
                 'none @origin=axle'], os.path.join(OUT, 'e_bev_error_corner_R1.0.png'), 'corner_R1.0')


def validate():
    """상위 후보를 R1.25 트랙 + view_y 0.6 / 0.8 에서 다시 (BEV 폭 인공물 확인)."""
    allc = build_cases()
    cases = {}
    for vy in (0.6, 0.8):
        for n in VAL_CASES:
            cases[f'{n} | vy{vy}'] = dict(allc[n], view_y=vy)
    res = run_all(cases, VAL_TRACKS + ['straight'])
    nan = float('nan')
    lines = [f"{'case':48s} {'score':>6s} | perceived e2: {'cm':>5s} {'dm':>5s} {'L':>5s} {'R':>5s} {'Lp10':>5s} "
             f"{'Rp10':>5s} {'strT':>5s} | true e: {'cm':>5s} {'L':>5s} {'R':>5s} {'strT':>5s} | {'Lsat':>5s} {'Rsat':>5s}"]
    rows = []
    for n in cases:
        pc = derived(mean_dicts([res[n][t] for t in VAL_TRACKS]))
        st = res[n]['straight']
        rows.append((score(pc, st), n, pc, st))
    out = {}
    for sc, n, p, st in sorted(rows, key=lambda r: r[0]):
        out[n] = dict(score=sc, pooled=p, straight=st)
        lines.append(f"{n:48s} {sc:6.1f} | {'':14s}{p['p_cm']:5.1f} {p['p_dm']:5.1f} {p['p_left_med']:5.1f} "
                     f"{p['p_right_med']:5.1f} {p['p_left_p10']:5.1f} {p['p_right_p10']:5.1f} "
                     f"{st.get('p_straight_med', nan):5.1f} | {'':8s}{p['t_cm']:5.1f} {p['t_left_med']:5.1f} "
                     f"{p['t_right_med']:5.1f} {st.get('t_straight_med', nan):5.1f} | {p['left_sat']:5.1f} "
                     f"{p['right_sat']:5.1f}")
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'validate_R1.25.txt'), 'w') as f:
        f.write('[시뮬] 검증: corner_R1.25 + scurve_R1.25 x 시드4 평균, view_y 0.6/0.8 [가정]. 열 의미는 sweep_table.txt 와 같음\n'
                + txt + '\n')
    with open(os.path.join(OUT, 'validate.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(txt)
    plot(allc, ['none', 'table c0=1561', 'gain L1.2/R0.8', 'lat +5cm', 'table c0=1561 @origin=axle'],
         os.path.join(OUT, 'e_best_corner_R1.25.png'), 'corner_R1.25')


if __name__ == '__main__':
    if 'validate' in sys.argv[1:]:
        validate()
    else:
        main()
