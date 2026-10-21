"""제어 변형 비교 (10-20). lane_sim.py는 고치지 않고 가져다 씀. 결과는 상대 비교용.

python3 tools/sim/study_ctrl.py  -> tools/sim/results/ctrl/{runs.csv, agg.json, *.png}

변형: baseline stanley / pure pursuit / 적분(ki) / head_blend / 조합.
외란: none / steer_pull +0.05 rad (바퀴가 왼쪽으로 쏠림) / cam_lat_bias +0.03 m (카메라가 선을 왼쪽에 봄).
흔들림 지표를 osc_per_s(명령 방향 전환 횟수, 잡음에도 5/s 나옴) 말고 3개 더 냄:
  - straight_std_cm: 직선 구간(전환부 제외) e_front 표준편차
  - osc_amp_per_s: 조향 명령이 0.03 rad 넘게 되돌아갈 때만 센 전환 횟수 (잡음 무시)
  - dom_hz / dom_amp_cm: 직선 구간 e_front 스펙트럼 최대 주파수와 그 진폭 (0.3~5 Hz)
계단 응답: 직선에서 선을 5 cm 옆으로 옮긴 채 출발 -> 넘침(overshoot)과 ±1 cm 안착 거리.
"""
import csv
import json
import math
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_sim as ls  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'ctrl')
TRACK_SEGS = dict(ls.TRACKS)
# 10-20 검증 요청: R<=1.0은 BEV 폭 ±0.6 m 끝에서 4번째 점이 들락날락해 2차<->1차 맞춤이 바뀌는 효과가 큼.
# R1.25 트랙과 view_y 0.8에서도 순위가 유지될 때만 '튼튼함'
TRACK_SEGS['corner_R1.25'] = [('S', 2.0), ('L', 1.25, 90), ('S', 1.5), ('R', 1.25, 90), ('S', 2.0)]
TRACKS = ['corner_R1.0', 'corner_R0.75', 'corner_R1.25', 'scurve_R1.0', 'straight']
CONDS = {'v06': {}, 'v08': {'view_y': 0.8}}
SEEDS = [0, 1, 2, 3, 4]
DIST = {'none': {}, 'pull': {'steer_pull': 0.05}, 'cam': {'cam_lat_bias': 0.03},
        # 10-20 bias 분석: 1511 주행에 가장 잘 맞는 외란 = 조향 µs 표 좌우 이득 비대칭 (중심 1561 µs 기준) [시뮬 맞춤]
        'asym': {'left_gain': 1.127, 'right_gain': 0.873},
        'asym_cam05': {'left_gain': 1.127, 'right_gain': 0.873, 'cam_lat_bias': 0.05},
        'asym_strong': {'left_gain': 1.3, 'right_gain': 0.7}}
# 적분이 수렴한 뒤를 보려고 corner_R1.0을 3번 이어 붙이고 마지막 1번만 평가 (실제 차는 여러 바퀴 돎)
WARM_ONE = ls.TRACKS['corner_R1.0']
WARM = WARM_ONE * 3
WARM_SKIP = sum(s[1] if s[0] == 'S' else s[1] * math.radians(s[2]) for s in WARM_ONE) * 2


class StudySim(ls.Sim):
    """lane_sim.Sim + (1) 오래된 인식값으로는 적분 안 함, 선 놓침이 길면 적분 리셋 (2) 계단 응답용 선 이동.

    차 코드에 넣을 때: lane_hold_s 동안 같은 메시지를 재사용하는 구간엔 적분을 멈추고, 놓침이 이어지거나
    own_line이 바뀌면(차선 변경) i_term = 0. 시뮬은 차선 변경이 없고 놓치면 바로 멈추므로 여기선 거의 동작 안 함.
    """
    STALE_FREEZE = 2   # 같은 인식값으로 이 횟수 넘게 제어하면 적분 멈춤 (~0.07 s)
    STALE_RESET = 6    # 넘으면 적분 0 (~0.2 s)

    def __init__(self, track, p, shift_y=0.0, comp=None):
        super().__init__(track, p)
        self.comp = comp   # (왼쪽 이득 추정, 오른쪽 이득 추정): 명령을 그 역수로 나눠 비대칭 보정
        if shift_y:
            self.pts = self.pts + np.array([0.0, shift_y])
        self._last_lane, self._stale = None, 0
        self.i_resets = 0

    def steer_cmd(self, lane):
        out = self._steer_cmd(lane)
        if self.comp:
            out = out / (self.comp[0] if out > 0 else self.comp[1])
        return out

    def _steer_cmd(self, lane):
        if lane is self._last_lane:
            self._stale += 1
        else:
            self._last_lane, self._stale = lane, 0
        if self.p.ki and self._stale > self.STALE_RESET and self.i_term:
            self.i_term = 0.0
            self.i_resets += 1
        if self.p.ki and self._stale > self.STALE_FREEZE:
            ki, self.p.ki = self.p.ki, 1e-12   # 적분 증가 사실상 0, 출력 경로는 유지
            out = super().steer_cmd(lane)
            self.p.ki = ki
            return out
        return super().steer_cmd(lane)


def extra_metrics(res, skip_s=1.0):
    s = res.arr('s')
    m = s >= skip_s
    t, ef, cmd = res.arr('t')[m], res.arr('e_front')[m], res.arr('cmd')[m]
    seg = np.array([r['seg'] for r in res.log])[m]
    phase = ls.seg_phase(s[m], seg, res.sim.s, res.sim.lab)
    st = (phase == 'straight') & ~np.isnan(ef)
    out = {}
    v = ef[st]
    out['straight_std_cm'] = float(np.std(v) * 100) if len(v) > 5 else math.nan
    # 큰 되돌림만 센 전환 (히스테리시스 0.03 rad)
    flips, hi, lo, dirn = 0, -1e9, 1e9, 0
    for c in cmd:
        hi, lo = max(hi, c), min(lo, c)
        if dirn != -1 and hi - c > 0.03:      # 최고점에서 0.03 넘게 내려옴 -> 하강 시작
            flips += dirn == 1
            dirn, lo = -1, c
        elif dirn != 1 and c - lo > 0.03:     # 최저점에서 0.03 넘게 올라옴 -> 상승 시작
            flips += dirn == -1
            dirn, hi = 1, c
    out['osc_amp_per_s'] = flips / max(t[-1] - t[0], 1e-3) if len(t) > 1 else 0.0
    # 직선 구간 중 가장 긴 연속 구간의 스펙트럼
    idx = np.where(st)[0]
    best = None
    if len(idx):
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        best = max(runs, key=len)
    if best is not None and len(best) >= 128:
        x = ef[best] - np.mean(ef[best])
        x = x * np.hanning(len(x))
        f = np.fft.rfftfreq(len(x), 0.01)
        a = np.abs(np.fft.rfft(x)) * 2 / (np.sum(np.hanning(len(best))))
        band = (f >= 0.3) & (f <= 5.0)
        k = np.argmax(a[band])
        out['dom_hz'] = float(f[band][k])
        out['dom_amp_cm'] = float(a[band][k] * 100)
    else:
        out['dom_hz'] = out['dom_amp_cm'] = math.nan
    return out


def job(args):
    try:
        return _job(args)
    except ValueError:   # 출발 직후 선을 놓쳐 멈춤 -> 평가 구간 비어 있음
        name, kw, track, dist, seed, cond = args
        return dict(variant=name, track=track, dist=dist, seed=seed, cond=cond, finished=False, stopped=True)


def _params(kw, extra):
    kw = dict(kw)
    comp = kw.pop('comp', None)
    return ls.Params(**{**kw, **extra}), comp


def _job(args):
    name, kw, track, dist, seed, cond = args
    p, comp = _params(kw, {**DIST[dist], **CONDS[cond], 'seed': seed})
    if track == 'warm':
        sim = StudySim(WARM, p, comp=comp)
        res = sim.run()
        mt = res.metrics(skip_s=WARM_SKIP)
        mt.update(extra_metrics(res, skip_s=WARM_SKIP))
    else:
        sim = StudySim(TRACK_SEGS[track], p, comp=comp)
        res = sim.run()
        mt = res.metrics()
        mt.update(extra_metrics(res))
    mt['i_end'] = float(sim.i_term)
    mt['i_resets'] = sim.i_resets
    mt['lin_fit_pct'] = float(np.mean(res.arr('npts') == 3) * 100)   # 1차 맞춤(곡률 0) 비율
    return dict(variant=name, track=track, dist=dist, seed=seed, cond=cond, **mt)


def step_job(args):
    name, kw, seed, shift = args
    p, comp = _params(kw, {'seed': seed})
    res = StudySim('straight', p, shift_y=shift, comp=comp).run()
    s, ef = res.arr('s'), res.arr('e_front')
    if len(ef) == 0 or np.all(np.isnan(ef)):
        return dict(variant=name, seed=seed, overshoot_cm=math.nan, settle_m=math.nan, tail_std_cm=math.nan,
                    finished=False)
    # e_front는 처음 +shift, 0을 향해 감. 넘침 = 반대 부호 최대
    over = float(max(0.0, -np.nanmin(ef * np.sign(shift))) * 100)
    out = np.where(np.abs(ef) > 0.01)[0]
    settle = float(s[out[-1]]) if len(out) else 0.0
    # 넘침 후 흔들림 감쇠: 2 m 이후 std
    tail = ef[s > 3.0]
    return dict(variant=name, seed=seed, overshoot_cm=over, settle_m=settle,
                tail_std_cm=float(np.nanstd(tail) * 100), finished=not res.stopped)


BASE = dict()   # lane_sim Params 기본값 = 10-20 1511 실행값 (k_lat 2.0, k_head 0.3, k_ff 0.30, at_axle, axle 0.06)
VARIANTS = {
    'a_base': {},
    'b_pp': dict(mode='pure_pursuit', steer_gain=1.0),
    'c_ki0.1': dict(ki=0.1), 'c_ki0.3': dict(ki=0.3), 'c_ki0.6': dict(ki=0.6), 'c_ki1.0': dict(ki=1.0),
    'd_hb0.3': dict(head_blend=0.3), 'd_hb0.5': dict(head_blend=0.5), 'd_hb1.0': dict(head_blend=1.0),
    'd_hb1.0_klat1.0': dict(head_blend=1.0, k_lat=1.0),
    'd_hb1.0_khead0.0': dict(head_blend=1.0, k_head=0.0),
    'd_hb1.0_khead1.0': dict(head_blend=1.0, k_head=1.0),
    'f_khead0.0': dict(k_head=0.0), 'f_khead0.15': dict(k_head=0.15),
}
STEP_VARIANTS = {k: VARIANTS[k] for k in VARIANTS if k.startswith(('a_', 'b_', 'd_', 'f_'))}


def agg(rows, keys):
    g = {}
    for r in rows:
        g.setdefault((r['variant'], r['track'], r['dist'], r['cond']), []).append(r)
    out = {}
    for k, rs in g.items():
        d = {}
        for key in keys:
            vals = [r.get(key, math.nan) for r in rs]
            vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
            d[key] = float(np.mean(vals)) if vals else math.nan
        d['finished'] = float(np.mean([r['finished'] for r in rs]) * 100)
        out['|'.join(k)] = d
    return out


KEYS = ['between_front', 'min_ok', 'centre_mean_abs_cm', 'front_max_abs_cm', 'sat', 'osc_per_s', 'neighbour_risk',
        'straight_med_cm', 'straight_p10_cm', 'straight_p90_cm', 'left_med_cm', 'left_p10_cm', 'left_p90_cm',
        'right_med_cm', 'right_p10_cm', 'right_p90_cm', 'trans_med_cm', 'trans_p10_cm', 'trans_p90_cm',
        'straight_std_cm', 'osc_amp_per_s', 'dom_hz', 'dom_amp_cm', 'i_end', 'lin_fit_pct']


def plots(variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    C = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6})

    # 1) 쏠림(pull +0.05) corner_R1.0 x3: base vs ki0.3/ki1.0 vs pp — 마지막 바퀴 e_front
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    for ax, dist in zip(axes, ['asym', 'pull', 'cam']):
        for c, name in zip(C, ['a_base', 'c_ki0.6', 'g_comp', 'f_khead0.0']):
            p, comp = _params(variants[name], {**DIST[dist], 'seed': 0})
            r = StudySim(WARM, p, comp=comp).run()
            s, ef = r.arr('s'), r.arr('e_front')
            ax.plot(s, ef * 100, color=c, lw=1.4, label=name)
        for y in (ls.FRONT_INNER * 100, -ls.FRONT_INNER * 100):
            ax.axhline(y, color='#8a8984', lw=0.8, ls='--')
        ax.axhline(0, color='#52514e', lw=0.8)
        ax.set_ylabel('e_front [cm] (+ = 선이 왼쪽)' if False else 'e_front [cm]')
        ax.set_title({'asym': 'steering gain asymmetry L1.127/R0.873 (corner_R1.0 x3, seed 0)',
                      'pull': 'steer_pull +0.05 rad (same)',
                      'cam': 'cam_lat_bias +0.03 m (same) - integral cannot see it'}[dist], loc='left')
        ax.legend(ncol=4, frameon=False, loc='lower right')
    axes[-1].set_xlabel('s along track [m]  (dashed = front-wheel inner faces ±7.4 cm; e<0 = car left of line)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pull_vs_cam_integral.png'), dpi=130)
    plt.close(fig)

    # 2) corner_R1.25 외란 없음: head_blend / k_head
    fig, ax = plt.subplots(figsize=(9, 4))
    for c, name in zip(C, ['a_base', 'd_hb1.0', 'f_khead0.0', 'e_kh0_hb0.3']):
        p, comp = _params(variants[name], {'seed': 0, 'view_y': 0.8})
        r = StudySim(TRACK_SEGS['corner_R1.25'], p, comp=comp).run()
        ax.plot(r.arr('s'), r.arr('e_front') * 100, color=c, lw=1.4, label=name + (' (lost line)' if r.stopped else ''))
    for y in (ls.FRONT_INNER * 100, -ls.FRONT_INNER * 100):
        ax.axhline(y, color='#8a8984', lw=0.8, ls='--')
    ax.axhline(0, color='#52514e', lw=0.8)
    ax.axvspan(2.0, 2.0 + 1.25 * math.pi / 2, color='#f1f0ec', zorder=0)
    ax.axvspan(3.5 + 1.25 * math.pi / 2, 3.5 + 1.25 * math.pi, color='#f1f0ec', zorder=0)
    ax.set_ylim(-30, 30)
    ax.set_xlabel('s [m]  (shaded = left then right R1.25 curve; dashed = front-wheel inner faces)')
    ax.set_ylabel('e_front [cm]')
    ax.set_title('corner_R1.25, no disturbance, view_y 0.8, seed 0', loc='left')
    ax.legend(frameon=False, ncol=2, loc='lower left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'head_blend_khead_curve.png'), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    allv = {**VARIANTS, **COMBOS}   # COMBOS: 1차 결과(최선 ki, 최선 blend, k_head 0) 보고 정함
    jobs = [(n, kw, tr, d, sd, c) for n, kw in allv.items() for tr in TRACKS + ['warm']
            for d in DIST for sd in SEEDS for c in CONDS]
    steps = [(n, kw, sd, 0.05) for n, kw in {**STEP_VARIANTS, **{k: v for k, v in COMBOS.items()}}.items()
             for sd in SEEDS]
    # 지연을 더 크게 (실제 지연 미측정) 해서 head_blend 1.0 흔들림 민감도
    for dl in (0.12, 0.16):
        for n in ('a_base', 'd_hb0.5', 'd_hb1.0', 'd_hb1.0_khead1.0', 'd_hb1.0_klat1.0', 'f_khead0.0',
                  'e_kh0_hb0.3'):
            steps += [(f'{n}@delay{dl}', {**allv[n], 'delay_s': dl}, sd, 0.05) for sd in SEEDS]
            jobs += [(f'{n}@delay{dl}', {**allv[n], 'delay_s': dl}, tr, 'none', sd, 'v06')
                     for tr in TRACKS for sd in SEEDS]
    with Pool() as pool:
        rows = pool.map(job, jobs, chunksize=4)
        srows = pool.map(step_job, steps, chunksize=4)
    with open(os.path.join(OUT, 'runs.csv'), 'w', newline='') as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    sg = {}
    for r in srows:
        sg.setdefault(r['variant'], []).append(r)
    step_agg = {k: {m: float(np.nanmean([r[m] for r in v])) for m in ('overshoot_cm', 'settle_m', 'tail_std_cm')}
                for k, v in sg.items()}
    for k, v in sg.items():
        step_agg[k]['finished'] = float(np.mean([r['finished'] for r in v]) * 100)
    with open(os.path.join(OUT, 'agg.json'), 'w') as f:
        json.dump(dict(agg=agg(rows, KEYS), step=step_agg), f, indent=1, ensure_ascii=False)
    plots(allv)
    print('rows', len(rows), 'steps', len(srows))


COMBOS = {
    'e_ki0.6_hb0.3': dict(ki=0.6, head_blend=0.3),
    'e_kh0_ki0.6': dict(k_head=0.0, ki=0.6),
    'e_kh0_hb0.3': dict(k_head=0.0, head_blend=0.3),
    'e_kh0_hb0.3_ki0.6': dict(k_head=0.0, head_blend=0.3, ki=0.6),
    'e_kh0.15_hb0.3_ki0.6': dict(k_head=0.15, head_blend=0.3, ki=0.6),
    'g_comp': dict(comp=(1.127, 0.873)),          # 명령 이득 보정 (1511 맞춤값을 그대로 안다고 가정)
    'g_comp_kh0': dict(comp=(1.127, 0.873), k_head=0.0),
    'g_comp_kh0.15': dict(comp=(1.127, 0.873), k_head=0.15),
}

if __name__ == '__main__' and '--report' not in sys.argv:
    main()


# ---- 표 만들기: python3 tools/sim/study_ctrl.py --report  (agg.json -> tables.txt) ----
CURVE_TRACKS = ['corner_R1.0', 'corner_R0.75', 'corner_R1.25', 'scurve_R1.0', 'warm']


def _mean(A, v, tracks, dists, conds, key):
    vals = [A[f'{v}|{t}|{d}|{c}'].get(key, math.nan) for t in tracks for d in dists for c in conds
            if f'{v}|{t}|{d}|{c}' in A]
    vals = [x for x in vals if not math.isnan(x)]
    return float(np.mean(vals)) if vals else math.nan


def report():
    a = json.load(open(os.path.join(OUT, 'agg.json')))
    A, S = a['agg'], a['step']
    vs = [v for v in list(VARIANTS) + list(COMBOS)]
    L = []
    dists = list(DIST)
    hdr = f"{'variant':24s} {'min_ok':>6s} {'betw':>6s} {'c_abs':>6s} {'osc/s':>6s} {'sat':>5s} {'fin%':>5s} | " \
          f"{'R1.25 min/betw/c':>18s} | {'v08 min/betw/c':>18s}"
    def eff(v, tracks, ds, cs, key):
        """완주 못 한 시드는 0으로 치는 값 (min_ok, between_front)."""
        vals = []
        for t in tracks:
            for d in ds:
                for c in cs:
                    x = A.get(f'{v}|{t}|{d}|{c}')
                    if x and not math.isnan(x.get(key, math.nan)):
                        vals.append(x[key] * x['finished'] / 100)
        return float(np.mean(vals)) if vals else math.nan

    MAIN = (['corner_R1.25'], ['none', 'asym'], ['v08'])
    L.append('T1 주 비교: corner_R1.25, view_y 0.8, 외란 none+asym(L1.127/R0.873), 시드 5. min_ok/betw는 선 놓친 시드를 0으로 침')
    L.append('    튼튼함 열: R1.25@v06 | 곡선 4종(R1.0,R1.25,S자,R1.0x3)@v06+v08 none+asym | 스트레스 asym_cam05+asym_strong (R1.25,v08) '
             '| R0.75 완주% (조향 한계)')
    L.append(f"{'variant':22s} {'min_ok':>6s} {'betw':>6s} {'c_abs':>5s} {'osc/s':>5s} {'sat':>5s} | {'R125v06':>11s} | "
             f"{'curves4':>11s} | {'stress':>11s} | R0.75fin")
    CUR4 = ['corner_R1.0', 'corner_R1.25', 'scurve_R1.0', 'warm']
    rows = []
    for v in vs:
        m = (eff(v, *MAIN, 'min_ok'), eff(v, *MAIN, 'between_front'), _mean(A, v, *MAIN, 'centre_mean_abs_cm'),
             _mean(A, v, *MAIN, 'osc_per_s'), _mean(A, v, *MAIN, 'sat'))
        rob = [(eff(v, *sel, 'min_ok'), eff(v, *sel, 'between_front')) for sel in
               ((['corner_R1.25'], ['none', 'asym'], ['v06']), (CUR4, ['none', 'asym'], list(CONDS)),
                (['corner_R1.25'], ['asym_cam05', 'asym_strong'], ['v08']))]
        f075 = _mean(A, v, ['corner_R0.75'], list(DIST), list(CONDS), 'finished')
        rows.append((v, m, rob, f075))
    for v, m, rob, f075 in sorted(rows, key=lambda r: -(r[1][0] + r[1][1])):
        L.append(f"{v:22s} {m[0]:6.1f} {m[1]:6.1f} {m[2]:5.2f} {m[3]:5.2f} {m[4]:5.1f} | "
                 + ' | '.join(f'{a:5.1f}/{b:5.1f}' for a, b in rob) + f' | {f075:4.0f}')
    L.append('')
    L.append('T1b 외란별 min_ok/betw (곡선 4종, v06+v08, 놓침=0)')
    L.append(f"{'variant':22s} " + ' '.join(f'{d:>12s}' for d in DIST))
    for v in vs:
        L.append(f'{v:22s} ' + ' '.join(
            f"{eff(v, CUR4, [d], list(CONDS), 'min_ok'):5.1f}/{eff(v, CUR4, [d], list(CONDS), 'between_front'):5.1f} "
            for d in DIST))
    L.append('')
    L.append('T2 직선 트랙 e_front 중앙값 [cm] (음수 = 차가 선보다 왼쪽) / 직선 std [cm], v06')
    L.append(f"{'variant':24s} " + ' '.join(f'{d:>14s}' for d in dists) + '   i_end(pull) i_end(asym)')
    for v in vs:
        L.append(f'{v:24s} ' + ' '.join(
            f"{A[f'{v}|straight|{d}|v06']['straight_med_cm']:6.2f}/{A[f'{v}|straight|{d}|v06']['straight_std_cm']:5.2f}  "
            for d in dists) + f"  {A[f'{v}|straight|pull|v06']['i_end']:.3f}  {A[f'{v}|warm|asym|v08'].get('i_end', math.nan):.3f}")
    L.append('')
    L.append('T2b R1.0x3 마지막 바퀴(적분 수렴 후) 구간별 e_front 중앙값 [cm]: 직선 / 왼커브 / 오른커브 / 전환부 p10..p90, v08')
    for d in dists:
        L.append(f'  [{d}]')
        for v in vs:
            x = A.get(f'{v}|warm|{d}|v08')
            if not x or x.get('finished', 0) < 100:
                L.append(f'  {v:24s} (선 놓침 {100 - (x or {}).get("finished", 0):.0f}%)'); continue
            L.append(f"  {v:24s} {x['straight_med_cm']:6.1f} {x['left_med_cm']:6.1f} {x['right_med_cm']:6.1f}   "
                     f"{x['trans_p10_cm']:6.1f}..{x['trans_p90_cm']:5.1f}")
    L.append('')
    L.append('T3 corner_R1.25, view_y 0.8 구간별 e_front 중앙값 [p10..p90] cm: 외란 없음 | asym')
    for v in vs:
        out = []
        for c in ('none', 'asym'):
            x = A.get(f'{v}|corner_R1.25|{c}|v08')
            if not x or 'left_med_cm' not in x:
                out.append('     (n/a)'); continue
            out.append(f"L {x['left_med_cm']:5.1f}[{x['left_p10_cm']:5.1f}..{x['left_p90_cm']:5.1f}] "
                       f"R {x.get('right_med_cm', math.nan):5.1f}[{x.get('right_p10_cm', math.nan):5.1f}..{x.get('right_p90_cm', math.nan):5.1f}] "
                       f"T {x['trans_p10_cm']:5.1f}..{x['trans_p90_cm']:5.1f} fin{x['finished']:.0f}")
        L.append(f'{v:24s} ' + ' | '.join(out))
    L.append('')
    L.append('(T4 곡선 열은 v08, @delay 행은 v06)')
    L.append('T4 흔들림: 직선 트랙 osc/s(0.03 rad 되돌림) / 곡선 osc/s / 곡선 직선부 std cm / 주파수 Hz, 계단(선 5 cm 옆) 넘침 cm / ±1cm 안착 m')
    for v in list(S):
        base = v.split('@')[0]
        dl = v.split('@')[1] if '@' in v else None
        key_c = 'v08' if '@' not in v else 'v06'
        st = A.get(f'{v}|straight|none|{key_c}')
        st = A.get(f'{v}|straight|none|v06')
        osc_c = _mean(A, v, ['corner_R1.0', 'corner_R1.25', 'scurve_R1.0'], ['none'], [key_c], 'osc_per_s')
        std_c = _mean(A, v, ['corner_R1.0', 'corner_R1.25', 'scurve_R1.0'], ['none'], [key_c], 'straight_std_cm')
        hz = _mean(A, v, ['corner_R1.0', 'corner_R1.25', 'scurve_R1.0'], ['none'], [key_c], 'dom_hz')
        fin = _mean(A, v, ['corner_R1.0', 'corner_R1.25', 'scurve_R1.0'], ['none'], [key_c], 'finished')
        s = S[v]
        L.append(f"{v:30s} {st['osc_per_s'] if st else math.nan:5.2f} {osc_c:5.2f} {std_c:5.2f} {hz:4.2f}  "
                 f"step {s['overshoot_cm']:5.2f} {s['settle_m']:5.2f}  fin{fin:4.0f}")
    txt = '\n'.join(L)
    open(os.path.join(OUT, 'tables.txt'), 'w').write(txt + '\n')
    print(txt)


if __name__ == '__main__' and '--report' in sys.argv:
    report()
