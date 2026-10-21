"""TT-02 차선 추종 제어기 '처음부터' 재설계 비교 (10-20). lane_sim.py 는 고치지 않고 상속해서 씀. 상대 비교용 [시뮬].

목표: 선이 차 **중심** 아래 (|e_centre| <= 2 / 4 cm 시간 %), 최소 = 한쪽 바퀴라도 선 위(min_ok), 선 놓치면 안 됨(finished).
설계:  B0 지금(k_head 0.3) / B1 튜닝(k_head 0.15 + head_blend 0.3)
       C1 앞축 Stanley  delta = psi_fa + atan(k_e e_fa / v) + atan(L k)
       C2 지연 보상 (v, 마지막 delta 로 delay+반 프레임 동안 차 움직임 예측 -> 선 모델 이동)
       C3 명령 변화율 제한 / 1차 저역통과
       C4 LQR 꼴 상태 되먹임 (e_centre, psi) + 곡률 앞먹임, 속도 스케줄링 비교
       C5 pure pursuit 목표점(L_d = a + b v) + 축 오차 (hybrid)
곡률 앞먹임: 인식 곡률(2차식 2a, 실제의 약 2배) 그대로 / 경험 계수로 나눈 것(de-bias) 둘 다.
실행: python3 tools/sim/study_redesign.py [--quick]   (4코어 약 15분) -> tools/sim/results/redesign/
"""
import csv
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_sim as L  # noqa: E402
from lane_sim import WHEELBASE as WB, AXLE_BEHIND_BUMPER as AB, MAX_STEER  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'redesign')
os.makedirs(OUT, exist_ok=True)

R125 = [('S', 2.0), ('L', 1.25, 90), ('S', 1.5), ('R', 1.25, 90), ('S', 2.0)]
TRACKS = {'corner_R1.0': 'corner_R1.0', 'corner_R1.25': R125, 'scurve_R1.0': 'scurve_R1.0', 'corner_R0.75': 'corner_R0.75'}
VIEW_Y = (0.6, 0.8)
DISTS = {'none': {}, 'asym': dict(left_gain=1.127, right_gain=0.873), 'cam3cm': dict(cam_lat_bias=0.03)}
SEEDS = (0, 1, 2, 3)
SPEEDS = (0.5, 0.7, 1.0)
V_NOM = 0.7              # 설계가 가정하는 속도 (엔코더 없음) [가정]
DEBIAS = 2.0             # 인식 곡률 / 실제 곡률 경험 계수 [시뮬 측정, 아래 measure_debias()] -> 1.5~3.0 사이, 2.0 사용
LA = 0.35                # 인식 미리보기 x (범퍼 기준) [설정]
X_FA = -AB               # 앞축 x (범퍼 기준)
X_C = -(AB + WB / 2)     # 차 중심 x
X_RA = -(AB + WB)        # 뒷축 x


# ------------------------------------------------------------------ 모델 유틸
def lqr_gain(v, q_e, q_psi, r, dt=1 / 30.0):
    """상태 x=[e_c, psi] (선 기준: e_c 중심에서 선 횡위치(+좌), psi 선 방향-차 방향).
    x_dot = [[0,v],[0,0]] x + [-v d/L, -v/L] u + [v d k, v k],  d = L/2, u = 조향각. u_ff = L k 가 외란항을 지움.
    이산 Riccati 반복 (scipy 없음). 반환 K (u = -K x)."""
    d = WB / 2
    A = np.array([[0.0, v], [0.0, 0.0]])
    B = np.array([[-v * d / WB], [-v / WB]])
    Ad = np.eye(2) + A * dt
    Bd = B * dt + A @ B * dt * dt / 2
    Q = np.diag([q_e, q_psi])
    R = np.array([[r]])
    P = Q.copy()
    for _ in range(2000):
        K = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        Pn = Q + Ad.T @ P @ (Ad - Bd @ K)
        if np.max(np.abs(Pn - P)) < 1e-12:
            P = Pn
            break
        P = Pn
    return K[0]


def measure_debias():
    """잡음 없이 뒷축을 R1.25 원 위에 접선 정렬해 놓고 인식 곡률 / 실제 곡률. 시야에 따라 다름."""
    out = {}
    for R in (1.0, 1.25, 1.5, 2.0):
        for vy in VIEW_Y:
            s = L.Sim([('L', R, 360)], L.Params(noise_m=0.0, view_y=vy))
            la = s.perceive(0, 0, 0, 0)
            out[f'R{R}_vy{vy}'] = None if la is None else dict(n=la['n'], k_perc=la['curvature'], ratio=la['curvature'] * R)
    return out


# ------------------------------------------------------------------ 제어기
class Ctrl(L.Sim):
    """design dict 키:
    type: base | stanley | lqr | hybrid
    debias: 곡률 나누는 계수 (1.0 = 그대로)
    ff: 곡률 앞먹임 배율 (1.0 = atan(L k))
    predict: True -> C2 지연 보상
    rate: 명령 변화율 한계 rad/s (None 없음) ; lp: 저역통과 계수 0~1 (1 = 없음)
    v_assumed: 제어기가 가정하는 속도 ('true' 면 실제 속도 = 속도 추정이 있다고 가정)
    stanley: k_e, psi_src ('fa' 축에서의 선 방향 | 'la' 인식 그대로), e_src ('fa' 앞축 | 'near' 가장 가까운 창 x=0.285)
    lqr: q_e, q_psi, r
    hybrid: a, b (L_d = a + b v), k_e, e_src, k_psi (방향 항, 선택)
    base: Params 덮어쓰기 (k_head, head_blend ...)
    """

    def __init__(self, track, p, design):
        super().__init__(track, p)
        self.d = design
        self.v = p.speed if design.get('v_assumed', V_NOM) == 'true' else design.get('v_assumed', V_NOM)
        if design['type'] == 'lqr':
            self.K = lqr_gain(self.v, design['q_e'], design['q_psi'], design['r'], dt=1 / p.ctrl_hz)

    def run(self, t_max=None):
        self.prev_cmd = 0.0
        self.delta_est = 0.0
        self.lp_state = 0.0
        return super().run(t_max)

    # ---- 선 모델 (범퍼 좌표): y(x) = y0 + m (x-la) + 0.5 k (x-la)^2
    def _model(self, lane):
        k = lane['curvature'] / self.d.get('debias', 1.0)
        return lane['lateral'], math.tan(lane['heading']), k

    def _predict(self, y0, m, k):
        """C2: delay + 반 프레임 동안 (v 가정, 추정 바퀴각) 차 움직임만큼 선 모델을 옮긴다."""
        p = self.p
        T = self.d.get('pred_delay', 0.08) + 0.5 / p.cam_hz          # [가정] 지연 0.08
        v = self.v
        kap = math.tan(self.delta_est) / WB
        dth = v * kap * T
        if abs(kap) > 1e-6:
            px, py = math.sin(dth) / kap, (1 - math.cos(dth)) / kap
        else:
            px, py = v * T, 0.0
        xs = np.linspace(-0.45, 1.3, 12)
        ys = y0 + m * (xs - LA) + 0.5 * k * (xs - LA) ** 2
        c, s = math.cos(dth), math.sin(dth)
        xn = (xs - px) * c + (ys - py) * s
        yn = -(xs - px) * s + (ys - py) * c
        a2, a1, a0 = np.polyfit(xn, yn, 2)
        return float(a0 + a1 * LA + a2 * LA * LA), float(a1 + 2 * a2 * LA), float(2 * a2)

    @staticmethod
    def _eval(y0, m, k, x):
        dx = x - LA
        return y0 + m * dx + 0.5 * k * dx * dx, m + k * dx

    def steer_cmd(self, lane):
        d = self.d
        p = self.p
        dt = 1.0 / p.ctrl_hz
        # 서보 모델로 실제 바퀴각 추정 (C2 용) [가정 tau 0.06]
        self.delta_est += (self.prev_cmd - self.delta_est) * dt / 0.06
        if d['type'] == 'base':
            cmd = super().steer_cmd(lane)
        else:
            y0, m, k = self._model(lane)
            if d.get('predict'):
                y0, m, k = self._predict(y0, m, k)
            ff = d.get('ff', 1.0) * math.atan(WB * k)
            if d['type'] == 'stanley':
                if d.get('e_src', 'fa') == 'near':
                    e, _ = self._eval(y0, m, k, 0.285)
                else:
                    e, _ = self._eval(y0, m, k, X_FA)
                _, m_fa = self._eval(y0, m, k, X_FA)
                psi = math.atan(m_fa) if d.get('psi_src', 'fa') == 'fa' else math.atan(m)
                cmd = psi + math.atan(d['k_e'] * e / (self.v + 1e-3)) + ff
            elif d['type'] == 'lqr':
                e_c, m_c = self._eval(y0, m, k, X_C)
                x = np.array([e_c, math.atan(m_c)])
                cmd = float(-self.K @ x) + ff
            elif d['type'] == 'hybrid':
                Ld = d['a'] + d['b'] * self.v
                xt = X_RA + Ld                     # 목표점 x (범퍼 기준) — 선 위, 뒷축에서 L_d 앞 (근사)
                yt, _ = self._eval(y0, m, k, xt)
                alpha = math.atan2(yt, xt - X_RA)
                pp = math.atan2(2 * WB * math.sin(alpha), Ld)
                if d.get('e_src', 'fa') == 'near':
                    e, _ = self._eval(y0, m, k, 0.285)
                else:
                    e, _ = self._eval(y0, m, k, X_FA)
                cmd = (pp + math.atan(d['k_e'] * e / (self.v + 1e-3)) + d.get('ff', 0.0) * math.atan(WB * k)
                       + d.get('k_psi', 0.0) * math.atan(m))   # k_psi: 인식 방향 항 (현재 차 k_head 와 같은 역할, 숨은 앞먹임)
            else:
                raise ValueError(d['type'])
        # C3: 저역통과 / 변화율 제한
        lp = d.get('lp', 1.0)
        if lp < 1.0:
            self.lp_state += lp * (cmd - self.lp_state)
            cmd = self.lp_state
        rate = d.get('rate')
        if rate:
            cmd = self.prev_cmd + max(-rate * dt, min(rate * dt, cmd - self.prev_cmd))
        self.prev_cmd = max(-MAX_STEER, min(MAX_STEER, cmd))
        return cmd


# ------------------------------------------------------------------ 실행/지표
def run_one(design, track, view_y, dist, seed, speed):
    kw = dict(view_y=view_y, seed=seed, speed=speed, **DISTS[dist])
    if design['type'] == 'base':
        kw.update(design.get('params', {}))
    p = L.Params(**kw)
    r = Ctrl(TRACKS[track], p, design).run()
    m = r.metrics()
    row = dict(finished=bool(m['finished']))
    if not m['finished']:
        row.update(c2=0.0, c4=0.0, centre_mean=math.nan, centre_signed=math.nan, min_ok=0.0, between_front=0.0,
                   osc=math.nan, front_max=math.nan, sat=math.nan, trans_p90=math.nan)
        return row
    s = r.arr('s'); msk = s >= 1.0
    ec = r.arr('e_centre')[msk]; ec = ec[~np.isnan(ec)]
    row.update(c2=float(np.mean(np.abs(ec) <= 0.02) * 100), c4=float(np.mean(np.abs(ec) <= 0.04) * 100),
               centre_mean=float(np.mean(np.abs(ec)) * 100), centre_signed=float(np.mean(ec) * 100),
               min_ok=m['min_ok'], between_front=m['between_front'], osc=m['osc_per_s'],
               front_max=m['front_max_abs_cm'], sat=m['sat'],
               trans_p90=m.get('trans_p90_cm', math.nan) - m.get('trans_p10_cm', math.nan))
    return row


def job(args):
    name, design, track, view_y, dist, seed, speed = args
    row = dict(design=name, track=track, view_y=view_y, dist=dist, seed=seed, speed=speed)
    row.update(run_one(design, track, view_y, dist, seed, speed))
    return row


def grid(designs, tracks, view_ys, dists, seeds, speeds):
    return [(n, d, t, vy, di, se, sp) for (n, d) in designs.items()
            for t in tracks for vy in view_ys for di in dists for se in seeds for sp in speeds]


def agg(rows, key=lambda r: r['design']):
    g = {}
    for r in rows:
        g.setdefault(key(r), []).append(r)
    out = {}
    for k, rs in g.items():
        fin = np.array([r['finished'] for r in rs])
        def mean(f, only_fin=False):
            v = np.array([r[f] for r in rs if (r['finished'] or not only_fin)], dtype=float)
            return float(np.nanmean(v)) if len(v) else math.nan
        out[k] = dict(n=len(rs), finished=float(fin.mean() * 100), c2=mean('c2'), c4=mean('c4'),
                      centre_mean=mean('centre_mean', True), min_ok=mean('min_ok'), between_front=mean('between_front'),
                      osc=mean('osc', True), front_max=mean('front_max', True), sat=mean('sat', True),
                      score=mean('c2') + mean('c4') - 2 * (100 - float(fin.mean() * 100)))
    return out


HDR = f"{'design':34s} {'score':>6s} {'fin%':>5s} {'±2cm%':>6s} {'±4cm%':>6s} {'|e_c|cm':>7s} {'min_ok':>6s} {'betw':>6s} {'osc/s':>6s} {'maxEf':>6s} {'sat%':>5s}"


def fmt(name, a):
    return (f"{name:34s} {a['score']:6.1f} {a['finished']:5.0f} {a['c2']:6.1f} {a['c4']:6.1f} {a['centre_mean']:7.2f} "
            f"{a['min_ok']:6.1f} {a['between_front']:6.1f} {a['osc']:6.2f} {a['front_max']:6.1f} {a['sat']:5.1f}")


def table(rows, title, key=lambda r: r['design']):
    A = agg(rows, key)
    lines = [title, HDR]
    for k, a in sorted(A.items(), key=lambda kv: -kv[1]['score']):
        lines.append(fmt(str(k), a))
    return lines, A


# ------------------------------------------------------------------ 설계 후보
def phase_a_designs():
    D = {
        'B0_current(kh0.3)': dict(type='base', params={}),
        'B1_tuned(kh0.15+hb0.3)': dict(type='base', params=dict(k_head=0.15, head_blend=0.3)),
        'B2_car_pure_pursuit': dict(type='base', params=dict(mode='pure_pursuit')),
    }
    # C1 Stanley 앞축
    for ke in (0.5, 1.0, 2.0):
        for db in (1.0, DEBIAS):
            D[f'C1_stanley_ke{ke}_db{db}'] = dict(type='stanley', k_e=ke, debias=db)
    for ke in (1.0, 2.0):
        D[f'C1_stanley_ke{ke}_db{DEBIAS}_psiLA'] = dict(type='stanley', k_e=ke, debias=DEBIAS, psi_src='la')
        D[f'C1_stanley_ke{ke}_db{DEBIAS}_near'] = dict(type='stanley', k_e=ke, debias=DEBIAS, e_src='near')
        D[f'C1_stanley_ke{ke}_db{DEBIAS}_ff0.5'] = dict(type='stanley', k_e=ke, debias=DEBIAS, ff=0.5)
    # C4 LQR: Q = diag(1/se^2, 1/sp^2), R = 1/0.33^2  (se, sp = 허용 오차 m, rad)
    for se in (0.1, 0.15, 0.2):
        for sp in (0.3, 0.5):
            for db in (1.0, DEBIAS):
                D[f'C4_lqr_e{se}_p{sp}_db{db}'] = dict(type='lqr', q_e=1 / se ** 2, q_psi=1 / sp ** 2, r=1 / 0.33 ** 2, debias=db)
    # C5 pure pursuit (뒷축 기준 올바른 기하, L_d = a + b v) + 축 오차 (k_e = 0 이면 순수 pursuit)
    for a in (0.2, 0.3, 0.4, 0.5, 0.8):
        for ke in (0.0, 0.25, 0.5, 1.0):
            D[f'C5_pp_a{a}_ke{ke}'] = dict(type='hybrid', a=a, b=0.5, k_e=ke, e_src='fa', debias=DEBIAS)
        D[f'C5_pp_a{a}_ke1.0_near'] = dict(type='hybrid', a=a, b=0.5, k_e=1.0, e_src='near', debias=DEBIAS)
    return D


def phase_b_designs(best):
    """best: 1단계에서 뽑은 가족별 최고 (이름 -> design). 여기에 C2/C3 변형, ff 유무, 속도 스케줄링을 붙임."""
    D = {'B0_current(kh0.3)': dict(type='base', params={}),
         'B1_tuned(kh0.15+hb0.3)': dict(type='base', params=dict(k_head=0.15, head_blend=0.3)),
         'B2_car_pure_pursuit': dict(type='base', params=dict(mode='pure_pursuit'))}
    for name, dsg in best.items():
        D[name] = dsg
        other_db = 1.0 if dsg.get('debias', 1.0) != 1.0 else DEBIAS
        D[f'{name}|db{other_db}'] = {**dsg, 'debias': other_db}
        D[f'{name}|C2pred'] = {**dsg, 'predict': True}
        D[f'{name}|C3rate1.5'] = {**dsg, 'rate': 1.5}
        D[f'{name}|C3lp0.5'] = {**dsg, 'lp': 0.5}
        D[f'{name}|C2pred+C3lp0.5'] = {**dsg, 'predict': True, 'lp': 0.5}
        D[f'{name}|v_true(sched)'] = {**dsg, 'v_assumed': 'true'}
        D[f'{name}|C2pred+v_true'] = {**dsg, 'predict': True, 'v_assumed': 'true'}
    return D


def pick_best(rows, prefix_groups, top=1):
    A = agg(rows)
    best = {}
    for pre in prefix_groups:
        cands = sorted(((k, v) for k, v in A.items() if k.startswith(pre)), key=lambda kv: -kv[1]['score'])
        for i, (k, v) in enumerate(cands[:top]):
            best[f'{pre}{i}'] = k
    return best


def run_pool(jobs, quick):
    if quick:
        jobs = jobs[::7]
    with Pool(4) as pool:
        return pool.map(job, jobs, chunksize=4)


def plots(final_designs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, vy in zip(axes, VIEW_Y):
        for name, dsg in final_designs.items():
            kw = dict(view_y=vy, seed=0, speed=0.7)
            if dsg['type'] == 'base':
                kw.update(dsg.get('params', {}))
            r = Ctrl(R125, L.Params(**kw), dsg).run()
            ax.plot(r.arr('s'), r.arr('e_centre') * 100, lw=1, label=name)
        ax.axhspan(-2, 2, color='0.9'); ax.axhline(0, color='k', lw=0.5)
        ax.set_ylabel('e_centre [cm] (+ line left of car)'); ax.set_ylim(-12, 12)
        ax.set_title(f'corner_R1.25, no disturbance, view_y {vy}, v 0.7, seed 0  [sim]', loc='left', fontsize=9)
    axes[0].legend(fontsize=7, ncol=2); axes[1].set_xlabel('s [m]')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'e_centre_R1.25.png'), dpi=130); plt.close(fig)


def main():
    quick = '--quick' in sys.argv
    lines = ['TT-02 제어기 재설계 비교 [시뮬] — 상대 비교용. 조건 외는 lane_sim 기본값 (지연 0.08 s, 서보 tau 0.06 [가정]).', '']
    db = measure_debias()
    lines.append('D0 인식 곡률 / 실제 곡률 (잡음 없음, 뒷축을 원 위에 접선 정렬; 시야에 따라 다름):')
    for k, v in db.items():
        lines.append(f'  {k}: ' + ('인식 불가(점<3)' if v is None else f"n={v['n']} k_perc={v['k_perc']:.3f} ratio={v['ratio']:.2f}"))
    lines.append(f'  -> 상수 계수로 완전히 못 고침. 본 연구 de-bias 계수 = {DEBIAS} [가정]; 인식 쪽에서 원 맞춤/가까운 창 값 출력으로 고치는 것이 맞음.')
    lines.append('')

    # ---- 1단계: 이득 튜닝 (v 0.7, 외란 none+asym, 시드 0,1, R1.25/R1.0/S자, 시야 둘)
    DA = phase_a_designs()
    jobs = grid(DA, ['corner_R1.25', 'corner_R1.0', 'scurve_R1.0'], VIEW_Y, ['none', 'asym'], (0, 1), (0.7,))
    rows_a = run_pool(jobs, quick)
    tl, _ = table(rows_a, 'T1 1단계 이득 튜닝: R1.25/R1.0/S자, 시야 0.6+0.8, 외란 none+asym, 시드 0,1, v 0.7. '
                          'score = ±2% + ±4% - 2*(미완주%). 미완주 시드는 ±2/±4/min_ok 0 으로 침')
    lines += tl + ['']
    best_names = pick_best(rows_a, ['C1_', 'C4_'])
    best_names.update(pick_best(rows_a, ['C5_'], top=2))
    best = {n: DA[n] for n in best_names.values()}
    lines.append('가족별 1단계 최고: ' + ', '.join(f'{k}->{v}' for k, v in best_names.items())); lines.append('')

    # ---- 2단계: 전체 조건
    DB = phase_b_designs(best)
    jobs = grid(DB, list(TRACKS), VIEW_Y, list(DISTS), SEEDS, SPEEDS)
    rows_b = run_pool(jobs, quick)
    with open(os.path.join(OUT, 'runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_b[0].keys())); w.writeheader(); w.writerows(rows_a + rows_b)
    tl, A_all = table(rows_b, 'T2 전체 순위: 트랙 4 x 시야 2 x 외란 3(none/asym/cam3cm) x 시드 4 x 속도 3(0.5/0.7/1.0; 설계는 0.7 가정)')
    lines += tl + ['']
    # 조건별 승자 (시야 x 속도) -> 튼튼함
    cells = {}
    for vy in VIEW_Y:
        for sp in SPEEDS:
            sub = [r for r in rows_b if r['view_y'] == vy and r['speed'] == sp and 'v_true' not in r['design']]
            A = agg(sub)
            cells[(vy, sp)] = A
    lines.append('T3 시야 x 속도 칸별 score (설계는 v 0.7 가정; v_true 변형 제외). 마지막 열 = 6칸 모두 1위면 ROBUST')
    names = sorted({r['design'] for r in rows_b if 'v_true' not in r['design']}, key=lambda n: -A_all[n]['score'])
    lines.append(f"{'design':34s} " + ' '.join(f'vy{vy}/v{sp}' for vy in VIEW_Y for sp in SPEEDS) + '   wins')
    winners = {c: max(A.items(), key=lambda kv: kv[1]['score'])[0] for c, A in cells.items()}
    for n in names:
        wins = sum(1 for c in cells if winners[c] == n)
        lines.append(f'{n:34s} ' + ' '.join(f"{cells[c][n]['score']:9.1f}" for c in cells)
                     + f'   {wins}/6' + ('  ROBUST' if wins == 6 else ''))
    lines.append('')
    # 속도별 c4 / finished (0.7 가정 vs 속도 알 때)
    lines.append('T4 속도별 ±4cm% / 완주% (전 트랙·시야·외란·시드 평균): 설계 v 0.7 고정 vs v_true(속도 추정 있다고 가정)')
    for n in names:
        if 'C1_' not in n and 'C4_' not in n and 'C5_' not in n and 'B' not in n:
            continue
        row = []
        for sp in SPEEDS:
            A = agg([r for r in rows_b if r['speed'] == sp])
            a = A[n]
            s = f"v{sp}: {a['c4']:5.1f}/{a['finished']:3.0f}"
            nt = f'{n}|v_true(sched)'
            if nt in A:
                s += f" (v_true {A[nt]['c4']:5.1f}/{A[nt]['finished']:3.0f})"
            row.append(s)
        lines.append(f'{n:34s} ' + ' | '.join(row))
    lines.append('')
    # 트랙별
    lines.append('T5 트랙별 ±4cm% / min_ok% / 완주%')
    for n in names:
        A = agg([r for r in rows_b if r['design'] == n], key=lambda r: r['track'])
        lines.append(f'{n:34s} ' + ' | '.join(f"{t}: {A[t]['c4']:5.1f}/{A[t]['min_ok']:5.1f}/{A[t]['finished']:3.0f}" for t in TRACKS))
    lines.append('')
    # 외란별 (cam3cm 는 signed shift 확인)
    lines.append('T6 외란별 ±4cm% 와 e_centre 부호있는 평균 cm (cam3cm: 카메라가 선을 3 cm 왼콀으로 봄 -> 모든 설계 약 -3 cm 이동이 정상)')
    for n in names:
        A = {}
        for di in DISTS:
            rs = [r for r in rows_b if r['design'] == n and r['dist'] == di and r['finished']]
            A[di] = (np.mean([r['c4'] for r in rs]) if rs else math.nan, np.mean([r['centre_signed'] for r in rs]) if rs else math.nan)
        lines.append(f'{n:34s} ' + ' | '.join(f'{di}: {A[di][0]:5.1f} / {A[di][1]:+5.2f}' for di in DISTS))
    lines.append('')
    # LQR 이득 기록
    for n, dsg in DB.items():
        if dsg['type'] == 'lqr' and '|' not in n:
            lines.append(f'LQR 이득 {n}: ' + ', '.join(f"v{v}: K=[{lqr_gain(v, dsg['q_e'], dsg['q_psi'], dsg['r'])[0]:.3f} rad/m, "
                                                   f"{lqr_gain(v, dsg['q_e'], dsg['q_psi'], dsg['r'])[1]:.3f}]" for v in SPEEDS))
    lines.append('')
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'tables.txt'), 'w') as f:
        f.write(txt + '\n')
    with open(os.path.join(OUT, 'designs.json'), 'w') as f:
        json.dump({k: {kk: (vv if not isinstance(vv, float) or math.isfinite(vv) else None) for kk, vv in v.items()} for k, v in DB.items()}, f,
                  ensure_ascii=False, indent=1)
    print(txt)
    top = [n for n in names if n not in ('B0_current(kh0.3)',)][:4] + ['B0_current(kh0.3)', 'B1_tuned(kh0.15+hb0.3)']
    plots({n: DB[n] for n in dict.fromkeys(top)})


def supplement():
    """추천안 주변 보조 변형 (R0.75 조향 한계 트랙 완주 보강): 방향 항 / 가까운 창 오차 / L_d 미세 조정."""
    base = dict(type='hybrid', a=0.3, b=0.5, k_e=0.0, e_src='fa', debias=DEBIAS, predict=True, lp=0.5)
    D = {'REC_pp_a0.3_pred_lp0.5': base,
         'REC+kpsi0.15': {**base, 'k_psi': 0.15},
         'REC+kpsi0.3': {**base, 'k_psi': 0.3},
         'REC+near_ke0.3': {**base, 'k_e': 0.3, 'e_src': 'near'},
         'REC_a0.25': {**base, 'a': 0.25},
         'REC_a0.35': {**base, 'a': 0.35},
         'REC_lp0.35': {**base, 'lp': 0.35},
         'REC_predtau(0.08->0.12)': {**base, 'pred_delay': 0.12}}
    rows = run_pool(grid(D, list(TRACKS), VIEW_Y, list(DISTS), SEEDS, SPEEDS), False)
    lines, _ = table(rows, 'S1 보조 변형 전체 조건 (T2 와 같은 조건)')
    for n in D:
        A = agg([r for r in rows if r['design'] == n], key=lambda r: r['track'])
        lines.append(f'{n:34s} ' + ' | '.join(f"{t}: {A[t]['c4']:5.1f}/{A[t]['min_ok']:5.1f}/{A[t]['finished']:3.0f}" for t in TRACKS))
    lines.append('')
    lines.append('S2 시야 x 속도 칸별 score')
    for n in D:
        cells = []
        for vy in VIEW_Y:
            for sp in SPEEDS:
                A = agg([r for r in rows if r['design'] == n and r['view_y'] == vy and r['speed'] == sp])
                cells.append(f"{A[n]['score']:8.1f}")
        lines.append(f'{n:34s} ' + ' '.join(cells))
    txt = '\n'.join(lines)
    with open(os.path.join(OUT, 'supplement.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt)


if __name__ == '__main__':
    if '--supplement' in sys.argv:
        supplement()
    else:
        main()
