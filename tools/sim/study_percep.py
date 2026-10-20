"""인식(lane_detect) 쪽 대안 비교 (10-20). lane_sim.py는 고치지 않고 Sim을 상속해 perceive()/steer_cmd()만 바꿈.

python3 tools/sim/study_percep.py            -> results/percep/{static.txt, runs.csv, agg.txt, summary_ko.txt, *.png}
python3 tools/sim/study_percep.py --quick    -> 시드 1개로 빠르게
python3 tools/sim/study_percep.py --report   -> runs.csv 로 표만 다시

방법 (perceive 출력 키: lateral, heading, curvature, [e_axle])
  Q          기준: 윈도우 점 2차식 맞춤, 미리보기 0.35 m 횡위치/접선, 곡률 2a. 제어기가 축까지 lateral-0.5·k·d² 로 연장
  P1 arc     원(Taubin 최소제곱; Kasa는 직선 근처에서 불안정) 맞춤 -> 곡률 = ±1/R, 횡위치/접선은 원 위 x=0.35 에서. 축 연장은 제어기 그대로
  P2a arc_ax 원 맞춤 + 앞축(x=-0.06)의 횡오차를 원 위에서 직접 계산(e_axle). 제어기는 e_axle 그대로 씀
  P2b near3  가까운 창 3개(0.225/0.375/0.525) 1차 맞춤을 x=-0.06 까지 연장 -> e_axle, 접선도 그 기울기. 곡률은 전체 2차식
  P3 near    가까운 창(<=0.8 m) 1차 맞춤으로 횡위치/접선, 곡률(앞먹임·연장)은 전체 2차식
  P3+P1      위와 같고 곡률만 원 맞춤
  P4a ema    Q + lateral/heading 1차 필터 α=0.5
  P4b pred   Q + 필터 + 등속 예측 0.08 s (지연 보상)
  P2c arc_axh 원 맞춤 + e_axle + 접선도 앞축 위치(x=-0.06)에서 (미리보기 지점 접선엔 곡률x0.41 rad 가 숨은 앞먹임으로 들어감)
  P2d arc_sm 원 맞춤으로 미리보기 지점 횡위치/접선(보간, 잡음에 강함) + 곡률은 시간 필터(α 0.3, |k|<=1/0.6, 점<5면 갱신 안 함)
             -> 그 셋으로 원호를 그려 앞축까지 정확히 연장: e_axle, 접선(앞축). 뒤로 0.29 m 연장을 잡음 많은 원 하나로 하지 않음
  P5 dr      자기운동 추정(속도 가정 0.7 m/s + 조향 명령)으로 지난 프레임 점들을 현재 차 좌표로 옮겨 쌓고,
             앞축 둘레(-0.35~0.25 m)의 점들을 1차 맞춤 -> 연장 없이 '바퀴 밑 선' 을 보간. 곡률·미리보기는 현재 프레임 원 맞춤
  P5 dr_v13  같은 방법, 속도를 30% 틀리게 가정 (엔코더 없음 -> 속도 오차 민감도)
  P5b dr_arc 쌓은 점 중 앞축 둘레 -0.35~0.55 m 를 Taubin 원 맞춤 -> e_axle, 접선, '차 위치의' 곡률(필터 α 0.3) 모두 바퀴 밑에서.
             (창 전체 곡률은 1.5 m 앞까지 평균이라 커브 2 s 전에 앞먹임이 걸림 -> 진입에서 안쪽 파고듦)
  P5b dr_arc_v13  같은 방법, 속도 30% 오차
  P5c dr_arc_hk  P5b + 접선 보정: heading_err = 접선(앞축) - atan(L·k). 자전거 모델이 원을 정확히 따라갈 때 앞축에서 선 접선은
             차체 방향과 atan(L/R) 만큼 벌어짐(=조향각). 이걸 빼지 않으면 k_head 항이 커브에서 안쪽으로 3 cm 파고들게 함
  P1+2+4     arc_ax + 필터 + 예측
제어기: 기준 stanley (k_lat 2.0, k_head 0.3, k_ff 0.30), 조정안 (k_head 0.15, head_blend 0.3),
  ff1 (k_ff 1.0, k_head 0.3): 곡률이 참값이면 물리적으로 맞는 앞먹임 atan(L·k). 기준의 k_ff 0.3은 2차식의 2배 곡률을 전제한 값.
  e_axle 을 내는 방법에서는 head_blend(2차식 연장 보정)가 의미 없어 무시됨 -> 조정안 = k_head 0.15 만.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'percep')
R125 = [('S', 2.0), ('L', 1.25, 90), ('S', 1.5), ('R', 1.25, 90), ('S', 2.0)]
TRACKS = {'corner_R1.0': 'corner_R1.0', 'corner_R1.25': R125, 'scurve_R1.0': 'scurve_R1.0', 'corner_R0.75': 'corner_R0.75'}
VIEWS = {'v06': 0.6, 'v08': 0.8}
DIST = {'none': {}, 'asym': {'left_gain': 1.127, 'right_gain': 0.873}}
SEEDS = [0, 1, 2, 3]
CTRL = {'base': {}, 'tuned': {'k_head': 0.15, 'head_blend': 0.3}, 'ff1': {'k_ff': 1.0}}
METHODS = ['Q', 'P1_arc', 'P2a_arc_ax', 'P2c_arc_axh', 'P2d_arc_sm', 'P2b_near3_ax', 'P3_near', 'P3P1_near_arcK',
           'P4a_ema', 'P4b_pred', 'P124_arc_ax_pred', 'P5_dr', 'P5_dr_v13', 'P5b_dr_arc', 'P5b_dr_arc_v13',
           'P5c_dr_arc_hk', 'P5c_dr_arc_hk_v13']
HEAD_AT_AXLE = {'P2c_arc_axh', 'P2d_arc_sm', 'P5_dr', 'P5_dr_v13', 'P5b_dr_arc', 'P5b_dr_arc_v13', 'P5c_dr_arc_hk', 'P5c_dr_arc_hk_v13'}
FILTERED = {'P4a_ema': False, 'P4b_pred': True, 'P124_arc_ax_pred': True}
SKIP_STATIC = {'P5_dr', 'P5_dr_v13', 'P5b_dr_arc', 'P5b_dr_arc_v13', 'P5c_dr_arc_hk', 'P5c_dr_arc_hk_v13'}
K_ALPHA, K_MAX = 0.3, 1.0 / 0.6
DR_SPEED = {'P5_dr': 1.0, 'P5_dr_v13': 1.3, 'P5b_dr_arc': 1.0, 'P5b_dr_arc_v13': 1.3,
            'P5c_dr_arc_hk': 1.0, 'P5c_dr_arc_hk_v13': 1.3}   # 가정 속도 / 실제 속도
DR_X = (-0.35, 0.25)                           # P5 앞축(-0.06) 둘레 1차 맞춤 범위 (앞범퍼 기준 x)
DR_X_ARC = (-0.35, 0.55)                       # P5b 원 맞춤 범위
NEAR_MAX = 0.8     # P3: 이 거리 이하 창만 횡위치/접선에
EMA_A = 0.5
R_MAX = 30.0       # 원 맞춤 반지름이 이보다 크면 직선으로 취급


# ---------------- 맞춤 함수 (lane_detect.py 에 옮길 수 있는 형태) ----------------
def fit_circle_kasa(xs, ys):
    """원 맞춤. 처음엔 Kasa(대수 최소제곱)였으나 거의 직선인 점(사지타 < 잡음)에서 반지름을 심하게 과소평가해
    (직선 9점·잡음 5 mm 에서 k 표준편차 0.6!) Taubin 맞춤(Chernov TaubinSVD)으로 바꿈: 직선이면 R->무한대로 매끈하게 감.
    반환 (cx, cy, R) 또는 None(직선/불량). lane_detect 에는 이 함수 그대로 옮기면 됨."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 3:
        return None
    xm, ym = xs.mean(), ys.mean()
    X, Y = xs - xm, ys - ym
    Z = X * X + Y * Y
    Zm = Z.mean()
    if Zm <= 0:
        return None
    Z0 = (Z - Zm) / (2 * math.sqrt(Zm))
    _, _, Vt = np.linalg.svd(np.column_stack((Z0, X, Y)), full_matrices=False)
    A = Vt[-1]
    A1 = A[0] / (2 * math.sqrt(Zm))
    A2, A3 = A[1], A[2]
    A4 = -Zm * A1
    if abs(A1) < 1e-9:
        return None
    cx, cy = -A2 / (2 * A1) + xm, -A3 / (2 * A1) + ym
    disc = A2 * A2 + A3 * A3 - 4 * A1 * A4
    if disc <= 0:
        return None
    R = math.sqrt(disc) / (2 * abs(A1))
    if R > R_MAX or abs(cy) < 1e-6:
        return None
    return cx, cy, R


def arc_eval(circ, x):
    """원 위에서 x 에 해당하는 y(원점에 가까운 가지)와 접선 기울기 dy/dx. 범위 밖이면 None."""
    cx, cy, R = circ
    dx = x - cx
    if abs(dx) >= R:
        return None
    sg = 1.0 if cy > 0 else -1.0
    y = cy - sg * math.sqrt(R * R - dx * dx)
    slope = -dx / (y - cy)
    return y, slope


def arc_extrapolate(y0, head0, k, x0, x1):
    """점 (x0, y0) 에서 접선각 head0, 곡률 k(+ 왼쪽)인 원호를 따라 x = x1 에서의 y 와 접선각. |k| 작으면 2차 테일러."""
    d = x1 - x0
    if abs(k) < 1e-3:
        t = math.tan(head0)
        return y0 + d * t + 0.5 * k * d * d * (1 + t * t) ** 1.5, math.atan(t + k * d)
    R = 1.0 / k
    cx, cy = x0 - R * math.sin(head0), y0 + R * math.cos(head0)
    dx = x1 - cx
    if abs(dx) >= abs(R):
        t = math.tan(head0)
        return y0 + d * t + 0.5 * k * d * d, math.atan(t + k * d)
    sg = 1.0 if k > 0 else -1.0
    y1 = cy - sg * math.sqrt(R * R - dx * dx)
    return y1, math.atan(-dx / (y1 - cy))


def quad_fit(xs, ys):
    if len(xs) >= 4:
        return np.polyfit(xs, ys, 2)
    return np.concatenate([[0.0], np.polyfit(xs, ys, 1)])


# ---------------- 시뮬 상속 ----------------
class PercepSim(ls.Sim):
    def __init__(self, track, p, method='Q'):
        super().__init__(track, p)
        self.method = method
        self.f_lat = self.f_head = self.f_ax = None
        self.prev = None
        self.k_sm = None         # P2d 곡률 시간 필터
        self.buf = np.zeros((0, 3))   # P5: (x, y, t) 현재 앞범퍼 좌표의 지난 점들
        self.last_cmd = 0.0
        self.t_cap = None

    def points(self, x, y, th, near):
        """lane_sim.Sim.perceive 의 점 생성 부분 그대로."""
        p = self.p
        bx = x + (ls.WHEELBASE + ls.AXLE_BEHIND_BUMPER) * math.cos(th)
        by = y + (ls.WHEELBASE + ls.AXLE_BEHIND_BUMPER) * math.sin(th)
        lc = ls.line_in_car(self.pts, bx, by, th + p.cam_yaw_bias)
        win_h = 1.5 / ls.N_WIN
        xs, ys = [], []
        for i in range(ls.N_WIN):
            xc = (i + 0.5) * win_h
            if xc < ls.VIEW_X[0] or xc > ls.VIEW_X[1]:
                continue
            yy = ls.lateral_at(lc, xc, near, win=600)
            if math.isnan(yy) or abs(yy) > p.view_y:
                continue
            xs.append(xc); ys.append(yy + p.cam_lat_bias + self.rng.normal(0, p.noise_m))
        return np.array(xs), np.array(ys)

    def perceive(self, x, y, th, near):
        xs, ys = self.points(x, y, th, near)
        if self.method in DR_SPEED:
            self.dr_propagate()
        if len(xs) < 3:
            return None
        if self.method in DR_SPEED:
            out = self.fit_dr(xs, ys)
            out['n'] = len(xs)
            return out
        out = self.fit(xs, ys, self.method)
        out['n'] = len(xs)
        m = self.method
        if m in FILTERED:
            out = self.filter(out, predict=FILTERED[m])
        return out

    def fit(self, xs, ys, m):
        p = self.p
        la, xa = p.lookahead, -p.axle_behind
        coef = quad_fit(xs, ys)
        q_lat = float(np.polyval(coef, la))
        q_head = float(math.atan(2 * coef[0] * la + coef[1]))
        q_k = float(2 * coef[0])
        lin_all = np.polyfit(xs, ys, 1)
        if m in ('Q', 'P4a_ema', 'P4b_pred'):
            return dict(lateral=q_lat, heading=q_head, curvature=q_k)
        if m in ('P1_arc', 'P2a_arc_ax', 'P2c_arc_axh', 'P2d_arc_sm', 'P124_arc_ax_pred', 'P3P1_near_arcK'):
            circ = fit_circle_kasa(xs, ys)
            if circ is None:
                a_k, a_lat, a_head = 0.0, float(np.polyval(lin_all, la)), float(math.atan(lin_all[0]))
                a_ax = float(np.polyval(lin_all, xa))
                a_headax = a_head
            else:
                cx, cy, R = circ
                a_k = (1.0 if cy > 0 else -1.0) / R
                e1, e2 = arc_eval(circ, la), arc_eval(circ, xa)
                if e1 is None or e2 is None:
                    a_lat, a_head, a_ax = q_lat, q_head, q_lat - 0.5 * a_k * (la - xa) ** 2
                    a_headax = math.atan(math.tan(a_head) - a_k * (la - xa))
                else:
                    a_lat, a_head, a_ax, a_headax = e1[0], math.atan(e1[1]), e2[0], math.atan(e2[1])
            if m == 'P1_arc':
                return dict(lateral=a_lat, heading=a_head, curvature=a_k)
            if m in ('P2a_arc_ax', 'P124_arc_ax_pred'):
                return dict(lateral=a_lat, heading=a_head, curvature=a_k, e_axle=a_ax)
            if m == 'P2c_arc_axh':
                return dict(lateral=a_lat, heading=a_headax, curvature=a_k, e_axle=a_ax)
            if m == 'P2d_arc_sm':
                k_raw = max(-K_MAX, min(K_MAX, a_k))
                if self.k_sm is None:
                    self.k_sm = k_raw
                elif len(xs) >= 5:
                    self.k_sm += K_ALPHA * (k_raw - self.k_sm)
                e_ax, h_ax = arc_extrapolate(a_lat, a_head, self.k_sm, la, xa)
                return dict(lateral=a_lat, heading=h_ax, curvature=self.k_sm, e_axle=e_ax)
            k_use = a_k
        else:
            k_use = q_k
        if m == 'P2b_near3_ax':
            sel = np.argsort(xs)[:3]
            lin = np.polyfit(xs[sel], ys[sel], 1)
            return dict(lateral=float(np.polyval(lin, la)), heading=float(math.atan(lin[0])),
                        curvature=q_k, e_axle=float(np.polyval(lin, xa)))
        if m in ('P3_near', 'P3P1_near_arcK'):
            sel = xs <= NEAR_MAX
            if sel.sum() < 2:
                sel = np.argsort(xs)[:2]
            lin = np.polyfit(xs[sel], ys[sel], 1)
            return dict(lateral=float(np.polyval(lin, la)), heading=float(math.atan(lin[0])), curvature=k_use)
        raise ValueError(m)

    # ---- P5: 자기운동으로 지난 점 쌓기 ----
    def dr_propagate(self):
        p = self.p
        dt = 1.0 / p.cam_hz
        if len(self.buf) == 0:
            return
        v = p.speed * DR_SPEED[self.method]        # 가정 속도 (실제 차: 엔코더 없음 -> 상수)
        ds = v * dt
        dth = ds * math.tan(self.last_cmd) / ls.WHEELBASE   # 명령 조향 사용 (실제 바퀴각은 모름)
        Lb = ls.WHEELBASE + ls.AXLE_BEHIND_BUMPER
        X, Y = self.buf[:, 0] + Lb, self.buf[:, 1]           # 뒷축 좌표
        xr, yr = ds * math.cos(dth / 2), ds * math.sin(dth / 2)
        c, s_ = math.cos(dth), math.sin(dth)
        Xn = (X - xr) * c + (Y - yr) * s_
        Yn = -(X - xr) * s_ + (Y - yr) * c
        self.buf = np.column_stack((Xn - Lb, Yn, self.buf[:, 2] + dt))
        self.buf = self.buf[(self.buf[:, 0] > -0.6) & (self.buf[:, 2] < 2.0)]

    def fit_dr(self, xs, ys):
        p = self.p
        la, xa = p.lookahead, -p.axle_behind
        # 현재 프레임: 미리보기/곡률 (P2d 와 같이 원 맞춤 + 곡률 필터)
        cur = self.fit(xs, ys, 'P2d_arc_sm')
        self.buf = np.vstack((self.buf, np.column_stack((xs, ys, np.zeros(len(xs))))))
        if self.method.startswith('P5b') or self.method.startswith('P5c'):
            sel = (self.buf[:, 0] >= DR_X_ARC[0]) & (self.buf[:, 0] <= DR_X_ARC[1])
            k_loc = None
            if sel.sum() >= 6 and (self.buf[sel, 0].max() - self.buf[sel, 0].min()) > 0.5:
                bx, by = self.buf[sel, 0], self.buf[sel, 1]
                circ = fit_circle_kasa(bx, by)
                if circ is None:
                    lin = np.polyfit(bx, by, 1)
                    e_ax, h_ax, k_loc = float(np.polyval(lin, xa)), float(math.atan(lin[0])), 0.0
                else:
                    ev = arc_eval(circ, xa)
                    if ev is not None:
                        e_ax, h_ax = ev[0], math.atan(ev[1])
                        k_loc = (1.0 if circ[1] > 0 else -1.0) / circ[2]
            if k_loc is None:                  # 출발 직후: 아직 뒤 점이 없음 -> P2d 연장값 + 전체 창 곡률
                e_ax, h_ax, k_out = cur['e_axle'], cur['heading'], cur['curvature']
            else:
                k_loc = max(-K_MAX, min(K_MAX, k_loc))
                self.k_loc = k_loc if getattr(self, 'k_loc', None) is None else self.k_loc + K_ALPHA * (k_loc - self.k_loc)
                k_out = self.k_loc
            if self.method.startswith('P5c'):
                h_ax = h_ax - math.atan(ls.WHEELBASE * k_out)
            return dict(lateral=cur['lateral'], heading=h_ax, curvature=k_out, e_axle=e_ax, n_dr=int(sel.sum()))
        sel = (self.buf[:, 0] >= DR_X[0]) & (self.buf[:, 0] <= DR_X[1])
        if sel.sum() >= 3 and (self.buf[sel, 0].max() - self.buf[sel, 0].min()) > 0.15:
            lin = np.polyfit(self.buf[sel, 0], self.buf[sel, 1], 1)
            e_ax, h_ax = float(np.polyval(lin, xa)), float(math.atan(lin[0]))
        else:                                  # 출발 직후: 아직 뒤 점이 없음 -> P2d 연장값
            e_ax, h_ax = cur['e_axle'], cur['heading']
        return dict(lateral=cur['lateral'], heading=h_ax, curvature=cur['curvature'], e_axle=e_ax, n_dr=int(sel.sum()))

    def filter(self, out, predict):
        p = self.p
        keys = ['lateral', 'heading'] + (['e_axle'] if 'e_axle' in out else [])
        if self.prev is None:
            self.prev = dict(out)
            self.rate = {k: 0.0 for k in keys}
            return out
        f = {}
        for k in keys:
            new = self.prev[k] + EMA_A * (out[k] - self.prev[k])
            self.rate[k] += 0.5 * ((new - self.prev[k]) * p.cam_hz - self.rate[k])
            f[k] = new
        self.prev.update(f)
        res = dict(out)
        res.update(f)
        if predict:
            for k in keys:
                res[k] = f[k] + self.rate[k] * p.delay_s
        return res

    def steer_cmd(self, lane):
        if 'e_axle' not in lane or self.p.mode != 'stanley':
            out = super().steer_cmd(lane)
        else:
            p = self.p
            self.k_sig += p.curv_alpha * (lane['curvature'] - self.k_sig)
            out = (p.k_head * lane['heading'] + math.atan(p.k_lat * lane['e_axle'])
                   + p.k_ff * math.atan(ls.WHEELBASE * self.k_sig)) + self.i_term
        self.last_cmd = max(-ls.MAX_STEER, min(ls.MAX_STEER, out))
        return out


# ---------------- 1) 정적 인식 정확도 (잡음 0, 차를 선 위에 정확히 놓고 인식만) ----------------
def static_accuracy(method, R, view_y, noise=0.0, seed=0):
    """차 중심을 선 위, 선 방향에 두고 트랙을 따라 1 cm씩 옮기며 인식값과 참값 비교.
    트랙: 직선 2 m -> 왼쪽 원 R 180° -> 직선 2 m. 참 곡률 = 각 창 중심이 아닌 '미리보기 지점(0.35 m)' 의 선 곡률."""
    segs = [('S', 2.0), ('L', R, 180), ('S', 2.0)]
    sim = PercepSim(segs, ls.Params(noise_m=noise, view_y=view_y, seed=seed), method)
    pts, lab, s = sim.pts, sim.lab, sim.s
    rows = []
    for si in np.arange(0.5, s[-1] - 4.0, 0.01):
        i = int(np.searchsorted(s, si))
        i = min(i, len(pts) - 2)
        th = math.atan2(pts[i + 1, 1] - pts[i, 1], pts[i + 1, 0] - pts[i, 0])
        # 차 기준점(뒷축) = 중심에서 뒤로 L/2
        x = pts[i, 0] - ls.WHEELBASE / 2 * math.cos(th)
        y = pts[i, 1] - ls.WHEELBASE / 2 * math.sin(th)
        r = sim.perceive(x, y, th, i)
        if r is None:
            continue
        lc = ls.line_in_car(pts, x, y, th)
        xb = ls.WHEELBASE + ls.AXLE_BEHIND_BUMPER
        true_lat = ls.lateral_at(lc, xb + 0.35, i)
        true_ax = ls.lateral_at(lc, ls.WHEELBASE, i)    # 차가 선 위 -> 거의 0 (커브에선 뒷축 기준 차체 선 때문에 약간)
        # 참 곡률: 미리보기 지점 위치의 트랙 라벨
        j = int(np.argmin(np.hypot(lc[:, 0] - (xb + 0.35), lc[:, 1] - true_lat)))
        k_true = (1.0 / R) if lab[j] == 'left' else 0.0
        # 참 접선: 미리보기 지점 선 방향 (접선을 앞축에서 내는 방법은 앞축 위치의 선 방향 = 차가 선 위라 ~0)
        if method in HEAD_AT_AXLE:
            j2 = int(np.argmin(np.hypot(lc[:, 0] - ls.WHEELBASE, lc[:, 1] - true_ax)))
        else:
            j2 = j
        d = pts[min(j2 + 5, len(pts) - 1)] - pts[max(j2 - 5, 0)]
        true_head = math.atan2(d[1], d[0]) - th
        true_head = math.atan2(math.sin(true_head), math.cos(true_head))
        # 기준 방식(Q)과 같은 축 연장값: lateral - 0.5 k d² (제어기 식) 또는 e_axle
        dd = 0.35 + 0.06
        e_ax = r.get('e_axle', r['lateral'] - 0.5 * r['curvature'] * dd * dd)
        # 구간: 창 10개(앞범퍼 앞 1.5 m, 차 중심 기준 1.7 m)가 모두 커브 위 / 모두 직선 위 / 섞임
        i_far = min(len(lab) - 1, int(np.searchsorted(s, si + 1.75)))
        if lab[i] == 'left' and lab[i_far] == 'left':
            phase = 'curve'
        elif lab[i] == 'straight' and lab[i_far] == 'straight':
            phase = 'straight'
        else:
            phase = 'trans'
        rows.append(dict(s=si, phase=phase,
                         k=r['curvature'], k_true=k_true, lat=r['lateral'], lat_true=true_lat,
                         head=r['heading'], head_true=true_head, e_ax=e_ax, e_ax_true=true_ax, n=r['n']))
    return rows


def static_table():
    lines = []
    hdr = f"{'method':18s} {'R':>5s} {'view':>5s} | {'k_perc':>7s} {'k_true':>7s} {'ratio':>6s} | {'|dlat|cm':>8s} {'|dhead|deg':>10s} {'|d e_ax| cm':>11s} | trans |d e_ax| cm  n_min"
    res = {}
    for noise in (0.0, 0.005):
        lines.append(f"\n### 정적 인식 정확도, 잡음 {noise*1000:.0f} mm (차 중심을 선 위에 정확히 놓고 인식만; 창 전체가 커브 위인 구간 평균) [시뮬]")
        lines.append(hdr)
        for m in METHODS:
            if m in SKIP_STATIC or (m in FILTERED and noise == 0.0):
                continue
            for R in (1.0, 1.25, 2.0):
                for vn, vy in VIEWS.items():
                    rows = static_accuracy(m, R, vy, noise)
                    c = [r for r in rows if r['phase'] == 'curve']
                    t = [r for r in rows if r['phase'] == 'trans']
                    if not c:
                        continue
                    k = np.mean([r['k'] for r in c])
                    dl = np.mean([abs(r['lat'] - r['lat_true']) for r in c]) * 100
                    dh = np.degrees(np.mean([abs(r['head'] - r['head_true']) for r in c]))
                    de = np.mean([abs(r['e_ax'] - r['e_ax_true']) for r in c]) * 100
                    det = np.mean([abs(r['e_ax'] - r['e_ax_true']) for r in t]) * 100 if t else float('nan')
                    nmin = min(r['n'] for r in c)
                    res[(m, R, vn, noise)] = dict(k=k, k_true=1 / R, dl=dl, dh=dh, de=de, det=det)
                    lines.append(f"{m:18s} {R:5.2f} {vn:>5s} | {k:7.3f} {1/R:7.3f} {k/(1/R):6.2f} | {dl:8.2f} {dh:10.2f} {de:11.2f} | {det:14.2f}  {nmin:4d}")
    return '\n'.join(lines), res


# ---------------- 2) 폐루프 ----------------
def one(args):
    method, ctrl, track, vn, dn, seed = args
    kw = dict(seed=seed, view_y=VIEWS[vn], **DIST[dn], **CTRL[ctrl])
    sim = PercepSim(TRACKS[track], ls.Params(**kw), method)
    r = sim.run()
    m = r.metrics()
    row = dict(method=method, ctrl=ctrl, track=track, view=vn, dist=dn, seed=seed,
               finished=int(m.get('finished', False)))
    if m.get('finished'):
        s = r.arr('s'); sel = s >= 1.0
        ec = r.arr('e_centre')[sel]; ec = ec[~np.isnan(ec)]
        row.update(c2=np.mean(np.abs(ec) <= 0.02) * 100, c4=np.mean(np.abs(ec) <= 0.04) * 100,
                   c_abs=np.mean(np.abs(ec)) * 100, min_ok=m['min_ok'], between=m['between_front'],
                   osc=m['osc_per_s'], sat=m['sat'], fmax=m['front_max_abs_cm'])
    else:
        row.update(c2=0.0, c4=0.0, c_abs=float('nan'), min_ok=0.0, between=0.0, osc=float('nan'), sat=float('nan'), fmax=float('nan'))
    return row


def agg(rows, keys):
    g = {}
    for r in rows:
        g.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = {}
    for k, rs in g.items():
        out[k] = dict(n=len(rs), fin=np.mean([r['finished'] for r in rs]) * 100,
                      c2=np.mean([r['c2'] for r in rs]), c4=np.mean([r['c4'] for r in rs]),
                      c_abs=np.nanmean([r['c_abs'] for r in rs]) if any(r['finished'] for r in rs) else float('nan'),
                      min_ok=np.mean([r['min_ok'] for r in rs]), between=np.mean([r['between'] for r in rs]),
                      osc=np.nanmean([r['osc'] for r in rs]) if any(r['finished'] for r in rs) else float('nan'))
    return out


def fmt(a):
    return (f"±2cm {a['c2']:5.1f}%  ±4cm {a['c4']:5.1f}%  |e_c| {a['c_abs']:4.2f}cm  min_ok {a['min_ok']:5.1f}  "
            f"between {a['between']:5.1f}  osc {a['osc']:4.2f}/s  완주 {a['fin']:5.1f}%")


def main():
    os.makedirs(OUT, exist_ok=True)
    quick = '--quick' in sys.argv
    seeds = SEEDS[:1] if quick else SEEDS
    txt, sres = static_table()
    with open(os.path.join(OUT, 'static.txt'), 'w') as f:
        f.write(txt + '\n')
    print(txt)
    if '--report' in sys.argv:
        with open(os.path.join(OUT, 'runs.csv')) as f:
            rows = [{k: (v if k in ('method', 'ctrl', 'track', 'view', 'dist') else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(f)]
    else:
        jobs = [(m, c, t, v, d, s) for m in METHODS for c in CTRL for t in TRACKS for v in VIEWS for d in DIST for s in seeds]
        print(f'{len(jobs)} runs ...', flush=True)
        with Pool(os.cpu_count()) as pool:
            rows = pool.map(one, jobs, chunksize=4)
        with open(os.path.join(OUT, 'runs.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    lines = []
    lines.append('## 전체 평균 (트랙 4 x view 2 x 외란 2 x 시드) [시뮬]  — 선 놓친 run은 ±2/±4/min_ok/between 0, |e_c|·osc 는 제외')
    for c in CTRL:
        lines.append(f'\n# 제어기 {c} ' + json.dumps(CTRL[c]))
        a = agg([r for r in rows if r['ctrl'] == c], ['method'])
        for m in sorted(METHODS, key=lambda m: -a[(m,)]['c2']):
            lines.append(f'{m:18s} ' + fmt(a[(m,)]))
    lines.append('\n## 트랙별 (두 제어기, view, 외란, 시드 평균)')
    a = agg(rows, ['method', 'track'])
    for t in TRACKS:
        lines.append(f'\n# {t}')
        for m in sorted(METHODS, key=lambda m: -a[(m, t)]['c2']):
            lines.append(f'{m:18s} ' + fmt(a[(m, t)]))
    lines.append('\n## 조건별 (제어기 x view x 외란, 트랙·시드 평균): ±2cm% / |e_c| cm / 완주%')
    a = agg(rows, ['method', 'ctrl', 'view', 'dist'])
    conds = [(c, v, d) for c in CTRL for v in VIEWS for d in DIST]
    lines.append(f"{'method':18s} " + ' '.join(f'{c}/{v}/{d}'.rjust(20) for c, v, d in conds))
    for m in METHODS:
        lines.append(f'{m:18s} ' + ' '.join(f"{a[(m,)+cv]['c2']:5.1f}/{a[(m,)+cv]['c_abs']:4.2f}/{a[(m,)+cv]['fin']:3.0f}".rjust(20) for cv in conds))
    lines.append('\n## 방법 x 제어기 x 트랙 (view·외란·시드 평균) — 각 방법에 맞는 제어기로 비교')
    a = agg(rows, ['method', 'ctrl', 'track'])
    for m in METHODS:
        for c in CTRL:
            lines.append(f'\n# {m} / {c}')
            for t in TRACKS:
                lines.append(f'  {t:14s} ' + fmt(a[(m, c, t)]))
    lines.append('\n## R0.75 완주율 (극한)')
    a = agg([r for r in rows if r['track'] == 'corner_R0.75'], ['method', 'ctrl'])
    for m in METHODS:
        lines.append(f"{m:18s} " + '  '.join(f"{c} {a[(m, c)]['fin']:5.1f}%" for c in CTRL))
    out = '\n'.join(lines)
    with open(os.path.join(OUT, 'agg.txt'), 'w') as f:
        f.write(out + '\n')
    print(out)
    plot(rows, sres)


def plot(rows, sres):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    a = agg(rows, ['method', 'ctrl'])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xi = np.arange(len(METHODS))
    for j, c in enumerate(CTRL):
        ax[0].bar(xi + 0.4 * j - 0.2, [a[(m, c)]['c2'] for m in METHODS], 0.38, label=f'{c} ±2cm')
        ax[1].bar(xi + 0.4 * j - 0.2, [a[(m, c)]['c_abs'] for m in METHODS], 0.38, label=c)
    for k in range(2):
        ax[k].set_xticks(xi); ax[k].set_xticklabels(METHODS, rotation=35, ha='right', fontsize=8); ax[k].legend(); ax[k].grid(axis='y', alpha=.3)
    ax[0].set_ylabel('% time |e_centre| <= 2 cm'); ax[1].set_ylabel('mean |e_centre| cm')
    fig.suptitle('Perception variants, all tracks/views/dist/seeds [sim]')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'centre_by_method.png'), dpi=110)
    # curvature ratio
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ('Q', 'P1_arc'):
        for vn, mk in (('v06', 'o'), ('v08', 's')):
            Rs = [1.0, 1.25, 2.0]
            ax.plot(Rs, [sres[(m, R, vn, 0.0)]['k'] * R for R in Rs], mk + '-', label=f'{m} {vn}')
    ax.axhline(1, color='k', lw=.8); ax.set_xlabel('R (m)'); ax.set_ylabel('perceived k / true k'); ax.legend(); ax.grid(alpha=.3)
    ax.set_title('Curvature accuracy, noise-free, full-curve windows [sim]')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'curvature_ratio.png'), dpi=110)
    # time trace example: R1.25 v08 none seed0, base, Q vs best axle method
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, c in (('Q', 'base'), ('Q', 'tuned'), ('P5_dr', 'base'), ('P5b_dr_arc', 'ff1')):
        sim = PercepSim(R125, ls.Params(view_y=0.8, seed=0, **CTRL[c]), m)
        r = sim.run()
        ax.plot(r.arr('s'), r.arr('e_centre') * 100, label=f'{m} / {c}', lw=1)
    ax.axhline(2, color='gray', ls='--', lw=.7); ax.axhline(-2, color='gray', ls='--', lw=.7)
    ax.set_xlabel('s (m)'); ax.set_ylabel('e_centre cm (+ = line left of car)'); ax.legend(); ax.grid(alpha=.3)
    ax.set_title('R1.25 view 0.8 no disturbance seed 0 [sim]')
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'trace_R125.png'), dpi=110)


if __name__ == '__main__':
    main()
