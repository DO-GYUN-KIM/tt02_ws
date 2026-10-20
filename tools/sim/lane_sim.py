"""TT-02 차선 추종 오프라인 시뮬레이터 (운동학 자전거 모델). 상대 비교용, 절대값 아님.

차량 코드(tt02_control/controller_node.py, 브랜치 claude/project-thread-80s5n4)의 stanley / pure_pursuit 식을
그대로 옮기고, lane_detect가 내는 값(미리보기 0.35 m 횡위치, 접선 방향, 곡률 = 2차식 맞춤)을 흉내 낸다.

좌표: 차체 x 전방, y 좌측. 횡오차 e > 0 = 선이 차보다 왼쪽 (bag 분석 부호와 같음).
값 출처 태그: [CAD] [실측] [설정] [가정]
"""
from dataclasses import dataclass, field, replace
import math
import numpy as np

# ---- 차량 ----
WHEELBASE = 0.257          # [CAD]
AXLE_BEHIND_BUMPER = 0.06  # [실측 10-19] 앞범퍼 -> 앞바퀴 축
BODY_LEN = 0.376           # [CAD]
FRONT_INNER = 0.074        # [CAD] 앞바퀴 안쪽 면 (윤거 173.8/2 - 바퀴폭 25.7/2)
FRONT_OUTER = 0.0998       # [CAD] 앞바퀴 바깥 면
REAR_OUTER = 0.1043        # [CAD] 뒷바퀴 바깥 면 (182.9/2 + 12.85)
MAX_STEER = 0.33           # [설정] 회전 지름 1.5 m [실측]에서 역산
# BEV: 원점 = 앞범퍼 [가정, bev.py], 보이는 범위 앞범퍼 앞 0.21~1.5 m [실측 10-08], 폭 ±0.6 m [설정]
VIEW_X = (0.21, 1.50)
VIEW_Y = 0.60
N_WIN = 10                 # [설정] 윈도우 10개 x 15 cm


# ---- 트랙: 따라가는 흰선 하나의 중심선 ----
def make_track(segments, ds=0.005):
    """segments: [('S', 길이) | ('L'|'R', 반지름, 각도deg)]. 반환: 점 배열 (N,2), 구간 라벨 배열, 누적거리."""
    x = y = th = 0.0
    pts, lab = [(x, y)], ['straight']
    for seg in segments:
        if seg[0] == 'S':
            n = max(1, int(seg[1] / ds))
            for _ in range(n):
                x += ds * math.cos(th); y += ds * math.sin(th)
                pts.append((x, y)); lab.append('straight')
        else:
            r, ang = seg[1], math.radians(seg[2])
            sgn = 1.0 if seg[0] == 'L' else -1.0
            n = max(1, int(r * ang / ds))
            dth = sgn * ang / n
            for _ in range(n):
                th += dth / 2
                x += r * abs(dth) * math.cos(th); y += r * abs(dth) * math.sin(th)
                th += dth / 2
                pts.append((x, y)); lab.append('left' if sgn > 0 else 'right')
    p = np.array(pts)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return p, np.array(lab), s


TRACKS = {
    # 반지름은 따라가는 흰선 기준. 실제 트랙 치수 미확인 [가정]
    'corner_R1.0': [('S', 2.0), ('L', 1.0, 90), ('S', 1.5), ('R', 1.0, 90), ('S', 2.0)],
    'corner_R0.75': [('S', 2.0), ('L', 0.75, 90), ('S', 1.5), ('R', 0.75, 90), ('S', 2.0)],
    'scurve_R1.0': [('S', 2.0), ('L', 1.0, 90), ('R', 1.0, 90), ('S', 1.0), ('R', 1.0, 90), ('L', 1.0, 90), ('S', 2.0)],
    'straight': [('S', 6.0)],
}


@dataclass
class Params:
    # 제어기 [설정, 10-20 1511 실행값: curv_ff 0.30, front_axle 0.06]
    mode: str = 'stanley'
    k_lat: float = 2.0
    k_head: float = 0.3
    k_ff: float = 0.30
    lookahead: float = 0.35
    axle_behind: float = 0.06
    at_axle: bool = True
    curv_alpha: float = 0.3
    steer_gain: float = 1.0          # pure pursuit 전용
    lane_hold_s: float = 0.4
    # 변형 (차 코드에 없음, 제안)
    head_blend: float = 0.0          # 축 오차에 선 방향 연장을 섞는 비율 0~1 (1 = 2차식 그대로 축까지 연장)
    ki: float = 0.0                  # 적분 보정 이득 (rad / (m s))
    i_max: float = 0.08              # 적분 한계 (rad)
    i_straight_k: float = 0.5        # |곡률 평균| 이 이하일 때만 적분
    # 외란 (재현용)
    steer_pull: float = 0.0          # 실제 바퀴각 = 명령 + pull (rad, + 왼쪽)
    cam_lat_bias: float = 0.0        # 카메라가 선을 이만큼 왼쪽에 보는 오차 (m)
    cam_yaw_bias: float = 0.0        # 카메라가 왼쪽으로 돌아간 각 (rad) -> 선이 오른쪽으로 돌아 보임
    left_gain: float = 1.0           # 왼쪽 명령의 실제 바퀴각 배율 (조향 µs 표 비대칭 흉내)
    right_gain: float = 1.0
    # 환경 [가정]
    speed: float = 0.7               # m/s (엔코더 없음, 실제 속도 미측정)
    delay_s: float = 0.08            # 카메라 노출+USB+처리 (처리 14~16 ms [실측], 나머지 가정)
    servo_tau: float = 0.06          # 서보 1차 지연
    servo_rate: float = 3.0          # rad/s
    noise_m: float = 0.005           # 윈도우 점 횡잡음 (1σ)
    view_y: float = VIEW_Y          # BEV 반폭 [설정]. 실제 카메라 시야(사다리꼴)는 미측정
    cam_hz: float = 30.0
    ctrl_hz: float = 30.0
    dt: float = 0.005
    seed: int = 0


def line_in_car(track_pts, x, y, th):
    c, s = math.cos(th), math.sin(th)
    d = track_pts - (x, y)
    return np.column_stack((d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c))


def lateral_at(lc, x0, near_idx, win=400):
    """차체 좌표 선(lc)이 x = x0 를 지나는 y. near_idx 근처에서만 찾음 (트랙이 되돌아올 때 대비). 없으면 nan."""
    lo, hi = max(0, near_idx - win), min(len(lc) - 1, near_idx + win)
    xs = lc[lo:hi + 1, 0]
    sgn = np.sign(xs - x0)
    idx = np.where(sgn[:-1] * sgn[1:] <= 0)[0]
    if len(idx) == 0:
        return math.nan
    best = None
    for i in idx:
        a, b = lc[lo + i], lc[lo + i + 1]
        t = 0.0 if b[0] == a[0] else (x0 - a[0]) / (b[0] - a[0])
        yy = a[1] + t * (b[1] - a[1])
        if best is None or abs(yy) < abs(best):
            best = yy
    return best


class Sim:
    def __init__(self, track_name, p: Params):
        self.p = p
        segs = TRACKS[track_name] if isinstance(track_name, str) else track_name
        # 끝에 직선 2.5 m를 붙여 카메라 시야가 트랙 끝에서 끊기지 않게 하고, 원래 끝에서 멈춤
        self.pts, self.lab, self.s = make_track(list(segs) + [('S', 2.5)])
        self.s_end = self.s[-1] - 2.5
        self.rng = np.random.default_rng(p.seed)

    def perceive(self, x, y, th, near):
        """lane_detect 흉내: 보이는 윈도우 중심 높이에서 선 점 -> 2차식(점 4개 미만이면 1차) 맞춤."""
        p = self.p
        # 카메라(=앞범퍼 원점) 좌표. 차 기준점(뒷축)에서 앞으로 L + axle_behind
        bx = x + (WHEELBASE + AXLE_BEHIND_BUMPER) * math.cos(th)
        by = y + (WHEELBASE + AXLE_BEHIND_BUMPER) * math.sin(th)
        lc = line_in_car(self.pts, bx, by, th + p.cam_yaw_bias)
        win_h = 1.5 / N_WIN
        xs, ys = [], []
        for i in range(N_WIN):
            xc = (i + 0.5) * win_h
            if xc < VIEW_X[0] or xc > VIEW_X[1]:
                continue
            yy = lateral_at(lc, xc, near, win=600)
            if math.isnan(yy) or abs(yy) > p.view_y:
                continue
            xs.append(xc); ys.append(yy + p.cam_lat_bias + self.rng.normal(0, p.noise_m))
        if len(xs) < 3:
            return None
        if len(xs) >= 4:
            coef = np.polyfit(xs, ys, 2)
        else:
            coef = np.concatenate([[0.0], np.polyfit(xs, ys, 1)])
        la = p.lookahead
        return dict(lateral=float(np.polyval(coef, la)),
                    heading=float(math.atan(2 * coef[0] * la + coef[1])),
                    curvature=float(2 * coef[0]), n=len(xs))

    # ---- 제어기 (controller_node.py 그대로 + 변형) ----
    def steer_cmd(self, lane):
        p = self.p
        if p.mode != 'stanley':
            lat = lane['lateral']
            ld = math.hypot(p.lookahead, lat)
            alpha = math.atan2(lat, p.lookahead)
            base = p.steer_gain * math.atan2(2.0 * WHEELBASE * math.sin(alpha), ld)
            e_int = lat
        else:
            self.k_sig += p.curv_alpha * (lane['curvature'] - self.k_sig)
            d = p.lookahead + p.axle_behind
            e = lane['lateral']
            if p.at_axle:
                e = e - 0.5 * self.k_sig * d * d
                if p.head_blend:
                    # 축에서 선 접선 기울기 = tan(미리보기 지점 방향) - 곡률 x d
                    e -= p.head_blend * d * (math.tan(lane['heading']) - self.k_sig * d)
            base = (p.k_head * lane['heading'] + math.atan(p.k_lat * e)
                    + p.k_ff * math.atan(WHEELBASE * self.k_sig))
            e_int = e
        if p.ki:
            if p.mode != 'stanley':
                self.k_sig += p.curv_alpha * (lane['curvature'] - self.k_sig)
            sat = abs(base + self.i_term) >= MAX_STEER
            if abs(self.k_sig) <= p.i_straight_k and not sat:
                self.i_term += p.ki * e_int / p.ctrl_hz
                self.i_term = max(-p.i_max, min(p.i_max, self.i_term))
        return base + self.i_term

    def run(self, t_max=None):
        p = self.p
        x, y, th = -(WHEELBASE / 2), 0.0, 0.0   # 차 중심이 선 위, 선 방향 정렬해서 출발
        delta = 0.0
        self.k_sig, self.i_term = 0.0, 0.0
        t_max = t_max or (self.s_end / p.speed + 3.0)
        cmd, lane_t, lane = 0.0, 0.0, None   # 출발 직후 첫 인식 전에는 직진
        raw, sat = 0.0, False
        pending = []        # (도착 시각, 인식 결과)
        next_cam = next_ctrl = 0.0
        log = []
        near = 0
        t = 0.0
        stopped = False
        while t < t_max:
            # 차 중심의 트랙 위 가장 가까운 점 (진행 방향으로만 탐색)
            cx, cy = x + WHEELBASE / 2 * math.cos(th), y + WHEELBASE / 2 * math.sin(th)
            lo, hi = max(0, near - 50), min(len(self.pts), near + 400)
            near = lo + int(np.argmin(np.hypot(self.pts[lo:hi, 0] - cx, self.pts[lo:hi, 1] - cy)))
            if self.s[near] >= self.s_end:
                break
            if t >= next_cam:
                next_cam += 1.0 / p.cam_hz
                pending.append((t + p.delay_s, self.perceive(x, y, th, near)))
            while pending and pending[0][0] <= t:
                _, r = pending.pop(0)
                if r is not None:
                    lane, lane_t = r, t
            if t >= next_ctrl:
                next_ctrl += 1.0 / p.ctrl_hz
                if lane is not None and t - lane_t < p.lane_hold_s:
                    raw = self.steer_cmd(lane)
                    cmd = max(-MAX_STEER, min(MAX_STEER, raw))
                elif lane is None and t < p.lane_hold_s:
                    pass
                else:
                    stopped = True
                    break
                sat = abs(raw) >= MAX_STEER
            # 실제 바퀴각: 명령 -> 비대칭 배율 -> 쏠림 -> 서보
            phys = cmd * (p.left_gain if cmd > 0 else p.right_gain) + p.steer_pull
            ddot = (phys - delta) / p.servo_tau
            ddot = max(-p.servo_rate, min(p.servo_rate, ddot))
            delta += ddot * p.dt
            # 차체 (뒷축 기준 자전거 모델)
            x += p.speed * math.cos(th) * p.dt
            y += p.speed * math.sin(th) * p.dt
            th += p.speed * math.tan(delta) / WHEELBASE * p.dt
            # 기록 (10 ms마다)
            if len(log) == 0 or t - log[-1]['t'] >= 0.01 - 1e-9:
                lc = line_in_car(self.pts, x, y, th)
                log.append(dict(t=t, x=x, y=y, th=th, cmd=cmd, delta=delta, sat=sat,
                                e_front=lateral_at(lc, WHEELBASE, near),
                                e_centre=lateral_at(lc, WHEELBASE / 2, near),
                                e_rear=lateral_at(lc, 0.0, near),
                                e_look=lateral_at(lc, WHEELBASE + AXLE_BEHIND_BUMPER + p.lookahead, near),
                                seg=self.lab[near], s=self.s[near],
                                meas=(lane['lateral'] if lane else math.nan), i_term=self.i_term,
                                npts=(lane['n'] if lane else 0)))
            t += p.dt
        return Result(log, stopped, self, t)


def seg_phase(s_arr, lab_arr, s_track, lab_track, margin=0.3):
    """각 기록 지점이 커브 진입/탈출(라벨 바뀌는 곳 ±margin m)인지."""
    change = s_track[1:][lab_track[1:] != lab_track[:-1]]   # 붙인 끝 직선은 라벨이 같아 안 잡힘
    out = []
    for s, lab in zip(s_arr, lab_arr):
        near_change = len(change) and np.min(np.abs(change - s)) < margin
        out.append('transition' if near_change else lab)
    return np.array(out)


@dataclass
class Result:
    log: list
    stopped: bool
    sim: Sim
    t_end: float

    def arr(self, k):
        return np.array([r[k] for r in self.log], dtype=float if k not in ('seg',) else object)

    def metrics(self, skip_s=1.0):
        """skip_s: 출발 직후 이 거리는 제외."""
        s = self.arr('s')
        m = s >= skip_s
        if not m.any():
            return dict(stopped=True, finished=False)
        ef, er, ec = self.arr('e_front')[m], self.arr('e_rear')[m], self.arr('e_centre')[m]
        seg = np.array([r['seg'] for r in self.log])[m]
        phase = seg_phase(s[m], seg, self.sim.s, self.sim.lab)
        cmd = self.arr('cmd')[m]
        sat = self.arr('sat')[m].astype(bool)
        t = self.arr('t')[m]
        out = dict(stopped=self.stopped, finished=not self.stopped,
                   between_front=float(np.mean(np.abs(ef) <= FRONT_INNER) * 100),
                   min_ok=float(np.mean((np.abs(ef) <= FRONT_OUTER) & (np.abs(er) <= REAR_OUTER)) * 100),
                   centre_mean_abs_cm=float(np.nanmean(np.abs(ec)) * 100),
                   front_max_abs_cm=float(np.nanmax(np.abs(ef)) * 100),
                   sat=float(np.mean(sat) * 100),
                   neighbour_risk=float(np.mean(np.abs(self.arr('e_look')[m]) > 0.15) * 100))
        for name, sel in (('straight', phase == 'straight'), ('left', phase == 'left'),
                          ('right', phase == 'right'), ('trans', phase == 'transition')):
            v = ef[sel]
            if len(v) == 0:
                continue
            out[f'{name}_med_cm'] = float(np.nanmedian(v) * 100)
            out[f'{name}_p10_cm'] = float(np.nanpercentile(v, 10) * 100)
            out[f'{name}_p90_cm'] = float(np.nanpercentile(v, 90) * 100)
            out[f'{name}_sat'] = float(np.mean(sat[sel]) * 100)
        # 흔들림: 조향 명령이 0.03 rad 넘게 되돌아선 횟수, 초당 (히스테리시스. 잡음만으로는 거의 안 셈)
        flips, dirn = 0, 0
        hi = lo = cmd[0] if len(cmd) else 0.0
        for v in cmd[1:]:
            hi, lo = max(hi, v), min(lo, v)
            if dirn >= 0 and hi - v > 0.03:
                flips += dirn > 0
                dirn, lo = -1, v
            elif dirn <= 0 and v - lo > 0.03:
                flips += dirn < 0
                dirn, hi = 1, v
        out['osc_per_s'] = flips / max(t[-1] - t[0], 1e-3) if len(t) > 1 else 0.0
        return out


def run(track='corner_R1.0', **kw):
    return Sim(track, Params(**kw)).run()


if __name__ == '__main__':
    import json
    for tr in TRACKS:
        r = run(tr)
        print(tr, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.metrics().items()},
                             ensure_ascii=False))
