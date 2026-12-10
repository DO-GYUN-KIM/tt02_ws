"""회피 시작 조건 (12-08). ROS 없이 순수 파이썬: avoid_node 와 녹화 재생 검증이 같은 코드를 씀.

왜 바꾸나 (12-07 녹화 31개 재생, 학교컴 _claude_tmp/yolo_trig_1208):
  - 지금 조건 = 차 기준 고정 직사각형(뒷축 앞 0.35~1.9 m, 좌우 ±0.22 m)에 LiDAR 점 4개 이상, 2스캔 연속.
    상자가 없는 벽·표지판 기둥에서 21번 켜짐 (윗쪽 직선 끝 벽 16, 상자 구간 뒤 벽 5).
  - 띠만 차선 따라 휘게 해도 20번 (벽·기둥이 코너 입구 띠 안에 들어옴). 띠 모양만으로는 안 고쳐짐.
  - YOLO 상자 검출(det_v8c)은 벽·기둥에서 상자를 한 번도 안 냄 -> 시작은 YOLO 상자로, 위치는 지금처럼 LiDAR 로.

띠 (band):
  카메라 차로 가운데 곡선(/lane_follow/debug 의 [e0, psi0, k0, k1], lane_core.LaneModel 과 같은 식)을 따라 휘는 띠.
  곡선 위 호 길이 s(앞), 곡선에서 옆 거리 l(왼쪽 +) 로 바꿔 s_min < s < s_max, |l| < half 이면 띠 안.
  차선을 못 보면(모드 1~3 아님, 1 s 넘음) 차 정면 직선 띠로.
  YOLO 상자는 휘는 띠 또는 직선 띠 중 하나에 들면 인정 (union): 12-07 2배속 회차(174509)에서 차선 곡선이 틀어져
  휘는 띠만 쓰면 진짜 상자를 놓쳤음. YOLO 는 벽에 안 켜지므로 직선 띠를 같이 써도 벽 문제가 다시 생기지 않음.

모드 (trigger_mode):
  lidar      : 예전 그대로 (LiDAR 점, 띠 모양은 trigger_band: straight / lane)
  yolo       : YOLO 상자가 띠 안·거리 안에서 연속 N장이면 시작 (12-08 추천)
  yolo_lidar : YOLO 상자를 최근 arm_s 초 안에 봤고, LiDAR 점도 휘는 띠 안에 있으면 시작
"""
import math
import numpy as np

S_GRID = np.linspace(0.0, 2.4, 97)   # 2.5 cm 간격 (lane_core 는 5 cm; 띠 판정만 촘촘하게)


def centerline(lp, s=S_GRID):
    """lp = [e0, psi0, k0, k1] -> 곡선 점 (N,2) 과 방향 psi (N,). lane_core.LaneModel.samples 와 같은 식"""
    e0, psi0, k0, k1 = [float(v) for v in lp[:4]]
    psi = psi0 + k0 * s + 0.5 * k1 * s * s
    pm = 0.5 * (psi[1:] + psi[:-1]); ds = np.diff(s)
    x = np.r_[0.0, np.cumsum(np.cos(pm) * ds)]
    y = e0 + np.r_[0.0, np.cumsum(np.sin(pm) * ds)]
    return np.c_[x, y], psi


def band_coords(Q, C):
    """차 기준 점 Q (N,2) -> (호 길이 s, 옆 거리 l). C = centerline() 결과. 곡선 끝보다 먼 점은 s = inf."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    if not len(Q):
        return np.zeros(0), np.zeros(0)
    P, psi = C
    d2 = ((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    j = d2.argmin(1)
    ps = psi[j]; dx = Q[:, 0] - P[j, 0]; dy = Q[:, 1] - P[j, 1]
    lat = -np.sin(ps) * dx + np.cos(ps) * dy
    arc = S_GRID[j] + np.cos(ps) * dx + np.sin(ps) * dy
    arc = np.where(j == len(S_GRID) - 1, np.inf, arc)
    return arc, lat


def in_band(Q, C, s_min, s_max, half):
    """띠 안 여부 (N,) bool. C 가 None 이면 차 정면 직선 띠"""
    Q = np.asarray(Q, float).reshape(-1, 2)
    if C is None:
        return (Q[:, 0] > s_min) & (Q[:, 0] < s_max) & (np.abs(Q[:, 1]) < half)
    a, l = band_coords(Q, C)
    return (a > s_min) & (a < s_max) & (np.abs(l) < half)


DEFAULT_CFG = dict(
    trigger_mode='yolo',        # lidar / yolo / yolo_lidar
    trigger_band='lane',        # LiDAR 띠: lane (차선 따라 휨) / straight (예전)
    trigger_x_min=0.35, trigger_x=1.9, corridor_half=0.22, trigger_min_pts=4, trigger_scans=2,
    yolo_class=0,               # 'box' 클래스 번호 (det_v8c names 순서, box_det_node 가 이름으로 찾아 냄)
    yolo_conf=0.4,              # 상자 점수 최소
    yolo_dist=2.0,              # 상자 아래 가운데의 바닥 투영 거리 [m] (호 길이). 투영이 실제보다 약 +0.25 m 멀게 나옴 (12-07 녹화, LiDAR 대비)
    yolo_half=0.30,             # 띠 반폭 [m] (상자 아래 가운데 기준; 상자 반폭 0.10~0.15 + 차선 곡선 오차)
    yolo_min_x=0.25,            # 이보다 가까운 투영은 버림 (화면 아래 잘린 상자)
    yolo_n=2,                   # 연속 장 수 (det_hz 15 기준 약 0.13 s)
    yolo_max_gap_s=0.25,        # 장 사이가 이보다 벌어지면 연속을 끊음
    yolo_arm_s=3.0,             # yolo_lidar 모드: YOLO 를 본 뒤 이 시간 안에 LiDAR 가 띠 안에 있으면 시작
    yolo_fresh_s=0.3,           # yolo 모드: 연속 N장 조건이 선 지 이 시간 안의 스캔에서 시작 (스캔 10 Hz + 검출 주기)
    lane_timeout_s=1.0,
)


class TriggerLogic:
    """회피 시작 판단. on_lane(lp, mode, t) / on_yolo(t, dets) / on_scan(t, P) -> True 면 시작.
    dets: (N, 4+) [cls, conf, X, Y, ...] 차 기준 바닥 좌표 (뒷축, x 앞, y 왼쪽)."""

    def __init__(self, cfg=None):
        self.c = dict(DEFAULT_CFG); self.c.update(cfg or {})
        self.lp = None; self.lp_t = -1e9; self.lp_mode = 0
        self.C = None; self.C_lp = None
        self.y_n = 0; self.y_last_t = -1e9; self.y_ok_t = -1e9; self.y_best = None
        self.scan_n = 0
        self.info = {}

    # ---- 입력 ----
    def on_lane(self, lp, mode, t):
        self.lp = np.asarray(lp, float)[:4]; self.lp_mode = int(mode); self.lp_t = t

    def lane_curve(self, t):
        if self.lp is None or self.lp_mode not in (1, 2, 3) or t - self.lp_t > self.c['lane_timeout_s']:
            return None
        if self.C_lp is None or not np.array_equal(self.C_lp, self.lp):
            self.C = centerline(self.lp); self.C_lp = self.lp.copy()
        return self.C

    def yolo_hit(self, t, dets):
        """이번 장에 띠 안·거리 안 상자가 있나. 반환 (있음, 가장 가까운 상자 [s, l, conf])"""
        c = self.c
        D = np.atleast_2d(np.asarray(dets, float))
        if D.size == 0 or D.shape[1] < 4:
            return False, None
        m = (D[:, 0].astype(int) == int(c['yolo_class'])) & (D[:, 1] >= c['yolo_conf']) & (D[:, 2] >= c['yolo_min_x'])
        if not m.any():
            return False, None
        Q = D[m, 2:4]; conf = D[m, 1]
        st = (Q[:, 0] <= c['yolo_dist']) & (np.abs(Q[:, 1]) <= c['yolo_half'])          # 직선 띠
        C = self.lane_curve(t)
        if C is not None:
            a, l = band_coords(Q, C)
            cu = (a <= c['yolo_dist']) & (np.abs(l) <= c['yolo_half'])                     # 휘는 띠
        else:
            a, l = Q[:, 0], Q[:, 1]; cu = st
        ok = st | cu
        if not ok.any():
            return False, None
        i = np.argmin(np.where(ok, Q[:, 0], np.inf))
        return True, (float(a[i]) if np.isfinite(a[i]) else float(Q[i, 0]), float(l[i]), float(conf[i]))

    def on_yolo(self, t, dets):
        hit, best = self.yolo_hit(t, dets)
        if hit and t - self.y_last_t <= self.c['yolo_max_gap_s']:
            self.y_n += 1
        else:
            self.y_n = 1 if hit else 0
        self.y_last_t = t
        if hit:
            self.y_best = best
        if self.y_n >= int(self.c['yolo_n']):
            self.y_ok_t = t
        return self.y_n >= int(self.c['yolo_n'])

    def lidar_count(self, t, P):
        c = self.c
        C = self.lane_curve(t) if c['trigger_band'] == 'lane' else None
        return int(in_band(P, C, c['trigger_x_min'], c['trigger_x'], c['corridor_half']).sum())

    def on_scan(self, t, P):
        """스캔마다 부름 (평소 모드에서만). True = 지금 회피 시작"""
        c = self.c; mode = c['trigger_mode']
        n = self.lidar_count(t, P) if mode in ('lidar', 'yolo_lidar') else 0
        self.scan_n = self.scan_n + 1 if n >= c['trigger_min_pts'] else 0
        lidar_ok = self.scan_n >= int(c['trigger_scans'])
        yolo_fresh = t - self.y_ok_t <= c['yolo_fresh_s']           # 최근 장에서 연속 N장 조건이 섰음
        yolo_armed = t - self.y_ok_t <= c['yolo_arm_s']
        if mode == 'lidar':
            fire, why = lidar_ok, 'lidar'
        elif mode == 'yolo':
            fire, why = yolo_fresh, 'yolo'
        elif mode == 'yolo_lidar':
            fire, why = (lidar_ok and yolo_armed), 'yolo+lidar'
        else:
            raise ValueError(f'trigger_mode {mode}')
        self.info = dict(why=why, n_lidar=n, scan_n=self.scan_n, y_n=self.y_n, y_best=self.y_best,
                         lane=self.lane_curve(t) is not None)
        return bool(fire)

    def reset(self):
        self.scan_n = 0; self.y_n = 0; self.y_ok_t = -1e9; self.y_best = None
