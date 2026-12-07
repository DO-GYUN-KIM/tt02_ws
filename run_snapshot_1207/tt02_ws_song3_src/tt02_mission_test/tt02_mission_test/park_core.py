# 주차(11번) 계산 코어 — ROS 없이 돌아가는 순수 Python. (parking_1201 초안 복사 + 12-01 entry_require 추가)
# 시뮬과 ROS 노드가 같은 파일을 씀.
# 도균 결정 12-01: 전진 한 번 꺾기, 카메라(흰 가로선) + LiDAR(옆 칸 장애물) 둘 다, 폐루프.
#
# 좌표: odom(바닥 고정). 차 자세 = 뒷차축 가운데 (x, y, yaw). 모든 숫자는 cfg(dict)에서 받음 (하드코딩 금지).
#
# 흐름
#   WAIT      : 미션 관리자가 주차 미션을 켜기 전. 아무것도 안 함.
#   SEARCH    : 차선 추종은 그대로. 카메라 흰 가로선 / LiDAR 옆 칸 장애물 두 개로 칸 위치를 추정.
#   TURN      : 칸 목표점까지 필요한 곡률이 계획 곡률(1/R_plan)에 닿으면 꺾기 시작.
#               매 주기 칸 위치를 다시 재고, 목표점을 지나는 원호 곡률로 조향 (pure pursuit 식, 폐루프).
#   STOP      : 남은 호 길이가 정지 거리 이하이면 속도 0. 끝.
#   (최대 조향으로 모자라면 끝까지 최대로 꺾고, 차체 가운데가 칸 가운데에 가장 가까울 때 섬)
import math
import numpy as np

DEFAULT_CFG = dict(
    # --- 지도 (대회 맵 PDF 값, 실제 칸을 재면 바꿀 것) ---
    slot_w=0.50,                 # 1행 2열 칸 안쪽 가로 [m] (차로 방향)
    slot_d=0.60,                 # 칸 안쪽 세로 [m] (차로와 직각)
    line_to_slot_x0=0.996,       # 흰 가로선 가운데 → 칸 왼쪽 선 안쪽까지, 차로 방향 [m]
    lane_to_slot_y1=0.2725,      # 차로 가운데 → 칸 입구 선 안쪽까지, 오른쪽으로 [m]
    neigh_pitch=1.04,            # 옆 칸 두 장애물 가운데 사이 거리 [m] (칸 두 개 폭)
    neigh_pitch_tol=0.15,        # 그 거리 허용 오차 [m]
    obst_half=0.10,              # 옆 칸 장애물 반 깊이 [m] (상자 20 x 30 cm, 가로가 차로 방향 [측정 12-01])
    # --- 차: 휠베이스·좌우 최대 곡률·차체 가운데는 vehicle.yaml (12-04 정리 C. 전: r_min 0.74 좌우 같음, 실측 우 0.79) ---
    # --- 계획·제어 ---
    r_plan=0.90,                 # 꺾기 시작 곡률 반경 [m]. 오른쪽 최소 반경(vehicle.yaml, 0.79 m)보다 크게 두어 폐루프가 더 꺾을 여유를 남김
    v_turn=0.30,                 # 꺾는 동안 속도 [m/s]
    decel=0.6,                   # 정지 앞 감속도 [m/s^2]
    stop_dist=0.02,              # 속도 0 명령 뒤 차가 더 가는 거리 [m] (정지 거리 시험으로 교체)
    closed_loop=True,            # False면 비교용 열린 루프: 꺾기 시작할 때 정한 원호와 길이를 그대로 감
    freeze_dist=0.12,            # 남은 호가 이보다 짧으면 곡률을 고정 (목표점 가까이서 식이 불안정해지므로)
    # --- 센서 융합 ---
    cam_lidar_gate=0.15,         # 카메라와 LiDAR 칸 위치가 이보다 다르면 LiDAR를 믿고 경고 [m]
    ema=0.5,                     # LiDAR 칸 위치 갱신 비율 (새 값 비중)
    lidar_search_right=(0.10, 1.30),   # 차로 가운데에서 오른쪽 이 범위 안 물체만 옆 칸 후보 [m] (넓게: 방향은 쌍에서 얻음)
    entry_require='both',        # 꺾기 시작 근거: both = 카메라 흰 가로선 + LiDAR 옆 칸 둘 다 (도균 12-01) / lidar / camera / any
    # --- 12-04 고침 (결과_주차_1203저녁.md 10절). slot_estimator='v1' 이면 예전과 똑같이 동작 ---
    slot_estimator='v1',         # v1 = 12-01 방식 / v2 = 아래 고침
    line_w=0.02,                 # 칸·가로선 선폭 [m] (도면)
    cam_corridor=True,           # 가로선 후보는 차로 안(차로 가운데에서 lane_to_slot_y1 안)인 것만
    cam_continuous=True,         # 가로선을 계속 다시 재서 중앙값 (False = 첫 검출 한 번, 예전)
    cam_min_obs=3,               # 가로선 관측이 이 개수 이상이어야 카메라 칸을 냄 (한 장짜리 오검출 막기)
    stop_line_max_extent=0.25,   # 상자 위·아래 끝 바닥 거리 차 상한 [m]: 가로선은 납작함. 길게 누운 상자(노란 선 오검출)는 뺌
    cam_depth_from_entry=True,   # 칸 깊이는 칸 입구선에서 (False = 차선 추정 e0/psi0 연장, 예전)
    entry_min_obs=3,             # 입구선 관측 최소 개수
    entry_keep=300,              # 입구선 관측 최근 몇 개 (직선 맞춤·중앙값)
    entry_fit_len=0.5,           # 관측 점들이 차로방향으로 이만큼 퍼지면 점들로 직선 맞춤 (방향 정확), 아니면 관측 방향 중앙값 [m]
    entry_gate=0.05,             # 입구선을 잡은 뒤 새 관측이 이 거리(수직) 안이어야 같은 선으로 받음 [m]
    entry_gate_deg=8.0,          # 같은 선으로 받는 방향 차 [deg]
    entry_lane_tol=0.10,         # 입구선이 차로 가운데(e0)에서 도면 거리 ± 이만큼 안이어야 [m]
    entry_prior_deg=15.0,        # 차선 추종 차로 방향(psi0)과 이 각 안인 선만 입구선 후보 [deg]
    lidar_depth_from_entry=True, # LiDAR 칸도 깊이는 입구선에서 (False = 상자 앞면 + obst_half, 예전. 약 10 cm 얕음 [측정 8.4])
    lidar_confirm=True,          # [B] LiDAR 장애물 쌍이 연속 lidar_confirm_n 번 같은 자리여야 인정
    lidar_confirm_n=3,
    lidar_near_exclude=True,     # [B] LiDAR 에서 lidar_near_r 안의 물체는 옆 칸 후보에서 뺌
    lidar_near_r=0.30,
    require_ahead=True,          # [A] 칸 가운데가 차체 가운데보다 stop_dist 이상 앞이 아니면 그 칸으로 TURN 안 함 (SEARCH 유지)
    cam_lidar_check=True,        # 카메라 칸과 LiDAR 칸이 문턱 안에서 맞아야 TURN
    sigma_cam=0.03,              # 카메라 칸 차로방향 오차 1σ [m]
    sigma_lidar=0.12,            # LiDAR 칸 차로방향 오차 1σ [m]
    gate_k=2.0,                  # 문턱 = gate_k * hypot(sigma_cam, sigma_lidar)
)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class SlotEstimator:
    """칸 가운데(odom)를 추정. LiDAR 두 장애물이 있으면 그걸 쓰고, 없으면 카메라 흰 가로선 + 지도 거리로."""

    def __init__(self, cfg):
        self.c = cfg
        self.lane_yaw = None      # 차로 방향 (흰 가로선을 볼 때 차 방향으로 잡음)
        self.lane_pt = None       # 차로 가운데 위 한 점 (그때 차 위치)
        self.cam = None           # 카메라로 만든 칸 가운데
        self.lidar = None         # LiDAR로 만든 칸 가운데
        self.warn = ''

    def set_lane(self, x, y, yaw):
        """차로 기준 잡기. yaw는 차로 방향(odom). 차 방향이 아니라 차선 추종이 잰 차로 방향을 넣어야 함:
        차가 차로에 3~6° 비스듬하면 2 m 앞 칸 위치가 10~20 cm 틀어짐 [시뮬]"""
        if self.lane_yaw is None:
            self.lane_yaw, self.lane_pt = yaw, (x, y)

    def _lane_to_odom(self, s, r):
        """차로 기준 (앞으로 s, 오른쪽으로 r) → odom"""
        c, sn = math.cos(self.lane_yaw), math.sin(self.lane_yaw)
        return self.lane_pt[0] + s * c + r * sn, self.lane_pt[1] + s * sn - r * c

    def _odom_to_lane(self, x, y):
        c, sn = math.cos(self.lane_yaw), math.sin(self.lane_yaw)
        dx, dy = x - self.lane_pt[0], y - self.lane_pt[1]
        return dx * c + dy * sn, dx * sn - dy * c

    def on_white_line(self, car, dist_ahead, lateral_offset=0.0, lane_heading_rel=0.0):
        """카메라가 흰 가로선을 차 뒷차축 앞 dist_ahead [m]에서 봄.
        lateral_offset = 차가 차로 가운데보다 왼쪽이면 + [m], lane_heading_rel = 차 방향 대비 차로 방향 [rad] (차선 추종 값)"""
        x, y, yaw = car
        ly = yaw + lane_heading_rel
        # 차로 가운데 점 = 차 위치에서 차로 오른쪽으로 lateral_offset
        self.set_lane(x + lateral_offset * math.sin(ly), y - lateral_offset * math.cos(ly), ly)
        s_line, _ = self._odom_to_lane(x + dist_ahead * math.cos(yaw), y + dist_ahead * math.sin(yaw))
        c = self.c
        s_ctr = s_line + c['line_to_slot_x0'] + c['slot_w'] / 2
        r_ctr = c['lane_to_slot_y1'] + c['slot_d'] / 2
        self.cam = self._lane_to_odom(s_ctr, r_ctr)

    def on_lidar(self, pts_odom):
        """pts_odom: 옆 칸 후보 물체 가운데들(odom). 오른쪽 범위 안에서 거리가 neigh_pitch인 쌍을 찾음.
        LiDAR는 장애물의 차로 쪽 면을 보므로, 면 위치 + obst_half 로 깊이 방향 가운데를 보정."""
        if self.lane_yaw is None:
            return
        c = self.c
        cand = []
        for (x, y) in pts_odom:
            s, r = self._odom_to_lane(x, y)
            if c['lidar_search_right'][0] <= r <= c['lidar_search_right'][1]:
                cand.append((s, r))
        best = None
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                d = abs(cand[i][0] - cand[j][0])
                if abs(d - c['neigh_pitch']) < c['neigh_pitch_tol']:
                    err = abs(d - c['neigh_pitch'])
                    if best is None or err < best[0]:
                        best = (err, cand[i], cand[j])
        if best is None:
            return
        (_, a, b) = best
        # 두 장애물을 잇는 선이 차로와 나란하므로, 방향은 차로 기준(카메라·차 방향)이 아니라 이 선에서 얻음
        pa, pb = self._lane_to_odom(*a), self._lane_to_odom(*b)
        ux, uy = pb[0] - pa[0], pb[1] - pa[1]
        L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
        if ux * math.cos(self.lane_yaw) + uy * math.sin(self.lane_yaw) < 0:
            ux, uy = -ux, -uy
        nx, ny = uy, -ux                    # 차로 오른쪽(칸 깊이) 방향
        # 보이는 점은 장애물의 차로 쪽 면 → obst_half 만큼 깊이 방향으로 밀면 가운데
        new = ((pa[0] + pb[0]) / 2 + nx * c['obst_half'], (pa[1] + pb[1]) / 2 + ny * c['obst_half'])
        if self.lidar is None:
            self.lidar = new
        else:
            k = c['ema']
            self.lidar = (self.lidar[0] + k * (new[0] - self.lidar[0]), self.lidar[1] + k * (new[1] - self.lidar[1]))

    def slot_center(self):
        self.warn = ''
        if self.lidar is not None:
            if self.cam is not None and math.dist(self.lidar, self.cam) > self.c['cam_lidar_gate']:
                self.warn = 'camera/lidar disagree %.2f m' % math.dist(self.lidar, self.cam)
            return self.lidar, 'lidar'
        if self.cam is not None:
            return self.cam, 'camera'
        return None, 'none'


class ParkController:
    """칸 가운데로 차체 가운데를 보내는 폐루프 조향. 출력: (상태, 곡률 명령, 속도 명령, 남은 호 길이)"""

    def __init__(self, cfg, veh):
        """veh = tt02_common.vehicle.Vehicle (차체 가운데 위치, 좌우 최대 곡률)"""
        self.c = dict(DEFAULT_CFG)
        if cfg:
            self.c.update(cfg)
        self.c['body_center_ahead'] = veh.body_center_ahead
        self.k_left, self.k_right = veh.kappa_max(+1), veh.kappa_max(-1)
        self.est = SlotEstimatorV2(self.c) if self.c.get('slot_estimator', 'v1') == 'v2' else SlotEstimator(self.c)
        self.state = 'WAIT'
        self.kappa_hold = None
        self.yaw_end = None
        self._yaw_end_pred = None
        self.info = {}

    def activate(self):
        if self.state == 'WAIT':
            self.state = 'SEARCH'

    def entry_ok(self):
        """꺾기 시작 근거가 config entry_require 대로 모였는지 (v2 는 turn_ok 에서 둘의 일치까지 봄)"""
        req = self.c.get('entry_require', 'both'); cam, lid = self.est.cam is not None, self.est.lidar is not None
        return {'both': cam and lid, 'lidar': lid, 'camera': cam}.get(req, cam or lid)

    def _goal_rear(self, car, center):
        """차체 가운데가 center에 오도록 뒷차축 목표점.
        SEARCH 중엔 끝 방향을 원호 기하로 예측(반복 3번). 꺾기 시작한 뒤엔 그때 정한 끝 방향을 고정해야
        목표점이 차를 따라 움직이지 않아 제어가 안정됨."""
        b = self.c['body_center_ahead']
        if self.yaw_end is not None:
            return center[0] - b * math.cos(self.yaw_end), center[1] - b * math.sin(self.yaw_end)
        x, y, yaw = car
        gx, gy = center
        for _ in range(3):
            alpha = wrap(math.atan2(gy - y, gx - x) - yaw)
            yaw_end = yaw + 2 * alpha              # 현재 방향에 접하는 원이 목표점을 지날 때 끝 방향
            gx, gy = center[0] - b * math.cos(yaw_end), center[1] - b * math.sin(yaw_end)
        self._yaw_end_pred = yaw_end
        return gx, gy

    def _arc(self, car, goal):
        x, y, yaw = car
        dx, dy = goal[0] - x, goal[1] - y
        D = math.hypot(dx, dy)
        alpha = wrap(math.atan2(dy, dx) - yaw)
        if D < 1e-6:
            return 0.0, 0.0, 0.0
        kappa = 2 * math.sin(alpha) / D
        s = D if abs(alpha) < 1e-6 else D * alpha / math.sin(alpha)
        return kappa, s, alpha

    def step(self, car):
        """car = (x, y, yaw) 뒷차축 odom. 반환 dict: state, kappa(None이면 차선 추종이 조향), v(None이면 차선 추종 속도)"""
        c = self.c
        if self.state in ('WAIT', 'STOP'):
            return dict(state=self.state, kappa=None if self.state == 'WAIT' else 0.0,
                        v=None if self.state == 'WAIT' else 0.0)
        center, src = self.est.slot_center()
        if center is None:
            return dict(state=self.state, kappa=None, v=None, src=src)
        goal = self._goal_rear(car, center)
        kappa, s, alpha = self._arc(car, goal)
        self.info = dict(center=center, src=src, goal=goal, s_rem=s, kappa_req=kappa, warn=self.est.warn)
        if self.state == 'SEARCH':
            v2 = isinstance(self.est, SlotEstimatorV2)
            # [A] 칸이 차체 가운데보다 앞에 없으면(이미 옆·뒤) 그 칸으로는 못 들어감 -> LiDAR 칸 버리고 계속 찾기
            if v2 and c['require_ahead']:
                b = c['body_center_ahead']
                ahead = (center[0] - car[0] - b * math.cos(car[2])) * math.cos(car[2]) + (center[1] - car[1] - b * math.sin(car[2])) * math.sin(car[2])
                self.info['center_ahead'] = ahead
                if ahead <= c['stop_dist'] or abs(alpha) > math.pi / 2:
                    self.info['warn'] = 'slot not ahead (%.2f m): rejected, keep searching' % ahead
                    self.est.reject_lidar()
                    return dict(state='SEARCH', kappa=None, v=None, **self.info)
            # 칸이 오른쪽 앞에 있고, 필요한 곡률이 계획 곡률에 닿으면 꺾기 시작 (거리 상수 없이 기하로 판단)
            if alpha < 0 and -kappa >= 1.0 / c['r_plan'] and self.entry_ok() and (not v2 or self.est.turn_ok()):
                if v2:
                    self.est.freeze()
                self.state = 'TURN'
                self.yaw_end = self._yaw_end_pred       # 끝 방향 고정
                self.ol = dict(kappa=kappa, s=s, x=car[0], y=car[1], yaw=car[2], center=center, trav=0.0, last=car)
            else:
                return dict(state='SEARCH', kappa=None, v=None, **self.info)
        # TURN
        kl, kr = self.k_left, self.k_right          # 좌우 최대 곡률 (vehicle.yaml 조향 표 끝)
        if not c['closed_loop']:       # 비교용 열린 루프
            ol = self.ol
            ol['trav'] += math.dist(car[:2], ol['last'][:2]); ol['last'] = car
            rem = ol['s'] - ol['trav']
            if rem <= c['stop_dist']:
                self.state = 'STOP'
                return dict(state='STOP', kappa=ol['kappa'], v=0.0, **self.info)
            return dict(state='TURN', kappa=max(-kr, min(kl, ol['kappa'])),
                        v=min(c['v_turn'], math.sqrt(max(0.0, 2 * c['decel'] * (rem - c['stop_dist'])))), **self.info)
        # 정지 판단: 차체 가운데에서 본 칸 가운데가 차 진행 방향으로 얼마나 앞에 있나.
        # 이 값이 정지 거리 이하가 되면 정지 (칸 가운데를 차 옆에 둔 순간 = 가장 가까운 점)
        b = c['body_center_ahead']
        bc = (car[0] + b * math.cos(car[2]), car[1] + b * math.sin(car[2]))
        ahead = (center[0] - bc[0]) * math.cos(car[2]) + (center[1] - bc[1]) * math.sin(car[2])
        self.info['center_ahead'] = ahead
        if ahead <= c['stop_dist'] or abs(alpha) > math.pi / 2:
            self.state = 'STOP'
            return dict(state='STOP', kappa=self.kappa_hold or 0.0, v=0.0, **self.info)
        if s < c['freeze_dist'] and self.kappa_hold is not None:
            k_cmd = self.kappa_hold
        else:
            # 최대 조향으로도 모자라면(실제 반경이 더 큼) 끝까지 최대로 꺾고 가장 가까운 점에서 섬.
            # 차가 칸 안에서 어느 방향이든 들어가므로 이게 대부분 만점 [시뮬]. 그래서 여기서 멈추지 않음.
            self.info['saturated'] = kappa > kl or -kappa > kr
            k_cmd = max(-kr, min(kl, kappa))
            self.kappa_hold = k_cmd
        v = min(c['v_turn'], math.sqrt(max(0.0, 2 * c['decel'] * (ahead - c['stop_dist']))))
        return dict(state='TURN', kappa=k_cmd, v=v, **self.info)

    def path_points(self, car, n=15):
        """경로 노드 출력용: 지금 자세에서 목표까지 원호 점들 (x, y, yaw, 목표 속도). 마지막 점 속도 0."""
        if not self.info:
            return []
        x, y, yaw = car
        k = self.kappa_hold if self.kappa_hold is not None else self.info['kappa_req']
        s = self.info['s_rem']; pts = []
        for i in range(n + 1):
            t = s * i / n
            if abs(k) < 1e-6:
                px, py, pyaw = x + t * math.cos(yaw), y + t * math.sin(yaw), yaw
            else:
                pyaw = yaw + k * t
                px = x + (math.sin(pyaw) - math.sin(yaw)) / k
                py = y - (math.cos(pyaw) - math.cos(yaw)) / k
            rem = s - t
            v = min(self.c['v_turn'], math.sqrt(max(0.0, 2 * self.c['decel'] * max(0.0, rem - self.c['stop_dist']))))
            pts.append((px, py, pyaw, 0.0 if i == n else v))
        return pts


class SlotEstimatorV2:
    """12-04 고친 칸 추정 (결과_주차_1203저녁.md 9·10절). odom 에 고정된 관측을 쌓고 중앙값을 씀.
    - 칸 입구선(카메라, 차로와 나란한 흰 선): 차로 방향 + 칸 깊이의 기준. 'entry 좌표' u = 차로 진행 방향, w = 왼쪽(+, 차로 쪽).
      w = 0 은 입구선 가운데. 칸 가운데 w = -(line_w/2 + slot_d/2) [도면].
    - 카메라 가로선(stop_line 상자, 차로 안만): 칸 차로방향 = 가로선 u 중앙값 + line_to_slot_x0 + slot_w/2 [도면].
    - LiDAR 옆 칸 장애물 쌍: 칸 차로방향 = 쌍 가운데 u. 깊이는 입구선(있으면).
    - 둘 다 있으면 차로방향 차이 <= gate 일 때만 TURN 허용. 합친 칸 = 차로방향 역분산 가중 평균, 깊이 = 입구선.
    입구선을 아직 못 봤으면 예전 v1 방식(차선 추정 e0/psi0 로 만든 차로 기준)으로 대신 계산하고 src 에 표시.
    """

    def __init__(self, cfg):
        self.c = cfg
        self.v1 = SlotEstimator(cfg)            # 입구선 전 대체용·LiDAR 후보 창용 차로 기준 (lane_yaw, lane_pt)
        self.lines = []                         # 가로선 가운데 odom 점
        self.entries = []                       # (입구선 위 odom 점 x, y, 방향)
        self.pairs = []                         # 최근 LiDAR 쌍 (가운데 x, y, 면 깊이 쪽 정보)
        self.lidar_pair = None                  # 확인된 쌍: (mid_x, mid_y, ux, uy)
        self.frozen = None; self.entry_rej = 0
        self.warn = ''; self.dbg = {}
        self.gate = cfg['gate_k'] * math.hypot(cfg['sigma_cam'], cfg['sigma_lidar'])

    # ---- 예전 인터페이스 (park_run_node 가 씀) ----
    @property
    def lane_yaw(self):
        return self.v1.lane_yaw

    @property
    def lane_pt(self):
        return self.v1.lane_pt

    def set_lane(self, x, y, yaw):
        self.v1.set_lane(x, y, yaw)

    @property
    def cam(self):
        return self.cam_slot()

    @property
    def lidar(self):
        return self.lidar_slot()

    # ---- 입구선 ----
    def on_entry_line(self, car, a, b, x_lo, x_hi, lane_psi0=None, lane_e0=None):
        """차 기준 입구선 Y = a + b X (x_lo..x_hi 에서 보임). lane_psi0 (차선 추종의 차로 방향, 차 기준)가 있으면
        그 방향과 entry_prior_deg 안인 선만 받음 (비스듬히 보이는 칸 선을 입구선으로 잡지 않게)"""
        if self.frozen is not None:
            return
        if lane_psi0 is not None and abs(wrap(math.atan(b) - lane_psi0)) > math.radians(self.c['entry_prior_deg']):
            self.entry_rej += 1
            return
        if lane_e0 is not None:      # 차선 추종의 차로 가운데(e0)에서 오른쪽 lane_to_slot_y1 + 선폭/2 근처의 선만 (다른 선을 입구선으로 잡지 않게)
            if abs(a - (lane_e0 - self.c['lane_to_slot_y1'] - self.c['line_w'] / 2)) > self.c['entry_lane_tol']:
                self.entry_rej += 1
                return
        x, y, th = car; xm = (x_lo + x_hi) / 2; ym = a + b * xm
        px, py = x + xm * math.cos(th) - ym * math.sin(th), y + xm * math.sin(th) + ym * math.cos(th)
        yaw = wrap(th + math.atan(b))
        F = self.entry_frame()
        if F is not None:        # 이미 잡은 입구선과 같은 선인지 (차가 지나가며 다른 흰 선을 잡는 것을 막음)
            if abs(self._to_uw(F, px, py)[1]) > self.c['entry_gate'] or abs(wrap(yaw - F[2])) > math.radians(self.c['entry_gate_deg']):
                self.entry_rej += 1
                return
        self.entries.append((px, py, yaw))
        del self.entries[:-self.c['entry_keep']]

    def entry_frame(self):
        """(원점 x, y, 방향) 또는 None. 방향 = 관측 방향 중앙값, 원점 = 첫 관측 점을 입구선 위로 옮긴 점(수직 거리 중앙값)"""
        E = self.entries
        if len(E) < self.c['entry_min_obs']:
            return None
        ref = E[0][2]
        yaw = ref + float(np.median([wrap(e[2] - ref) for e in E]))
        P = np.array([e[:2] for e in E])
        along = P @ np.array([math.cos(yaw), math.sin(yaw)])
        if along.max() - along.min() >= self.c['entry_fit_len']:
            # 차가 달리며 쌓은 입구선 점들로 직선 맞춤 (한 장에서 보이는 0.8 m 선의 방향은 ±3° 흔들림 -> 3 m 앞 칸에서 15 cm [측정 12-03])
            m = P.mean(0); w, V = np.linalg.eigh(np.cov((P - m).T)); d = V[:, 1]
            if d[0] * math.cos(yaw) + d[1] * math.sin(yaw) < 0:
                d = -d
            return float(m[0]), float(m[1]), math.atan2(d[1], d[0])
        nx, ny = -math.sin(yaw), math.cos(yaw)
        bx, by = E[0][0], E[0][1]
        off = float(np.median([(e[0] - bx) * nx + (e[1] - by) * ny for e in E]))
        return bx + off * nx, by + off * ny, yaw

    def _to_uw(self, F, x, y):
        dx, dy = x - F[0], y - F[1]; c, s = math.cos(F[2]), math.sin(F[2])
        return dx * c + dy * s, -dx * s + dy * c

    def _from_uw(self, F, u, w):
        c, s = math.cos(F[2]), math.sin(F[2])
        return F[0] + u * c - w * s, F[1] + u * s + w * c

    def depth_w(self):
        return -(self.c['line_w'] / 2 + self.c['slot_d'] / 2)

    # ---- 카메라 가로선 ----
    def on_line_cands(self, car, cands, lane_e0, lane_psi0, lane_good):
        """cands: [[X, Y, X아래, X위, 점수], ...] 차 기준. 차로 안·납작한 것만, 가까운 것 하나를 관측으로"""
        if self.frozen is not None:
            return 0
        c = self.c; x, y, th = car; F = self.entry_frame(); keep = []
        for X, Y, Xn, Xf, sc in cands:
            if not (c['white_line_min'] <= X <= c['white_line_max']):
                continue
            if Xf - Xn > c['stop_line_max_extent']:
                continue
            px, py = x + X * math.cos(th) - Y * math.sin(th), y + X * math.sin(th) + Y * math.cos(th)
            if c['cam_corridor']:
                if F is not None:                                    # 입구선 왼쪽(차로 쪽)이고 차로 폭 안
                    w = self._to_uw(F, px, py)[1]
                    if not (0.0 < w <= c['line_w'] / 2 + 2 * c['lane_to_slot_y1']):
                        continue
                else:
                    if not lane_good:
                        continue
                    yc = lane_e0 + X * math.tan(lane_psi0)           # 그 앞 거리에서 차로 가운데 옆 위치 (차 기준, 왼쪽 +)
                    if abs(Y - yc) > c['lane_to_slot_y1']:
                        continue
            keep.append((X, px, py))
        if not keep:
            return 0
        X, px, py = min(keep)                                         # 가장 가까운 것 (투영이 가장 정확)
        if c['cam_continuous'] or not self.lines:
            self.lines.append((px, py))
        return 1

    def cam_slot(self):
        if len(self.lines) < self.c['cam_min_obs']:
            return None
        F = self.entry_frame() if self.c['cam_depth_from_entry'] else None
        if F is None:                                                 # 입구선 전: 예전 방식 (차선 추정 기준)
            if self.v1.lane_yaw is None:
                return None
            s_line = float(np.median([self.v1._odom_to_lane(px, py)[0] for px, py in self.lines]))
            c = self.c
            return self.v1._lane_to_odom(s_line + c['line_to_slot_x0'] + c['slot_w'] / 2, c['lane_to_slot_y1'] + c['slot_d'] / 2)
        u_line = float(np.median([self._to_uw(F, px, py)[0] for px, py in self.lines]))
        return self._from_uw(F, u_line + self.c['line_to_slot_x0'] + self.c['slot_w'] / 2, self.depth_w())

    # ---- LiDAR ----
    def reject_lidar(self):
        self.pairs = []; self.lidar_pair = None; self.v1.lidar = None

    def on_lidar(self, pts_odom, car=None):
        if self.frozen is not None:
            return
        c = self.c
        if c['lidar_near_exclude'] and car is not None:
            lx, ly = car[0] + c['lidar_x'] * math.cos(car[2]), car[1] + c['lidar_x'] * math.sin(car[2])
            pts_odom = [p for p in pts_odom if math.hypot(p[0] - lx, p[1] - ly) >= c['lidar_near_r']]
        F = self.entry_frame()
        if F is not None:                                             # 입구선 기준 창: 입구선부터 칸 깊이(+선폭) 안쪽
            cand = [(self._to_uw(F, *p)[0], p) for p in pts_odom
                    if -(c['slot_d'] + 2 * c['line_w']) <= self._to_uw(F, *p)[1] <= c['neigh_pitch_tol']]
        elif self.v1.lane_yaw is not None:
            cand = [(self.v1._odom_to_lane(*p)[0], p) for p in pts_odom
                    if c['lidar_search_right'][0] <= self.v1._odom_to_lane(*p)[1] <= c['lidar_search_right'][1]]
        else:
            return
        best = None
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                err = abs(abs(cand[i][0] - cand[j][0]) - c['neigh_pitch'])
                if err < c['neigh_pitch_tol'] and (best is None or err < best[0]):
                    best = (err, cand[i][1], cand[j][1])
        if best is None:
            if c['lidar_confirm']:
                self.pairs = []                                       # 연속이 끊김
            return
        _, pa, pb = best
        mid = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
        ux, uy = pb[0] - pa[0], pb[1] - pa[1]; L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
        ref = F[2] if F is not None else self.v1.lane_yaw
        if ux * math.cos(ref) + uy * math.sin(ref) < 0:
            ux, uy = -ux, -uy
        self.pairs.append((mid, (ux, uy)))
        if not c['lidar_confirm']:
            self.lidar_pair = (mid, (ux, uy)); return
        n = c['lidar_confirm_n']; P = self.pairs[-n:]
        if len(P) >= n and max(math.dist(p[0], P[-1][0]) for p in P) <= c['obst_half']:
            mx = float(np.mean([p[0][0] for p in P])); my = float(np.mean([p[0][1] for p in P]))
            self.lidar_pair = ((mx, my), P[-1][1])
        del self.pairs[:-n]

    def lidar_slot(self):
        if self.lidar_pair is None:
            return None
        (mx, my), (ux, uy) = self.lidar_pair
        F = self.entry_frame() if self.c['lidar_depth_from_entry'] else None
        if F is not None:
            return self._from_uw(F, self._to_uw(F, mx, my)[0], self.depth_w())
        nx, ny = uy, -ux                                              # 예전: 보이는 면 + obst_half
        return mx + nx * self.c['obst_half'], my + ny * self.c['obst_half']

    # ---- 합치기·검산 ----
    def _along(self, p):
        F = self.entry_frame()
        if F is not None:
            return self._to_uw(F, *p)[0]
        if self.v1.lane_yaw is not None:
            return self.v1._odom_to_lane(*p)[0]
        return None

    def agree(self):
        cam, lid = self.cam_slot(), self.lidar_slot()
        if cam is None or lid is None:
            return None
        ac, al = self._along(cam), self._along(lid)
        d = abs(ac - al) if ac is not None else math.dist(cam, lid)
        if not self.c['lidar_depth_from_entry'] or self.entry_frame() is None:
            d = max(d, math.dist(cam, lid))                          # 깊이 기준이 다르면 거리 전체로
        return d

    def slot_center(self):
        self.warn = ''
        if self.frozen is not None:
            return self.frozen
        cam, lid = self.cam_slot(), self.lidar_slot()
        d = self.agree()
        self.dbg = dict(cam=cam, lidar=lid, diff=d, gate=self.gate, n_line=len(self.lines), n_entry=len(self.entries),
                        entry=self.entry_frame() is not None)
        if cam is not None and lid is not None:
            if d > self.gate:
                self.warn = 'camera/lidar disagree %.2f m > gate %.2f' % (d, self.gate)
            wc, wl = 1 / self.c['sigma_cam'] ** 2, 1 / self.c['sigma_lidar'] ** 2
            F = self.entry_frame()
            if F is not None and self.c['lidar_depth_from_entry']:
                u = (wc * self._along(cam) + wl * self._along(lid)) / (wc + wl)
                return self._from_uw(F, u, self.depth_w()), 'fused'
            return ((wc * cam[0] + wl * lid[0]) / (wc + wl), (wc * cam[1] + wl * lid[1]) / (wc + wl)), 'fused'
        if lid is not None:
            return lid, 'lidar'
        if cam is not None:
            return cam, 'camera'
        return None, 'none'

    def turn_ok(self):
        """꺾기 시작해도 되는지: entry_require 근거 + (cam_lidar_check 면) 두 칸이 문턱 안.
        도균 12-04 'LiDAR 기준 + 카메라 검산' = entry_require: lidar -> LiDAR 칸만 있으면 TURN 가능,
        카메라 칸도 있으면 차로방향 차이가 문턱 안일 때만 (넘으면 TURN 안 하고 계속 다시 잼)"""
        req = self.c.get('entry_require', 'both')
        cam, lid = self.cam_slot(), self.lidar_slot()
        if req == 'both' and (cam is None or lid is None):
            return False
        if self.c['cam_lidar_check'] and cam is not None and lid is not None and self.agree() > self.gate:
            return False
        return True

    def freeze(self):
        """TURN 시작: 칸을 그 자리(odom)에 고정 (꺾는 동안 카메라가 다른 선을 볼 수 있음)"""
        self.frozen = self.slot_center()
