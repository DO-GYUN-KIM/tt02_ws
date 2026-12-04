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
        self.est = SlotEstimator(self.c)
        self.state = 'WAIT'
        self.kappa_hold = None
        self.yaw_end = None
        self._yaw_end_pred = None
        self.info = {}

    def activate(self):
        if self.state == 'WAIT':
            self.state = 'SEARCH'

    def entry_ok(self):
        """꺾기 시작 근거가 config entry_require 대로 모였는지"""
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
            # 칸이 오른쪽 앞에 있고, 필요한 곡률이 계획 곡률에 닿으면 꺾기 시작 (거리 상수 없이 기하로 판단)
            if alpha < 0 and -kappa >= 1.0 / c['r_plan'] and self.entry_ok():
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
