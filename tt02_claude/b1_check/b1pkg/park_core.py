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
    obst_half=0.15,              # 옆 칸 장애물 반 크기 [m] (가정, 실측 후 교체)
    # --- 차 (CAD) ---
    body_center_ahead=0.13475,   # 뒷차축 → 차체 가운데, 앞으로 [m] ((0.3225-0.053)/2)
    r_min=0.74,                  # 최소 회전반경, 뒷차축 [m] (11-24 bag)
    # --- 계획·제어 ---
    r_plan=0.85,                 # 꺾기 시작 곡률 반경 [m]. r_min보다 크게 두어 폐루프가 더 꺾을 여유를 남김
    v_turn=0.30,                 # 꺾는 동안 속도 [m/s]
    decel=0.6,                   # 정지 앞 감속도 [m/s^2]
    stop_dist=0.02,              # 속도 0 명령 뒤 차가 더 가는 거리 [m] (정지 거리 시험으로 교체)
    closed_loop=True,            # False면 비교용 열린 루프: 꺾기 시작할 때 정한 원호와 길이를 그대로 감
    freeze_dist=0.12,            # 남은 호가 이보다 짧으면 곡률을 고정 (목표점 가까이서 식이 불안정해지므로)
    # --- 센서 융합 ---
    cam_lidar_gate=0.15,         # 카메라와 LiDAR 칸 위치가 이보다 다르면 LiDAR를 믿고 경고 [m]
    ema=0.5,                     # LiDAR 칸 위치 갱신 비율 (새 값 비중)
    lidar_search_right=(0.10, 1.30),   # 차로 가운데에서 오른쪽 이 범위 안 물체만 옆 칸 후보 [m] (넓게: 방향은 쌍에서 얻음)
    # --- B1 (12-02 도균 선택): 칸 앞뒤 = 두 물체 사이 빈 공간 가운데, 깊이 = 가까운 물체의 차로 쪽 면 + 칸 깊이 절반 ---
    lidar_mode='gap',            # gap = B1 / centroid = 12-01 방식 (비교용)
    lidar_face_r=(0.12, 0.55),   # 차로 가운데 -> 옆 칸 물체 차로 쪽 면, 이 범위만 인정 [m]. 12-01 녹화: 0.21~0.38 [계산]. 벽·2행 물체(1.0 m 이상) 제외
    lidar_body_r=0.35,           # 면 뒤로 물체 몸통이 있는 깊이 [m] (상자 깊이 약 0.33 [계산])
    lidar_split=0.20,            # 띠 안 점의 앞뒤 간격이 이보다 크면 다른 물체 [m] (상자 조각 사이 < 0.15, 칸 빈 공간 약 0.75)
    lidar_min_pts=4,
    lidar_gap=(0.55, 1.00),      # 두 물체 사이 빈 공간 폭 허용 [m]. 12-01 녹화 0.75~0.82 [계산]. 가운데값 0.775에 가장 가까운 쌍을 씀
    lidar_jump_max=0.15,         # 한 번 잡은 칸이 이보다 크게 튀면 그 스캔은 무시 [m]. 12-02 143627: 1.0 s 뒤 0.9 m 튐 -> 즉시 STOP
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
        self.jumps = 0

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

    def on_lidar_points(self, pts_odom):
        """B1. pts_odom: 이번 스캔 점 전체(odom). 차로 기준 (앞뒤 s, 오른쪽 r)로 바꿔
        옆 칸 띠(r = lidar_face_r[0] ~ lidar_face_r[1] + lidar_body_r) 안의 점만 s 순서로 늘어놓고,
        s 간격이 lidar_split 보다 크면 다른 물체로 나눔 (상자 한 개가 여러 조각으로 잡히는 문제 해결).
        빈 공간이 칸 폭 정도인 이웃 물체 쌍의 빈 공간 가운데를 칸 앞뒤로, 가까운 물체 면 + 칸 깊이 절반을 칸 깊이로 씀."""
        if self.lane_yaw is None:
            return
        c = self.c
        lo, hi = c['lidar_face_r'][0], c['lidar_face_r'][1] + c['lidar_body_r']
        band = sorted(sr for sr in (self._odom_to_lane(x, y) for (x, y) in pts_odom) if lo <= sr[1] <= hi)
        objs, cur = [], []
        for sr in band:
            if cur and sr[0] - cur[-1][0] > c['lidar_split']:
                objs.append(cur); cur = []
            cur.append(sr)
        if cur:
            objs.append(cur)
        objs = [(o[0][0], o[-1][0], min(r for _, r in o)) for o in objs if len(o) >= c['lidar_min_pts']]
        objs = [o for o in objs if o[2] <= c['lidar_face_r'][1]]      # 차로 쪽 면이 띠 안쪽에 있는 것만
        best = None
        for i in range(len(objs) - 1):                                  # 이웃한 두 물체만 (사이에 다른 물체 없음)
            a, b = objs[i], objs[i + 1]
            gap = b[0] - a[1]
            if c['lidar_gap'][0] <= gap <= c['lidar_gap'][1]:
                err = abs(gap - sum(c['lidar_gap']) / 2)
                if best is None or err < best[0]:
                    best = (err, a, b)
        if best is None:
            return
        _, a, b = best
        s_ctr = (a[1] + b[0]) / 2
        r_ctr = min(a[2], b[2]) + c['slot_d'] / 2       # 물체가 입구 선에 붙어 있음 [12-01 녹화]. 가까운 면 = 입구
        new = self._lane_to_odom(s_ctr, r_ctr)
        if self.lidar is None:
            self.lidar = new
        elif math.dist(new, self.lidar) > c['lidar_jump_max']:
            self.jumps += 1                               # 다른 쌍으로 갈아탄 것 -> 무시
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

    def __init__(self, cfg=None):
        self.c = dict(DEFAULT_CFG)
        if cfg:
            self.c.update(cfg)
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
        kmax = 1.0 / c['r_min']
        if not c['closed_loop']:       # 비교용 열린 루프
            ol = self.ol
            ol['trav'] += math.dist(car[:2], ol['last'][:2]); ol['last'] = car
            rem = ol['s'] - ol['trav']
            if rem <= c['stop_dist']:
                self.state = 'STOP'
                return dict(state='STOP', kappa=ol['kappa'], v=0.0, **self.info)
            return dict(state='TURN', kappa=max(-kmax, min(kmax, ol['kappa'])),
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
            self.info['saturated'] = abs(kappa) > kmax
            k_cmd = max(-kmax, min(kmax, kappa))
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
