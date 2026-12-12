"""회피 시작 때 '차선이 어느 방향인가' 추정 (12-04 도균 선택 A+B).

왜: 12-03 저녁 회피 5회 모두, 회피 좌표를 '시작 순간 차가 향한 방향'으로 잡아서 실제 차선보다 +3~+21° 틀어졌고
    (LiDAR 벽 방향·카메라 선 두 근거가 1~6° 안에서 일치), 그 비스듬한 경계를 지키다 왼쪽 노란선 밖으로 나감.
    결과 문서: /mnt/project-files/avoid_prep_1204/결과_회피책상준비_1204.md
A  LiDAR: 스캔마다 '차 방향에서 max_dev_deg 안으로 놓인 가장 긴 직선(벽)' 방향을 odom 좌표로 모아 최근 window_s 중앙값.
   가정: 회피 구간 옆 벽이 트랙 직선과 평행 (12-02 수동 녹화: 차선과 벽 0.5~1.5°) -> 다른 장소면 다시 확인.
B  카메라: /lane_follow/debug 의 psi0 를 odom 좌표 차선 방향 = (그때 odom 방향 - psi0) 로 바꿔 최근 window_s 중앙값.
   부호: 12-03 녹화 5개에서 psi0 는 '차가 차선보다 왼쪽으로 틀어지면 +' (= 차 기준 차선 방향은 -psi0).
   LaneObs 주석과 avoid_node 옛 사용(-psi0 를 차 방향으로 씀)은 이와 반대였음.
판단: A·B 둘 다 있고 차이가 agree_deg 이하면 A 를 씀. 아니면 '보류' (회피 시작을 미룸).
ROS 없이 돌아가는 순수 계산 (책상 재생·시험에서 그대로 씀).
"""
import math
from collections import deque

import numpy as np

DEFAULT_CFG = dict(
    recheck_now=True,     # 보관한 벽도 사용 시점의 차 방향 기준으로 판정
    window_s=1.0,         # 이 시간 동안의 값을 모아 중앙값
    max_dev_deg=35.0,     # 차 방향과 이 각도 안의 직선만 벽 후보 (옆 벽 90° 는 버림). 12-03 틀어짐 최대 21°
    wall_min_len=1.5,     # 벽으로 인정할 직선 길이 [m] (상자 20~30 cm, 상자 셋 한 줄도 1 m 안쪽)
    wall_min_pts=40,      # 직선 위 점 수
    wall_tol=0.02,        # 직선에서 이 안이면 같은 직선 [m]
    wall_min_range=0.5,   # LiDAR 원점에서 이보다 가까운 점은 안 씀
    wall_tries=80,
    min_wall_n=3,         # 창 안 벽 값이 이 개수 이상이어야 씀 (LiDAR 10 Hz -> 1 s 에 10개)
    min_cam_n=8,          # 창 안 카메라 값 개수 (12-03: 1 s 에 15~27개, 차선 모드 1·2·3 만)
    cam_max_deg=40.0,     # |psi0| 가 이보다 크면 버림 (12-02 회피 녹화 최대 60° 튐)
    agree_deg=8.0,        # A·B 차이가 이 이하면 시작
)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def wall_dir(P, c, rng):
    """차 기준 점 P (N,2) 에서 차 방향 ±max_dev 안의 가장 긴 직선. (방향 rad [-pi/2, pi/2], 점 수, 길이) 또는 None"""
    Q = P[np.hypot(P[:, 0], P[:, 1]) > c['wall_min_range']]
    if len(Q) < c['wall_min_pts']:
        return None
    tmax = math.tan(math.radians(c['max_dev_deg']))
    best = None; bn = 0
    for _ in range(int(c['wall_tries'])):
        i, j = rng.choice(len(Q), 2, replace=False)
        d = Q[j] - Q[i]
        if abs(d[0]) < 0.3 or abs(d[1]) > tmax * abs(d[0]):
            continue                              # 너무 짧거나 차 방향에서 많이 벗어난 두 점
        L = math.hypot(d[0], d[1])
        nrm = np.array([-d[1], d[0]]) / L
        inl = np.abs((Q - Q[i]) @ nrm) < c['wall_tol']
        k = int(inl.sum())
        if k > bn:
            bn, best = k, inl
    if best is None or bn < c['wall_min_pts']:
        return None
    R = Q[best]; ctr = R.mean(0)
    _, _, vt = np.linalg.svd(R - ctr, full_matrices=False)
    u = vt[0]
    if u[0] < 0:
        u = -u
    a = math.atan2(u[1], u[0])
    if abs(a) > math.radians(c['max_dev_deg']):
        return None
    t = (R - ctr) @ u
    L = float(t.max() - t.min())
    if L < c['wall_min_len']:
        return None
    return a, bn, L


class LaneHeading:
    """odom 좌표의 차선 방향을 LiDAR 벽(A)·카메라(B)로 따로 모아 두고, 회피 시작 순간 차 기준 차선 방향을 냄."""

    def __init__(self, cfg=None):
        self.c = dict(DEFAULT_CFG)
        if cfg:
            self.c.update(cfg)
        self.rng = np.random.default_rng(0)
        self.wall = deque()      # (t, odom 차선 방향, 점 수, 길이)
        self.cam = deque()       # (t, odom 차선 방향)

    def _trim(self, q, t):
        while q and q[0][0] < t - self.c['window_s']:
            q.popleft()

    def add_scan(self, t, yaw, P):
        """yaw = 그 스캔 때 odom 방향. 벽을 찾으면 그 odom 방향을 넣음"""
        r = wall_dir(P, self.c, self.rng)
        if r is not None:
            self.wall.append((t, wrap(yaw + r[0]), r[1], r[2]))
        self._trim(self.wall, t)
        return r

    def add_cam(self, t, yaw, psi0):
        """psi0 = 차가 차선보다 왼쪽으로 틀어진 각 (왼쪽 +). 차선 odom 방향 = yaw - psi0"""
        if abs(psi0) <= math.radians(self.c['cam_max_deg']):
            self.cam.append((t, wrap(yaw - psi0)))
        self._trim(self.cam, t)

    @staticmethod
    def _median_rel(vals, yaw):
        """odom 방향 값들을 지금 차 방향 기준(차 기준 차선 방향)으로 바꿔 중앙값"""
        return float(np.median([wrap(v - yaw) for v in vals]))

    def estimate(self, t, yaw):
        """지금 차 기준 차선 방향(왼쪽 +, rad). 반환 dict:
        ok      True 면 lane_rel 을 씀
        lane_rel 차 기준 차선 방향 (A 값). 회피 좌표에서 차 방향 = -lane_rel
        wall, cam, n_wall, n_cam, diff (도), why"""
        self._trim(self.wall, t); self._trim(self.cam, t)
        # 각 표본을 현재 차 기준으로 다시 검사한다. 코너 이전 벽이 표결에 남지 않게 한다.
        limit = math.radians(self.c['max_dev_deg'])
        valid = [w[1] for w in self.wall if not self.c['recheck_now'] or abs(wrap(w[1] - yaw)) <= limit]
        out = dict(ok=False, lane_rel=None, wall=None, cam=None, n_wall=len(valid), n_cam=len(self.cam), diff=None, why='')
        if len(valid) >= self.c['min_wall_n']:
            out['wall'] = self._median_rel(valid, yaw)
        if len(self.cam) >= self.c['min_cam_n']:
            out['cam'] = self._median_rel([w[1] for w in self.cam], yaw)
        if out['wall'] is None:
            out['why'] = f"벽 없음 ({len(valid)}개)"
        elif out['cam'] is None:
            out['why'] = f"카메라 값 부족 ({len(self.cam)}개)"
        else:
            out['diff'] = math.degrees(wrap(out['wall'] - out['cam']))
            if abs(out['diff']) <= self.c['agree_deg']:
                out['ok'] = True; out['lane_rel'] = out['wall']; out['why'] = '벽·카메라 일치'
            else:
                out['why'] = f"벽·카메라 {out['diff']:+.1f}° 차이"
        return out

    def fallback(self, t, yaw):
        """보류가 hold_max_s 넘었을 때: 벽 > 카메라 > 차 방향(옛 방식) 순"""
        e = self.estimate(t, yaw)
        if e['wall'] is not None:
            return e['wall'], '벽'
        if e['cam'] is not None:
            return e['cam'], '카메라'
        return 0.0, '차 방향'
