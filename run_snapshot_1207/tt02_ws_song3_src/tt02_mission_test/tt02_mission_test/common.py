"""회피·주차 노드 공통: 차선 추정값 읽기, /odom 이어 붙이기. 2026-12-01.
12-04: 엔코더 거리·스캔 변환은 tt02_common(encoder, geom) 한 곳으로 옮김."""
import math
import numpy as np


class LaneObs:
    """/lane_follow/debug = [e0, psi0, k0, k1, k_far, Ld, mode_code, v_enc, v_set]
    e0 = 차 기준 차로 가운데 옆 위치 (왼쪽 +) [m], psi0 [rad].
    psi0 부호 (12-04 측정, 12-03 회피 녹화 5개를 LiDAR 벽 방향과 비교): 차가 차선보다 왼쪽으로 틀어지면 + (차 기준 차선 방향 = -psi0).
    예전 주석은 '차 방향 대비 차로 방향 왼쪽 +' 로 반대였음. avoid_node 의 lane_fix 방향 보정(-psi0 를 차 방향으로 씀)은 옛 부호 그대로 (지금 꺼짐).
    mode_code 1 두 선 / 2 왼쪽만 / 3 오른쪽만 = 쓸 만함, 0 시작 / 4 유지 / 5 놓침 = 안 씀."""

    def __init__(self):
        self.e0 = 0.0; self.psi0 = 0.0; self.mode = 0; self.t = -1e9
        self.lp = (0.0, 0.0, 0.0, 0.0)   # 12-08: 차로 가운데 곡선 [e0, psi0, k0, k1] 전체 (회피 시작 띠를 차선 따라 휘게)

    def update(self, data, t):
        if len(data) >= 7:
            self.e0, self.psi0, self.mode, self.t = float(data[0]), float(data[1]), int(data[6]), t
            self.lp = tuple(float(x) for x in data[:4])

    def good(self, t, timeout):
        return self.mode in (1, 2, 3) and t - self.t < timeout


class OdomFollow:
    """/odom (LiDAR 위치 노드) 를 노드 자신의 좌표계로 옮겨 씀 (12-03). anchor() 순간의 내 자세 = 그때 odom 자세로 맞춤.
    끊기면(fresh 아님) MissionNode 가 속도 0 (12-04: 엔코더 대신 계산 없앰), 다시 들어오면 그 자리에서 anchor 를 새로 잡음."""

    def __init__(self, timeout=0.3):
        self.timeout = timeout; self.o = None; self.t = -1e9; self.o0 = None; self.p0 = None

    def update(self, x, y, yaw, t):
        self.o = (x, y, yaw); self.t = t

    def fresh(self, t):
        return self.o is not None and t - self.t < self.timeout

    def anchor(self, pose):
        self.o0 = self.o; self.p0 = tuple(pose)

    def pose(self):
        """anchor 이후 odom 이동을 내 좌표계 자세로"""
        x0, y0, a0 = self.o0; x, y, a = self.o; s0, d0, th0 = self.p0
        dx, dy = x - x0, y - y0
        r = th0 - a0; c, s = math.cos(r), math.sin(r)
        return [s0 + c * dx - s * dy, d0 + s * dx + c * dy, th0 + math.atan2(math.sin(a - a0), math.cos(a - a0))]

    def shift(self, dd=0.0, dth=0.0):
        """카메라 차선 보정 등으로 내 자세를 옮길 때 anchor 쪽을 같이 옮김"""
        if self.p0 is not None:
            self.p0 = (self.p0[0], self.p0[1] + dd, self.p0[2] + dth)


def cluster_centroids(pts, gap, min_pts, max_size):
    """이웃 점 간격 gap 보다 멀면 다른 물체. 점 min_pts 이상, 양 끝 거리 max_size 이하 물체의 가운데 (park_run_node 에서 옮김 12-04)"""
    clusters, cur = [], []
    for pt in pts:
        if cur and math.dist(pt, cur[-1]) > gap:
            clusters.append(cur); cur = []
        cur.append(pt)
    if cur:
        clusters.append(cur)
    return [tuple(np.mean(c, 0)) for c in clusters if len(c) >= min_pts and math.dist(c[0], c[-1]) <= max_size]
