"""회피·주차 노드 공통: 엔코더 거리, 스캔 -> 차 기준 점, 차선 추정값 읽기. 2026-12-01."""
import math
import numpy as np


class EncDist:
    """/encoder/hz [hz, 마지막 에지 후 s, 누적 카운트] -> 이번에 간 거리 [m]. 1 카운트 = k0 [m] (11-30 쿼드러처 0.000868 [측정])."""

    def __init__(self, k0, max_step=0.2):
        self.k0, self.max_step = k0, max_step
        self.c_prev = None

    def step(self, count):
        if self.c_prev is None or count < self.c_prev:
            self.c_prev = count
            return 0.0
        ds = (count - self.c_prev) * self.k0
        self.c_prev = count
        return ds if ds < self.max_step else 0.0      # 튀는 값은 버림


def scan_xy(msg, lidar_x, yaw_offset, self_r, r_max):
    """LaserScan -> 뒷축 기준 (x 앞, y 왼쪽) 점. 차 자기 몸(LiDAR에서 self_r 이내)과 r_max 밖은 버림."""
    r = np.asarray(msg.ranges, float)
    a = msg.angle_min + np.arange(len(r)) * msg.angle_increment + yaw_offset
    ok = np.isfinite(r) & (r > max(msg.range_min, self_r)) & (r < r_max)
    r, a = r[ok], a[ok]
    return np.c_[lidar_x + r * np.cos(a), r * np.sin(a)]


def to_frame(P, pose):
    """차 기준 점 P(N,2) -> pose=(x, y, 방향) 좌표계"""
    x, y, th = pose; c, s = math.cos(th), math.sin(th)
    return np.c_[x + P[:, 0] * c - P[:, 1] * s, y + P[:, 0] * s + P[:, 1] * c]


class LaneObs:
    """/lane_follow/debug = [e0, psi0, k0, k1, k_far, Ld, mode_code, v_enc, v_set]
    e0 = 차 기준 차로 가운데 옆 위치 (왼쪽 +) [m], psi0 = 차 방향 대비 차로 방향 (왼쪽 +) [rad].
    mode_code 1 두 선 / 2 왼쪽만 / 3 오른쪽만 = 쓸 만함, 0 시작 / 4 유지 / 5 놓침 = 안 씀."""

    def __init__(self):
        self.e0 = 0.0; self.psi0 = 0.0; self.mode = 0; self.t = -1e9

    def update(self, data, t):
        if len(data) >= 7:
            self.e0, self.psi0, self.mode, self.t = float(data[0]), float(data[1]), int(data[6]), t

    def good(self, t, timeout):
        return self.mode in (1, 2, 3) and t - self.t < timeout


class OdomFollow:
    """/odom (LiDAR 위치 노드) 를 노드 자신의 좌표계로 옮겨 씀 (12-03). anchor() 순간의 내 자세 = 그때 odom 자세로 맞춤.
    fresh 가 아니면(끊김) 호출하는 쪽이 엔코더로 대신 계산하고, 다시 들어오면 그 자리에서 anchor 를 새로 잡음."""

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
