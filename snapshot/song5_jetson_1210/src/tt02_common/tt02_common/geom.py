"""스캔·좌표 변환 한 곳 (회피·주차·lidar_odom 공통). 차 기준 = 뒷축 가운데, x 앞, y 왼쪽 [m]."""
import math
import numpy as np


def scan_xy(msg, veh, r_max, self_r=None):
    """LaserScan -> 뒷축 기준 점 (N,2). 차 자기 몸(vehicle.lidar_self_r 이내)과 r_max 밖은 버림.
    self_r: 분석 도구가 차체 가까이까지 볼 때만 따로 줌 (노드는 안 씀)."""
    r = np.asarray(msg.ranges, float)
    a = msg.angle_min + np.arange(len(r)) * msg.angle_increment + veh.lidar_yaw
    sr = veh.lidar_self_r if self_r is None else self_r
    ok = np.isfinite(r) & (r > max(msg.range_min, sr)) & (r < r_max)
    r, a = r[ok], a[ok]
    return np.c_[veh.lidar_x + r * np.cos(a), veh.lidar_y + r * np.sin(a)]


def to_frame(P, pose):
    """차 기준 점 P(N,2) -> pose=(x, y, 방향) 좌표계"""
    x, y, th = pose; c, s = math.cos(th), math.sin(th)
    return np.c_[x + P[:, 0] * c - P[:, 1] * s, y + P[:, 0] * s + P[:, 1] * c]
