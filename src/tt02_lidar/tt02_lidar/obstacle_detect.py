"""LiDAR 점(차체 좌표)에서 차로별 장애물 판정. ROS 없이 numpy만 쓴다.

차는 흰선 하나 위를 달리고 옆 흰선은 line_gap 만큼 옆에 있다 (노랑-20-흰-30-흰-20-노랑).
그래서 복도(차로 띠) 3개를 본다: 내 복도(y=0), 왼쪽 복도(y=+gap), 오른쪽 복도(y=-gap).
- ahead: 각 복도에서 차 앞(x > x_front)에 있는 가장 가까운 덩어리까지 거리
- beside: 각 복도에서 차 옆 창(x_back < x < beside_front)에 점이 있는지 (상자를 옆으로 지나는 중인지)
복도는 차 정면으로 곧게 뻗은 직사각형이라 커브에서는 트랙 밖을 가리킨다. 직선에서만 쓴다 (mission이 막음).

좌표: x 전방, y 좌측 (m), 원점은 LiDAR. LiDAR에서 앞범퍼/뒷범퍼까지 거리는 미측정이라 파라미터.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Corridor:
    x: float = -1.0        # 앞쪽 가장 가까운 덩어리까지 거리 (m), 없으면 -1
    y: float = 0.0         # 그 덩어리의 횡위치 (중앙값)
    width: float = 0.0
    n: int = 0             # 그 덩어리 점 개수
    beside: bool = False   # 옆 창에 점이 min_points 이상


def nearest_cluster(x, y, min_points, gap_m):
    """x로 정렬해 가장 가까운 점부터 gap_m 안으로 이어지는 점들을 한 덩어리로 본다.
    덩어리 점이 min_points보다 적으면(잡음) 다음 덩어리로 넘어간다."""
    if x.size < min_points:
        return None
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    breaks = np.flatnonzero(np.diff(xs) > gap_m) + 1
    for idx in np.split(np.arange(xs.size), breaks):
        if idx.size >= min_points:
            return xs[idx], ys[idx]
    return None


class ObstacleDetector:
    def __init__(self, corridor_half_m=0.15, line_gap_m=0.30, max_range_m=2.0, min_points=4,
                 cluster_gap_m=0.10, x_front_m=0.0, x_back_m=-0.45, beside_front_m=0.30,
                 body_x=(-0.40, 0.05), body_half_w=0.12):
        self.half = corridor_half_m
        self.gap = line_gap_m
        self.max_range = max_range_m
        self.min_points = min_points
        self.cluster_gap = cluster_gap_m
        self.x_front = x_front_m          # 이보다 앞의 점만 '앞쪽 장애물'
        self.x_back = x_back_m            # 옆 창 뒤끝 (LiDAR->뒷범퍼 + 여유, 미측정)
        self.beside_front = beside_front_m
        self.body_x = body_x              # 차체·카메라 기둥에 맞은 점을 지우는 상자 (미측정 추정값)
        self.body_half_w = body_half_w

    def __call__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        ok = np.hypot(x, y) < self.max_range
        ok &= ~((x > self.body_x[0]) & (x < self.body_x[1]) & (np.abs(y) < self.body_half_w))
        x, y = x[ok], y[ok]
        return {name: self._corridor(x, y, c) for name, c in
                (('own', 0.0), ('left', self.gap), ('right', -self.gap))}

    def _corridor(self, x, y, centre):
        out = Corridor()
        band = np.abs(y - centre) < self.half
        side = band & (x > self.x_back) & (x < self.beside_front)
        out.beside = int(side.sum()) >= self.min_points
        ahead = band & (x > self.x_front)
        c = nearest_cluster(x[ahead], y[ahead], self.min_points, self.cluster_gap)
        if c is not None:
            cx, cy = c
            face = cy[cx < cx.min() + 0.05]    # 차를 향한 앞면만 (옆면 점이 횡위치를 끌지 않게)
            out.x, out.y, out.width, out.n = float(cx.min()), float(np.median(face)), float(np.ptp(face)), int(cx.size)
        return out
