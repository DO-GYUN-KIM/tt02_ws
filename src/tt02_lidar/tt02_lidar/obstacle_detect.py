"""LiDAR 점(차체 좌표)에서 차로별 장애물 판정. ROS 없이 numpy만 쓴다.

차는 흰선 하나 위를 달리고 옆 흰선은 line_gap 만큼 옆에 있다 (노랑-20-흰-30-흰-20-노랑).
그래서 복도(차로 띠) 3개를 본다: 내 복도(y=0), 왼쪽 복도(y=+gap), 오른쪽 복도(y=-gap).
- ahead: 각 복도에서 차 앞(x > x_front)에 있는 가장 가까운 덩어리까지 거리
- beside: 각 복도에서 차 옆 창(x_back < x < beside_front)에 점이 있는지 (상자를 옆으로 지나는 중인지)
복도는 차 정면으로 곧게 뻗은 직사각형이라 커브에서는 트랙 밖을 가리킨다. 직선에서만 쓴다 (mission이 막음).
10-27: centre(x)를 주면 복도 중심이 x마다 그 값(내 흰선 위치)을 따라 휜다 (코너 출구에서 차가 틀어져 있어도
선 위 상자를 내 복도로 봄, 1501 bag 95 s/130 s 충돌). 안 주면 예전처럼 y=0 직선.

좌표: x 전방, y 좌측 (m), 원점은 LiDAR. LiDAR에서 앞범퍼/뒷범퍼까지 거리는 미측정이라 파라미터.
"""
from dataclasses import dataclass

import numpy as np


def lane_centre(lateral, heading, curvature, lookahead, x_offset=0.05, max_x=0.8):
    """LaneInfo 값 -> (LiDAR x 배열 -> 내 흰선 y 배열). controller near_point와 같은 2차식
    y(xb) = lateral + a (xb^2 - la^2) + b (xb - la), a = 곡률/2, b = tan(heading) - 2 a la (xb: 앞범퍼 기준 x).
    x_offset: LiDAR가 앞범퍼보다 뒤에 있는 거리 (xb = x - x_offset). max_x(앞범퍼 기준)보다 먼 곳은 2차식이 튀므로
    그 점의 접선으로 곧게 늘림. 범퍼 뒤(xb < 0)는 범퍼 위치 값."""
    a = 0.5 * curvature
    b = np.tan(heading) - 2.0 * a * lookahead
    y_at = lambda xb: lateral + a * (xb * xb - lookahead * lookahead) + b * (xb - lookahead)
    y_max, slope_max = y_at(max_x), 2.0 * a * max_x + b

    def centre(x):
        xb = np.clip(np.asarray(x, dtype=float) - x_offset, 0.0, None)
        return np.where(xb <= max_x, y_at(np.minimum(xb, max_x)), y_max + slope_max * (xb - max_x))
    return centre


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
                 body_x=(-0.40, 0.05), body_half_w=0.12, min_range_m=0.20):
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
        self.min_range = min_range_m       # 이보다 가까운 점은 차 자체 (10-20 bag: LiDAR 6~16 cm에 차 부품이 찍혀 가짜 회피 9번)

    def __call__(self, x, y, centre=None):
        """centre: x 배열 -> 내 복도 중심 y 배열 (None이면 0, 차 정면 직선)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        r = np.hypot(x, y)
        ok = (r < self.max_range) & (r > self.min_range)
        ok &= ~((x > self.body_x[0]) & (x < self.body_x[1]) & (np.abs(y) < self.body_half_w))
        x, y = x[ok], y[ok]
        c0 = np.zeros_like(x) if centre is None else np.asarray(centre(x), dtype=float)
        return {name: self._corridor(x, y, c0 + c) for name, c in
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
