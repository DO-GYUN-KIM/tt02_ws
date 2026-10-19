"""합성 LiDAR 점으로 차로별 장애물 판정 확인. python3 -m pytest src/tt02_lidar/test"""
import numpy as np
import pytest

from tt02_lidar.obstacle_detect import ObstacleDetector


def box(x0, y0, w=0.20, depth=0.20, step=0.01):
    """LiDAR를 향한 상자 앞면 (y 방향 점들) + 옆면 조금."""
    ys = np.arange(y0 - w / 2, y0 + w / 2 + 1e-9, step)
    xs = np.full_like(ys, x0)
    side = np.arange(x0, x0 + depth, step)
    return np.concatenate([xs, side]), np.concatenate([ys, np.full_like(side, y0 - w / 2)])


def cat(*parts):
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def test_box_on_own_line():
    c = ObstacleDetector()(*box(1.2, 0.0))
    assert c['own'].x == pytest.approx(1.2, abs=0.01)
    assert abs(c['own'].y) < 0.03
    assert c['left'].x < 0 and c['right'].x < 0


def test_box_in_left_lane_is_not_mine():
    c = ObstacleDetector()(*box(1.0, 0.30))
    assert c['own'].x < 0
    assert c['left'].x == pytest.approx(1.0, abs=0.01)


def test_beyond_range_ignored():
    c = ObstacleDetector(max_range_m=2.0)(*box(2.3, 0.0))
    assert c['own'].x < 0


def test_sparse_noise_ignored_nearest_real_cluster_kept():
    noise = (np.array([0.5, 0.9]), np.array([0.0, 0.05]))          # 점 2개짜리 잡음 2개
    c = ObstacleDetector(min_points=4)(*cat(noise, box(1.3, 0.02)))
    assert c['own'].x == pytest.approx(1.3, abs=0.01)


def test_body_points_removed():
    body = (np.linspace(-0.3, 0.0, 20), np.full(20, 0.05))         # 차체·기둥에 맞은 점
    c = ObstacleDetector()(*body)
    assert c['own'].x < 0 and not c['own'].beside


def test_beside_window_when_passing():
    d = ObstacleDetector()
    assert d(*box(0.0, -0.30))['right'].beside           # 상자가 오른쪽 차로, 차 옆
    assert not d(*box(-0.8, -0.30))['right'].beside      # 차 뒤로 충분히 지나감
    assert not d(*box(1.0, -0.30))['right'].beside       # 아직 앞
