"""합성 LiDAR 점으로 차로별 장애물 판정 확인. python3 -m pytest src/tt02_lidar/test"""
import numpy as np
import pytest

from tt02_lidar.obstacle_detect import ObstacleDetector, lane_centre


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


def test_points_right_at_lidar_are_car_itself():
    """10-20 bag: LiDAR 5~16 cm에 찍힌 차 부품이 0.05 m 장애물로 잡혀 가짜 회피."""
    x = np.array([0.05, 0.051, 0.052, 0.053, 0.06, 0.062])
    y = np.array([-0.03, -0.028, -0.027, -0.026, 0.12, 0.123])
    assert ObstacleDetector()(x, y)['own'].x < 0


def test_narrow_10cm_box_seen_at_trigger_distance():
    x, y = box(1.4, 0.0, w=0.10, step=0.0176)   # C1 0.72° 간격 @1.4 m
    assert ObstacleDetector()(x, y)['own'].x == pytest.approx(1.4)


def test_curved_corridor_box_on_line_when_car_turned():
    """10-27 1501 bag 130 s: 코너 출구, 차가 선보다 왼쪽으로 0.66 rad 틀어짐 (선 26 cm 오른쪽).
    직선 복도에선 선 위 상자가 오른쪽 복도/밖, 휜 복도에선 내 복도."""
    centre = lane_centre(lateral=-0.26, heading=-0.66, curvature=0.0, lookahead=0.35)
    bx = 0.9
    x, y = box(bx, float(centre(np.array([bx]))[0]), w=0.10, step=0.01)
    d = ObstacleDetector()
    assert d(x, y)['own'].x < 0                         # 예전: 내 복도 아님
    assert d(x, y, centre)['own'].x == pytest.approx(bx, abs=0.01)


def test_curved_corridor_straight_lane_same_as_before():
    centre = lane_centre(lateral=0.0, heading=0.0, curvature=0.0, lookahead=0.35)
    d = ObstacleDetector()
    for b in (box(1.2, 0.0), box(1.0, 0.30), box(0.0, -0.30)):
        a, c = d(*b), d(*b, centre)
        for k in ('own', 'left', 'right'):
            assert a[k].x == c[k].x and a[k].beside == c[k].beside


def test_lane_centre_far_part_is_straight():
    centre = lane_centre(lateral=0.0, heading=0.0, curvature=2.0, lookahead=0.35, x_offset=0.0, max_x=0.8)
    y = centre(np.array([0.8, 1.0, 1.2]))
    slope = 2.0 * 1.0 * 0.8 + (0.0 - 2.0 * 1.0 * 0.35)        # 0.8 m 지점 접선 기울기
    assert y[1] - y[0] == pytest.approx(0.2 * slope)
    assert y[2] - y[1] == pytest.approx(0.2 * slope)           # 0.8 m 너머는 곧게
