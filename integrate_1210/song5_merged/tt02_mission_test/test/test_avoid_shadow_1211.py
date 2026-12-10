"""12-11 그림자 채우기 (shadow_m) 시험 (ROS 없음)."""
import math
import numpy as np
from tt02_mission_test.avoid_core import AvoidPlanner


class V:
    wheelbase = 0.257
    def kappa_max(self, side):
        return 1.0 / 0.78


def test_off_marks_only_seen_points():
    pl = AvoidPlanner(dict(shadow_m=0.0), V())
    pl.add_points([2.0], [0.0], origin=(0.28, 0.0))
    assert pl.n_occ() == 1


def test_shadow_extends_away_from_lidar():
    pl = AvoidPlanner(dict(shadow_m=0.25), V())
    pl.add_points([2.0], [0.0], origin=(0.28, 0.0))
    c = pl.c
    occ_s = np.nonzero(pl.occ.any(1))[0] * c['res'] + c['grid_s0']
    assert math.isclose(occ_s.min(), 2.0, abs_tol=0.011) and math.isclose(occ_s.max(), 2.25, abs_tol=0.011)
    assert pl.occ.any(0).sum() == 1                               # 똑바로 앞 -> 옆으로는 안 번짐


def test_shadow_follows_ray_direction():
    pl = AvoidPlanner(dict(shadow_m=0.25), V())
    pl.add_points([1.28], [1.0 * 0.5], origin=(0.28, 0.0))       # 비스듬한 점
    c = pl.c
    ii, jj = np.nonzero(pl.occ)
    s = ii * c['res'] + c['grid_s0']; d = jj * c['res'] - c['grid_d']
    assert d.max() > 0.5 + 0.08 and s.max() > 1.28 + 0.18        # 광선 방향(앞+왼쪽)으로 이어짐


def test_no_origin_is_old_behaviour():
    pl = AvoidPlanner(dict(shadow_m=0.25), V())
    pl.add_points([2.0, 3.0], [0.1, -0.2])
    assert pl.n_occ() == 2
