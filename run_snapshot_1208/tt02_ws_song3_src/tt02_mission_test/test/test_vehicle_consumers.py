"""12-04 정리 C 회귀 시험: 회피·주차·lidar_odom·차선 추종이 vehicle.yaml 한 곳의 값을 쓰고, 좌우 한계를 따로 지키는지.
ROS·numba 없이 돈다 (pytest)."""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ('..', '../../tt02_common', '../../tt02_lane_follow'):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, p)))

from tt02_common.vehicle import load_yaml                                    # noqa: E402
from tt02_mission_test.avoid_core import AvoidPlanner, DEFAULT_CFG as AV_CFG  # noqa: E402
from tt02_mission_test.park_core import ParkController, DEFAULT_CFG as PK_CFG  # noqa: E402
from tt02_mission_test.lidar_odom_core import LidarOdom                     # noqa: E402

VEH = load_yaml(os.path.join(HERE, '..', '..', 'tt02_bringup', 'config', 'vehicle.yaml'))


def test_avoid_planner_limits_from_vehicle():
    # 계획 반경 = 실측 최소 반경 / kappa_frac (12-03 식과 같음: r_left/0.80, r_right/0.80)
    pl = AvoidPlanner(dict(AV_CFG, planner_impl='python'), VEH)
    assert 1 / pl.klim_l == pytest.approx(VEH.r_min_left() / AV_CFG['kappa_frac'], rel=1e-9)
    assert 1 / pl.klim_r == pytest.approx(VEH.r_min_right() / AV_CFG['kappa_frac'], rel=1e-9)


def test_avoid_pursuit_clips_each_side():
    pl = AvoidPlanner(dict(AV_CFG, planner_impl='python'), VEH)
    S = np.linspace(0, 2, 41)
    left = pl.pursuit((S, np.full_like(S, 1.0)), (0.0, 0.0, 0.0), 0.3)
    right = pl.pursuit((S, np.full_like(S, -1.0)), (0.0, 0.0, 0.0), 0.3)
    assert left == pytest.approx(VEH.max_left) and right == pytest.approx(-VEH.max_right)


def test_park_uses_vehicle():
    c = ParkController(dict(PK_CFG), VEH)
    assert c.c['body_center_ahead'] == VEH.body_center_ahead
    assert 1 / c.k_left == pytest.approx(VEH.r_min_left())
    assert 1 / c.k_right == pytest.approx(VEH.r_min_right())   # 전: 좌우 모두 r_min 0.74


def test_lidar_odom_predict_bicycle():
    lo = LidarOdom({}, VEH)
    lo.predict(0.1, 0.2)
    assert lo.pose[2] == pytest.approx(0.1 / VEH.wb * math.tan(0.2))


def test_lane_follow_per_side_clip():
    from tt02_lane_follow.lane_core import PurePursuit, PPParams
    p = PPParams(L=VEH.wb, delta_max=VEH.max_left, delta_right=VEH.max_right, delay_comp=False, lpf_tau=0.0)
    for k, want in ((+1.5, VEH.max_left), (-1.5, -VEH.max_right)):     # 반경 0.67 m 왼·오른 곡선 (최소 반경보다 급함) -> 끝값
        d, _, _ = PurePursuit(p).step(np.array([0.0, 0.0, k, 0.0]), 0.0, 0.0, 0.3, 0.3)
        assert d == pytest.approx(want)
