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


def test_avoid_planner_limits_same_as_1203():
    # 12-03 avoid.yaml: kappa_frac 0.80, r_left 0.84, r_right 0.79 -> 계획 반경 좌 1.05 / 우 0.99 m
    pl = AvoidPlanner(dict(AV_CFG, planner_impl='python'), VEH)
    assert 1 / pl.klim_l == pytest.approx(0.84 / 0.80, rel=0.01)
    assert 1 / pl.klim_r == pytest.approx(0.79 / 0.80, rel=0.01)


def test_avoid_pursuit_clips_each_side():
    pl = AvoidPlanner(dict(AV_CFG, planner_impl='python'), VEH)
    S = np.linspace(0, 2, 41)
    left = pl.pursuit((S, np.full_like(S, 1.0)), (0.0, 0.0, 0.0), 0.3)
    right = pl.pursuit((S, np.full_like(S, -1.0)), (0.0, 0.0, 0.0), 0.3)
    assert left == pytest.approx(VEH.max_left) and right == pytest.approx(-VEH.max_right)


def test_park_uses_vehicle():
    c = ParkController(dict(PK_CFG), VEH)
    assert c.c['body_center_ahead'] == VEH.body_center_ahead
    assert 1 / c.k_left == pytest.approx(0.84, abs=0.005)
    assert 1 / c.k_right == pytest.approx(0.79, abs=0.005)   # 전: 좌우 모두 r_min 0.74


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
