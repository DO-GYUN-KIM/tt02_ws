"""12-04 A+B 회피 시작 방향 (lane_heading.py) 시험. ROS 없이 pytest."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..')))
from tt02_mission_test.lane_heading import LaneHeading, wall_dir, DEFAULT_CFG  # noqa: E402


def scene(car_dev_deg, rng, wall_y=1.9, boxes=True):
    """차가 차선보다 car_dev 만큼 왼쪽으로 틀어진 상태의 차 기준 점: 왼쪽 벽(차선과 평행) + 앞쪽 옆 벽(직각) + 상자"""
    a = -math.radians(car_dev_deg)                 # 차 기준 차선 방향
    u = np.array([math.cos(a), math.sin(a)]); n = np.array([-u[1], u[0]])
    s = np.linspace(-1.0, 3.0, 200)
    W = s[:, None] * u + wall_y * n + rng.normal(0, 0.005, (200, 1)) * n
    side = np.linspace(-1.5, 1.5, 80)
    W2 = 3.3 * u + side[:, None] * n               # 직각 벽 (버려야 함)
    pts = [W, W2]
    if boxes:
        for bs, bd in ((1.5, 0.0), (1.5, 0.5), (2.8, -0.3)):
            e = np.linspace(-0.12, 0.12, 15)
            pts.append(bs * u + (bd + e)[:, None] * n)
    return np.vstack(pts)


def test_wall_dir_finds_parallel_wall():
    rng = np.random.default_rng(1)
    for dev in (-20, -5, 0, 10, 21):
        r = wall_dir(scene(dev, rng), DEFAULT_CFG, np.random.default_rng(0))
        assert r is not None
        assert abs(math.degrees(r[0]) + dev) < 1.0


def test_no_wall_returns_none():
    rng = np.random.default_rng(2)
    P = scene(0, rng)[200:]                       # 평행 벽 없음
    assert wall_dir(P, DEFAULT_CFG, np.random.default_rng(0)) is None


def feed(H, dev_deg, cam_bias_deg, yaw=0.3, T=1.0):
    rng = np.random.default_rng(3)
    for k in range(int(T * 30)):
        t = k / 30.0
        if k % 3 == 0:
            H.add_scan(t, yaw, scene(dev_deg, rng))
        H.add_cam(t, yaw, math.radians(dev_deg + cam_bias_deg))   # psi0 = 차가 차선보다 왼쪽으로 틀어진 각
    return H.estimate(T, yaw)


def test_agree_uses_wall():
    e = feed(LaneHeading(), 20.0, 3.0)
    assert e['ok'] and abs(math.degrees(e['lane_rel']) + 20.0) < 1.0     # 회피 좌표 차 방향 = -lane_rel = +20°


def test_disagree_holds_and_fallback_is_wall():
    H = LaneHeading()
    e = feed(H, 20.0, 12.0)
    assert not e['ok'] and abs(e['diff']) > 8
    rel, src = H.fallback(1.0, 0.3)
    assert src == '벽' and abs(math.degrees(rel) + 20.0) < 1.0
