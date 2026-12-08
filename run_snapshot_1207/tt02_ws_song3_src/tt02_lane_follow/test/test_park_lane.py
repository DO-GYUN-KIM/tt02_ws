"""12-08 주차 모드 (park_lane.py) 시험: ROS 없이 pytest"""
import math
import numpy as np
from tt02_lane_follow.park_lane import ParkSwitch, left_line_lane, sign_conf_from_det


def test_switch_sign_needs_n_in_a_row():
    s = ParkSwitch("sign_or_width", sign_conf=0.5, sign_n=3)
    assert not s.on_sign(0.9) and not s.on_sign(0.9)
    assert not s.on_sign(0.2)            # 끊기면 처음부터
    s.on_sign(0.9); s.on_sign(0.9)
    assert s.on_sign(0.9) and "sign" in s.why
    assert s.on_sign(0.0)                # 한 번 켜지면 유지


def test_switch_width():
    s = ParkSwitch("width", width_min=0.6, width_n=3)
    for w in (0.48, 0.5, float("nan"), 0.65, 0.7):
        assert not s.on_width(w)
    assert s.on_width(0.9)
    s2 = ParkSwitch("sign"); [s2.on_width(1.0) for _ in range(5)]
    assert not s2.on                     # sign 만일 때 폭은 무시


def test_sign_conf_from_det():
    d = [12.3, 2, 11, 0.8, 1, 0, 0, 0, 0, 0, 2, 0.91, 3, 0.4, 0, 0, 0, 0]
    assert abs(sign_conf_from_det(d, 2) - 0.91) < 1e-6
    assert sign_conf_from_det(d, 5) == 0.0 and sign_conf_from_det([], 2) == 0.0


def test_left_line_picks_near_left_line_and_ignores_slots():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.35, 1.6, 200)
    left = np.c_[x, 0.25 + 0.03 * x + rng.normal(0, 0.005, 200)]           # 왼쪽 노란 선 (약 1.7°)
    far = np.c_[x, 0.77 + rng.normal(0, 0.005, 200)]                       # 옆 차로 노란 선
    slot = np.c_[rng.uniform(0.4, 1.5, 100), rng.uniform(-0.6, -0.2, 100)]  # 오른쪽 칸 선
    P = np.r_[left, far, slot]
    pts, coef, info = left_line_lane(P[:, 0], P[:, 1], None, w_line=0.52)
    assert pts is not None
    assert abs(coef[0] - 0.25) < 0.01 and abs(info["psi_deg"] - math.degrees(math.atan(0.03))) < 0.5
    assert abs(info["centre"] - (0.25 - 0.26)) < 0.01
    R = pts[len(pts) // 2:]
    assert np.all(np.abs(R[:, 1] - (0.25 + 0.03 * R[:, 0] - 0.52)) < 0.02)   # 가상 오른쪽 선 = 0.52 m 오른쪽


def test_left_line_gate_and_missing():
    x = np.linspace(0.4, 1.5, 60)
    pts, coef, info = left_line_lane(x, np.full(60, 0.45), prev=[0.25, 0.0, 0.0], gate=0.10)
    assert pts is None                    # 지난 선에서 20 cm 튄 점은 버림
    pts, coef, info = left_line_lane(np.array([0.5, 0.6]), np.array([0.25, 0.25]))
    assert pts is None and info["reason"] == "few"


def test_sign_dist_gate():
    from tt02_lane_follow.park_lane import sign_dist
    # 높이 0 이면 그대로, 높이 h 면 (cam_h-h)/cam_h 배
    assert abs(sign_dist(2.0, 0.3, 0.2, 0.0) - 2.0) < 1e-9
    assert abs(sign_dist(6.3, 0.3, 0.2, 0.1) - (0.3 + 6.0 * 0.5)) < 1e-9
    assert np.isnan(sign_dist(2.0, 0.3, 0.2, 0.25))
    d = [0.0, 1, 2, 0.9, 6.3, -0.5, 0, 0, 0, 0]          # 바닥이라 치면 6.3 m, 실제 3.3 m
    assert sign_conf_from_det(d, 2, 4.0, 0.3, 0.2, 0.1) == 0.9
    assert sign_conf_from_det(d, 2, 3.0, 0.3, 0.2, 0.1) == 0.0
    assert sign_conf_from_det(d, 2) == 0.9               # d_max 0 = 예전
