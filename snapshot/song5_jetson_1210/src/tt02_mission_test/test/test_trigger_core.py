"""12-08 회피 시작 조건 (trigger_core) 단위 시험. ROS 없이: python3 -m pytest test/test_trigger_core.py"""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from tt02_mission_test import trigger_core as TC   # noqa: E402

BOX = 11


def test_centerline_matches_lane_core_shape():
    C, psi = TC.centerline([0.1, 0.0, 0.0, 0.0])
    assert np.allclose(C[:, 1], 0.1) and np.isclose(C[-1, 0], 2.4)
    # 반지름 1 m 오른쪽 원호 (k0 = -1): 1.0 m 진행 뒤 방향 -1 rad
    C, psi = TC.centerline([0.0, 0.0, -1.0, 0.0])
    i = np.argmin(abs(TC.S_GRID - 1.0))
    assert np.isclose(psi[i], -1.0)
    assert np.isclose(C[i, 0], math.sin(1.0), atol=2e-3) and np.isclose(C[i, 1], -(1 - math.cos(1.0)), atol=2e-3)


def test_band_coords_curve():
    C = TC.centerline([0.0, 0.0, -1.0, 0.0])
    # 원호 위 0.8 rad 지점 + 법선 왼쪽 0.1 m
    a = 0.8
    p = np.array([[math.sin(a) + 0.1 * math.sin(a), -(1 - math.cos(a)) + 0.1 * math.cos(a)]])
    s, l = TC.band_coords(p, C)
    assert abs(s[0] - 0.8) < 0.03 and abs(l[0] - 0.1) < 0.02


def test_curved_band_excludes_straight_ahead_wall():
    """오른쪽 코너 입구: 차 정면 1.5 m 벽 점은 직선 띠엔 들고 휘는 띠엔 안 듦"""
    wall = np.c_[np.full(20, 1.5), np.linspace(-0.1, 0.1, 20)]
    C = TC.centerline([0.0, 0.0, -1.3, 0.0])
    assert TC.in_band(wall, None, 0.35, 1.9, 0.22).all()
    assert not TC.in_band(wall, C, 0.35, 1.9, 0.22).any()


def _logic(**kw):
    return TC.TriggerLogic(dict(trigger_mode='yolo', yolo_class=BOX, **kw))


def test_yolo_needs_n_consecutive():
    L = _logic(yolo_n=2)
    L.on_lane([0, 0, 0, 0], 1, 0.0)
    box = np.array([[BOX, 0.9, 1.5, 0.05]])
    L.on_yolo(0.00, box)
    assert not L.on_scan(0.01, np.zeros((0, 2)))
    L.on_yolo(0.067, box)
    assert L.on_scan(0.08, np.zeros((0, 2)))


def test_yolo_rejects_other_class_low_conf_far_side():
    L = _logic(yolo_n=1)
    L.on_lane([0, 0, 0, 0], 1, 0.0)
    for d in ([[BOX - 1, 0.9, 1.5, 0.0]], [[BOX, 0.2, 1.5, 0.0]], [[BOX, 0.9, 2.6, 0.0]], [[BOX, 0.9, 1.5, 0.6]]):
        L.reset(); L.on_yolo(0.0, np.array(d))
        assert not L.on_scan(0.05, np.zeros((0, 2))), d


def test_yolo_union_band_keeps_box_when_lane_curve_wrong():
    """차선 곡선이 틀어져(오른쪽으로 크게 휨) 상자가 휘는 띠 밖이어도 정면 직선 띠 안이면 인정 (12-07 174509)"""
    L = _logic(yolo_n=1)
    L.on_lane([0.0, -0.4, -1.5, 0.0], 1, 0.0)
    L.on_yolo(0.0, np.array([[BOX, 0.9, 1.6, 0.0]]))
    assert L.on_scan(0.05, np.zeros((0, 2)))


def test_yolo_stale_does_not_fire():
    L = _logic(yolo_n=1)
    L.on_yolo(0.0, np.array([[BOX, 0.9, 1.5, 0.0]]))
    assert not L.on_scan(0.5, np.zeros((0, 2)))


def test_lidar_mode_straight_equals_old_rule():
    L = TC.TriggerLogic(dict(trigger_mode='lidar', trigger_band='straight'))
    P = np.c_[np.full(5, 1.0), np.linspace(-0.1, 0.1, 5)]
    assert not L.on_scan(0.0, P)
    assert L.on_scan(0.1, P)          # 2스캔 연속
    assert not L.on_scan(0.2, P[:3])  # 점 3개 -> 끊김


def test_yolo_lidar_needs_both():
    L = TC.TriggerLogic(dict(trigger_mode='yolo_lidar', yolo_class=BOX, yolo_n=1, trigger_scans=1))
    L.on_lane([0, 0, 0, 0], 1, 0.0)
    P = np.c_[np.full(5, 1.0), np.linspace(-0.1, 0.1, 5)]
    assert not L.on_scan(0.0, P)
    L.on_yolo(0.1, np.array([[BOX, 0.9, 1.5, 0.0]]))
    assert L.on_scan(0.2, P)
    assert L.on_scan(2.9, P)
    assert not L.on_scan(3.5, P)       # 준비 3 s 지남
