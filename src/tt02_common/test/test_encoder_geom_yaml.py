"""12-04 정리 C 회귀 시험: 엔코더 환산, LiDAR 점 변환, vehicle.yaml 읽기 (ROS 없이)."""
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

from tt02_common.encoder import EncoderSpeed, EncoderDistance
from tt02_common.geom import scan_xy, to_frame
from tt02_common.vehicle import load_yaml

YAML = os.path.join(os.path.dirname(__file__), '..', '..', 'tt02_bringup', 'config', 'vehicle.yaml')


@pytest.fixture
def veh():
    return load_yaml(YAML)


def test_yaml_matches_measured(veh):
    # 12-04 조향각 매칭 [측정]: 좌 0.80 m (1860), 우 0.76 m, 중앙 1602 µs
    assert veh.r_min_left() == pytest.approx(0.80, abs=0.01)
    assert veh.r_min_right() == pytest.approx(0.76, abs=0.01)
    assert veh.center_us == 1602.0
    assert veh.to_us(veh.max_left) == 1860.0 and veh.to_us(-veh.max_right) == 1335.0
    assert veh.wb == 0.257 and veh.enc_m_per_count == 0.000887


def test_encoder_speed():
    e = EncoderSpeed(0.000887, 0.1)
    e.update(0, 0.0)
    assert e.update(50, 0.05) == 0.0                      # 창 0.1 s 안 됨
    assert e.update(100, 0.1) == pytest.approx(0.887)     # 100 카운트 / 0.1 s = 1000 카운트/s
    assert e.hz == pytest.approx(1000)
    e.update(10, 0.2)                                     # encoder_node 다시 켜짐: 새로 시작, 튀는 값 없음
    assert e.v == pytest.approx(0.887)


def test_encoder_distance_restart_and_spike():
    d = EncoderDistance(0.001, max_step=0.2)
    assert d.step(100) == 0.0
    assert d.step(150) == pytest.approx(0.05)
    assert d.step(10) == 0.0                              # 되돌아감 = 재시작
    assert d.step(1000) == 0.0                            # 0.99 m 한 번에 = 튐, 버림
    assert d.step(1100) == pytest.approx(0.1)


def test_scan_xy_mount_and_self_filter(veh):
    # LiDAR 0° 가 차 뒤쪽 (lidar_yaw = π): 0° 1 m 점 = 차 뒤, π 1 m 점 = 차 앞
    msg = SimpleNamespace(ranges=[1.0, 0.1, 1.0, float('inf')], angle_min=0.0, angle_increment=math.pi / 2, range_min=0.05)
    P = scan_xy(msg, veh, 8.0)
    assert len(P) == 2                                    # 0.1 m 는 차 몸, inf 버림
    assert P[0] == pytest.approx([veh.lidar_x - 1.0, 0.0], abs=1e-5)
    assert P[1] == pytest.approx([veh.lidar_x + 1.0, 0.0], abs=1e-5)
    assert len(scan_xy(msg, veh, 8.0, self_r=0.05)) == 3


def test_to_frame():
    P = np.array([[1.0, 0.0]])
    assert to_frame(P, (1.0, 2.0, math.pi / 2))[0] == pytest.approx([1.0, 3.0])
