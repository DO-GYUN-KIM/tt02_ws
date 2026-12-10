"""12-04 주차 칸 추정 v2 회귀 시험 (결과_주차_1203저녁.md 10절). ROS 없이 돈다."""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ('..', '../../tt02_common'):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, p)))

from tt02_common.vehicle import load_yaml                         # noqa: E402
from tt02_mission_test.park_core import ParkController, DEFAULT_CFG  # noqa: E402

VEH = load_yaml(os.path.join(HERE, '..', '..', 'tt02_bringup', 'config', 'vehicle.yaml'))
Y = yaml.safe_load(open(os.path.join(HERE, '..', 'config', 'park.yaml')))['park']['ros__parameters']


def make():
    cfg = dict(DEFAULT_CFG)
    cfg.update({k: v for k, v in Y.items() if k in DEFAULT_CFG})
    cfg['lidar_x'] = VEH.lidar_x
    c = ParkController(cfg, VEH)
    c.activate()
    c.est.set_lane(0.0, 0.0, 0.0)
    return c


def test_config_is_v2_camera():
    # 12-10 도균 "실차로 바로": entry_require lidar -> camera (투명 상자가 LiDAR에 늦게 보임)
    assert Y['slot_estimator'] == 'v2' and Y['entry_require'] == 'camera'


def test_object_beside_car_does_not_stop():
    # 12-03 run3·4: 차 바로 옆 물체 + 1.04 m 뒤 물체를 옆 칸 쌍으로 오인 -> 출발 0.05 s 만에 STOP 하던 경우
    c = make()
    car = (0.0, 0.0, 0.0)
    for _ in range(20):
        c.est.on_lidar([(0.26, -0.18), (-0.78, -0.20)], car)
        o = c.step(car)
    assert o['state'] == 'SEARCH'
    assert c.est.lidar is None


def test_pair_ahead_turns():
    # LiDAR 경로 시험: entry_require lidar 일 때 (12-10 부터 yaml 은 camera -> 여기서만 lidar 로)
    c = make()
    c.c['entry_require'] = 'lidar'
    state = None
    for i in range(200):
        car = (i * 0.01, 0.0, 0.0)
        c.est.on_lidar([(1.6, -0.45), (2.64, -0.45)], car)
        o = c.step(car)
        if o['state'] != 'SEARCH':
            state = o['state']
            break
    assert state == 'TURN'
    assert 1.5 < c.est.lidar[0] < 2.6


def test_cluster_centroids_runs():
    # 12-04 Jetson 첫 실행: common.py 에 numpy import 가 빠져 park 노드가 첫 scan 에서 죽었음
    from tt02_mission_test.common import cluster_centroids
    pts = [(1.0, -0.4), (1.01, -0.41), (1.02, -0.42), (2.0, -0.4), (2.01, -0.41), (2.02, -0.42)]
    c = cluster_centroids(pts, 0.06, 3, 0.5)
    assert len(c) == 2 and abs(c[0][0] - 1.01) < 1e-6


def test_ground_xy_center_ray_ahead():
    # entry_line_node 와 lane_points 가 같이 쓰는 바닥 투영: 영상 가운데 아래쪽 픽셀은 차 앞 바닥
    import numpy as np
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, '../../tt02_lane_follow')))
    from tt02_lane_follow.park_vision import ground_xy
    K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    X, Y = ground_xy(K, VEH, np.array([320.0, 320.0]), np.array([400.0, 300.0]))
    assert np.all(np.isfinite(X)) and X[0] > VEH.cam_x and X[1] > X[0]   # 아래 픽셀일수록 가까움
    assert abs(Y[0] - VEH.cam_y) < 0.05
