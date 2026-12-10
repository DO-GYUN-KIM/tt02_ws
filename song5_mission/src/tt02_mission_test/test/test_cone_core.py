"""콘 주행 계산 시험 (ROS 없음): 가짜 LiDAR 로 콘 줄 사이를 달려 콘에 안 닿고 끝까지 가는지, 끝나면 rejoin -> done.
콘 배치는 가정 (실제 TT-02 콘 배치는 녹화로 확인할 것)."""
import math

import numpy as np

from tt02_mission_test.cone_core import ConeCfg, ConeFollower, ConeStage


def cone_course(shift=0.25, n=6, dx=0.45, width=0.6, x0=1.0):
    """좌우 콘 쌍, 가운데가 shift 만큼 좌우로 흔들림 (지그재그 통로)"""
    C = []
    for i in range(n):
        yc = shift * (1 if i % 2 else -1) * (0 < i < n - 1)
        C += [(x0 + i * dx, yc + width / 2), (x0 + i * dx, yc - width / 2)]
    return np.array(C)


def fake_scan(cones, pose, lidar_x=0.283, r=0.05, nang=720):
    """콘 = 반지름 r 원기둥. 차 기준 LiDAR 점 (각도 순서) 반환"""
    x, y, th = pose
    lx, ly = x + lidar_x * math.cos(th), y + lidar_x * math.sin(th)
    angs = np.linspace(-math.pi, math.pi, nang, endpoint=False)
    pts = []
    for a in angs:
        d = np.array([math.cos(th + a), math.sin(th + a)])
        best = np.inf
        for cx, cy in cones:
            oc = np.array([lx - cx, ly - cy]); b = oc @ d; c = oc @ oc - r * r; disc = b * b - c
            if disc >= 0:
                tt = -b - math.sqrt(disc)
                if 0.05 < tt < best:
                    best = tt
        if best < 2.0:
            pts.append((lidar_x + best * math.cos(a), best * math.sin(a)))
    return np.array(pts) if pts else np.zeros((0, 2))


def run(cones, steps=200, dt=0.1):
    cfg = ConeCfg(v=0.3, v_slow=0.2)
    f = ConeFollower(cfg); stg = ConeStage(f)
    pose = [0.0, 0.0, 0.0]; travel = 0.0; d = 0.0; min_clear = 9.0; states = []
    for k in range(steps):
        f.update_pose(*pose)
        f.add_points(fake_scan(cones, pose), k * dt)
        o = stg.step(k * dt, travel, (0.3, 0.0))
        states.append(stg.state)
        if stg.state == 'done':
            break
        v, d = o
        # 자전거 모델 (조향 지연 없음: 계산 시험만)
        pose[2] += v * dt * math.tan(d) / cfg.wheelbase
        pose[0] += v * dt * math.cos(pose[2]); pose[1] += v * dt * math.sin(pose[2]); travel += v * dt
        # 차체 (뒷축 -0.05 ~ 앞 0.33, 폭 0.19) 와 콘 거리
        c, s = math.cos(pose[2]), math.sin(pose[2])
        for cx, cy in cones:
            lx = c * (cx - pose[0]) + s * (cy - pose[1]); ly = -s * (cx - pose[0]) + c * (cy - pose[1])
            if -0.05 <= lx <= 0.33:
                min_clear = min(min_clear, abs(ly) - 0.095 - 0.05)
    return states, min_clear, pose


def test_straight_corridor():
    states, clear, pose = run(cone_course(shift=0.0))
    assert 'cone' in states and states[-1] == 'done'
    assert clear > 0.0, clear
    assert abs(pose[1]) < 0.15


def test_zigzag_corridor():
    states, clear, pose = run(cone_course(shift=0.12))
    assert 'cone' in states and states[-1] == 'done'
    assert clear > 0.0, clear


def test_cone_clamp_asymmetric():
    f = ConeFollower(ConeCfg(steer_left=0.311, steer_right=0.328))
    assert f.clamp(1.0) == 0.311 and f.clamp(-1.0) == -0.328


def test_yolo_exit_rule():
    f = ConeFollower(ConeCfg())
    s = ConeStage(f, yolo_exit=True)
    s.state = 'cone'; s.s0 = 0.0
    s.set_yolo(0.0, 2)            # 4개 이상 본 적 없음 -> 안 걸림
    s.set_yolo(0.6, 2)
    assert not s.yolo_exit_now(0.6)
    s.set_yolo(1.0, 8)
    s.set_yolo(1.1, 3); s.set_yolo(1.4, 1)
    assert not s.yolo_exit_now(1.5)
    s.set_yolo(1.6, 0)
    assert s.yolo_exit_now(1.6)
    s.set_yolo(1.7, 5)            # 다시 4개 이상 -> 리셋
    assert not s.yolo_exit_now(1.8)
    off = ConeStage(ConeFollower(ConeCfg()))   # 기본 꺼짐
    off.state = 'cone'; off.set_yolo(0, 9); off.set_yolo(0.1, 0)
    assert not off.yolo_exit_now(5.0)


def test_yolo_exit_front():
    s = ConeStage(ConeFollower(ConeCfg()), yolo_exit=True)
    s.state = 'cone'; s.s0 = 0.0
    s.set_yolo(0.0, 8)
    s.set_yolo(0.1, 2, n_front=1); s.set_yolo(0.7, 2, n_front=1)
    assert not s.yolo_exit_now(0.8)       # 앞 1 m 안 콘 남음
    s.set_yolo(0.8, 2, n_front=0); s.set_yolo(1.4, 2, n_front=0)
    assert s.yolo_exit_now(1.4)
