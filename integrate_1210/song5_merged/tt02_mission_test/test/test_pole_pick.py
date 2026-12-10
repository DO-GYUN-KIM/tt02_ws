"""12-10 pole_pick: YOLO 표지판 방향 + LiDAR 얇은 덩어리 기둥 고르기."""
import math
import numpy as np
from tt02_mission_test import pole_pick as PP

K = np.array([[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1]])
CAM = (0.30, 0.0, 0.0)


def post(x, y, n=3):
    return np.array([[x + 0.005 * i, y] for i in range(n)])


def box_pts(x, y):
    return np.array([[x, y + dy] for dy in np.linspace(-0.07, 0.07, 8)])


def u_of(x, y):          # 차 기준 점 -> 영상 가로 (cam_off 0 일 때 그 방위)
    b = math.atan2(y - CAM[1], x - CAM[0])
    return 320.0 - 400.0 * math.tan(b)


def det(u, h=22.0, cls=3, conf=0.8):
    return [cls, conf, float('nan'), float('nan'), u - 10, 200.0, u + 10, 200.0 + h]


def cfg(**kw):
    c = dict(PP.DEFAULT_CFG); c.update(cam_off_deg=0.0); c.update(kw); return c


def test_two_posts_near_and_far():
    P = np.vstack([post(1.80, 0.40), post(2.15, 0.48)])          # 앞 표지판 기둥 / 뒤 표지판 기둥 (같은 방향)
    D = [det(u_of(1.80, 0.40), h=44.0 / 1.5)]
    xy, _ = PP.pick(P, D, K, None, CAM, cfg(pick='near'))
    assert abs(xy[0] - 1.805) < 0.02
    xy, _ = PP.pick(P, D, K, None, CAM, cfg(pick='far'))
    assert abs(xy[0] - 2.155) < 0.02


def test_box_excluded_and_wide_rejected():
    P = np.vstack([box_pts(1.6, 0.30)])                         # 표지판 방향에 상자만 있음
    D = [det(u_of(1.6, 0.30)), det(u_of(1.6, 0.30), cls=11)]
    xy, info = PP.pick(P, D, K, None, CAM, cfg(max_w=0.2))
    assert xy is None                                           # 상자 방향 제외
    xy, info = PP.pick(P, [D[0]], K, None, CAM, cfg())
    assert xy is None                                           # 폭 14 cm > 8 cm


def test_cam_offset_and_no_sign():
    P = post(2.0, 0.0)
    # 카메라가 LiDAR 보다 -2.2° 로 보는 경우: 보정 없으면 tol 1° 에서 놓침, 보정하면 잡음
    b = math.radians(-2.2); u = 320.0 - 400.0 * math.tan(b)
    D = [det(u, h=44.0 / 1.7)]
    assert PP.pick(P, D, K, None, CAM, cfg(tol_deg=1.0))[0] is None
    assert PP.pick(P, D, K, None, CAM, cfg(tol_deg=1.0, cam_off_deg=-2.2))[0] is not None
    assert PP.pick(P, [], K, None, CAM, cfg())[0] is None


def test_track_confirm():
    T = PP.PoleTrack(cfg())
    assert T.add(3.0, 0.5) is None and T.add(3.02, 0.51) is None
    c = T.add(2.98, 0.49)
    assert c is not None and abs(c[0] - 3.0) < 0.02
    T2 = PP.PoleTrack(cfg())
    T2.add(3.0, 0.5); T2.add(3.4, 0.5)
    assert T2.add(3.0, 0.5) is None                              # 0.4 m 튐 -> 아직
