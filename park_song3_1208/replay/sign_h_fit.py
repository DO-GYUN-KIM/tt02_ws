"""12-08 표지판 판 아래 끝 높이(park_sign_h) 맞추기 (읽기만).
표지판은 서 있음 -> 맞는 높이 h 면, 차가 움직여도 (odom 자세 + 고친 X,Y) 로 낸 표지판 세계 위치가 한 점에 모임.
h 를 0~cam_h 로 훑어 흩어짐(앞뒤 방향 표준편차)이 가장 작은 h 를 고름. 확인용: 가로선(/lane/white_line_dist) 세계 위치.
사용: python3 sign_h_fit.py BAG [BAG ...] --cam_x 0.30 --cam_y 0.0 --cam_h 0.218"""
import sys, math, argparse
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from std_msgs.msg import Float32MultiArray, Float32
from nav_msgs.msg import Odometry

ap = argparse.ArgumentParser(); ap.add_argument("bags", nargs="+")
ap.add_argument("--cam_x", type=float, default=0.30); ap.add_argument("--cam_y", type=float, default=0.0)
ap.add_argument("--cam_h", type=float, default=0.218); ap.add_argument("--cls", type=int, default=2)
a = ap.parse_args()

def read(bag):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/det/boxes", "/odom", "/lane/white_line_dist"]))
    det, od, wl = [], [], []; t0 = None
    while r.has_next():
        tp, data, t = r.read_next(); t *= 1e-9
        t0 = t if t0 is None else t0
        if tp == "/odom":
            m = deserialize_message(data, Odometry); q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            od.append((t, m.pose.pose.position.x, m.pose.pose.position.y, yaw))
        elif tp == "/det/boxes":
            d = list(deserialize_message(data, Float32MultiArray).data)
            n = int(d[1]) if len(d) > 1 else 0
            for i in range(n):
                b = d[2 + 8 * i: 10 + 8 * i]
                if len(b) == 8 and int(round(b[0])) == a.cls and b[1] >= 0.5 and np.isfinite(b[2]):
                    det.append((t, b[1], b[2], b[3]))
        else:
            v = deserialize_message(data, Float32).data
            if np.isfinite(v): wl.append((t, v))
    return t0, np.array(det), np.array(od), np.array(wl)

def pose_at(od, t):
    i = np.searchsorted(od[:, 0], t); i = min(max(i, 1), len(od) - 1)
    return od[i] if abs(od[i, 0] - t) < abs(od[i - 1, 0] - t) else od[i - 1]

def world(p, X, Y):
    c, s = math.cos(p[3]), math.sin(p[3]); return p[1] + c * X - s * Y, p[2] + s * X + c * Y

for bag in a.bags:
    t0, det, od, wl = read(bag)
    print(f"== {bag}: sign dets {len(det)}, odom {len(od)}, white_line {len(wl)}")
    if len(det) < 5 or len(od) < 5:
        continue
    P = [pose_at(od, t) for t in det[:, 0]]
    moved = math.hypot(P[-1][1] - P[0][1], P[-1][2] - P[0][2]); print(f"  car moved during dets {moved:.2f} m")
    best = None
    for h in np.arange(0.0, a.cam_h - 0.005, 0.005):
        k = (a.cam_h - h) / a.cam_h
        W = np.array([world(p, a.cam_x + (X - a.cam_x) * k, a.cam_y + (Y - a.cam_y) * k) for p, (_, _, X, Y) in zip(P, det)])
        # 앞뒤 방향 = 처음 자세 heading 방향 성분
        u = np.array([math.cos(P[0][3]), math.sin(P[0][3])]); along = W @ u
        sd = float(np.std(along)) if len(along) > 3 else 9
        if best is None or sd < best[1]:
            best = (h, sd, W.mean(0), k)
    h, sd, Wm, k = best
    print(f"  best sign_h {h:.3f} m (k {k:.3f}), along sd {sd:.3f} m, sign world {Wm[0]:.2f},{Wm[1]:.2f}")
    for hh in (0.0, round(h, 3)):
        kk = (a.cam_h - hh) / a.cam_h
        rows = [(t - t0, X, a.cam_x + (X - a.cam_x) * kk, math.hypot(world(p, 0, 0)[0] - Wm[0], world(p, 0, 0)[1] - Wm[1])) for p, (t, c, X, Y) in zip(P, det)]
        print(f"  h={hh}: t, X_raw, X_fixed, true_dist(car->sign world)  [first/middle/last]")
        for r in (rows[0], rows[len(rows) // 2], rows[-1]):
            print("    " + " ".join(f"{v:.2f}" for v in r))
    # 가로선 세계 위치 무리
    if len(wl):
        Lw = np.array([world(pose_at(od, t), x, 0.0) for t, x in wl])
        u = np.array([math.cos(P[0][3]), math.sin(P[0][3])]); al = Lw @ u - Wm @ u
        hist, edges = np.histogram(al, bins=np.arange(-6, 2.01, 0.25))
        print("  white_line world positions along heading relative to sign (m: count):",
              ", ".join(f"{edges[i]:+.2f}:{hist[i]}" for i in range(len(hist)) if hist[i]))
    # 시점별: 고친 거리 d_on 넘는 첫 시각에 차 앞 가로선(횡단보도) 어디 있나
    for d_on in (1.0, 1.2, 1.5, 1.8, 2.0, 2.3):
        kk = k; ok = [(t, p) for p, (t, c, X, Y) in zip(P, det) if a.cam_x + (X - a.cam_x) * kk <= d_on]
        if len(ok) >= 3:
            t_on, p = ok[2]
            msg = f"  d_on {d_on}: on at t={t_on - t0:.2f}s, car->sign true {math.hypot(p[1]-Wm[0], p[2]-Wm[1]):.2f} m"
            if len(wl):
                aft = [(t, x, a_) for (t, x), a_ in zip(wl, al) if t >= t_on]
                msg += f"; white_line after on: {len(aft)} obs, rel-to-sign " + (", ".join(f"{a_:+.2f}" for _, _, a_ in aft[:40]))
                msg += "; X ahead " + (", ".join(f"{x:.2f}" for _, x, _ in aft[:15]))
            print(msg)
        else:
            print(f"  d_on {d_on}: never (<3 dets)")
