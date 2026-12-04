"""원 돌기 녹화 분석 (12-03): 실제 회전반경·조향각. 두 방법:
 (1) LiDAR 위치(ICP+벽) 궤적에 원 맞춤 (2) 엔코더 거리 / LiDAR 방향 변화.
조향 출력이 끝값으로 일정하고 움직이는(엔코더 증가) 구간만, 방향 변화율이 튀는 곳(걸림)은 뺌.
사용: python3 circle_fit.py <bag>..."""
import sys, glob, math, os
import numpy as np
sys.path.insert(0, '/home/KNU/tt02_ws_song2/src/tt02_mission_test')
sys.path.insert(0, '/home/KNU/tt02_ws_song2/src/tt02_common')
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from tt02_mission_test.lidar_odom_core import LidarOdom
from tt02_common.geom import scan_xy
from tt02_common.vehicle import load_yaml
VEH = load_yaml()                       # tt02_bringup/config/vehicle.yaml (12-04 정리 C)

WB, K0 = VEH.wb, VEH.enc_m_per_count
for path in sys.argv[1:]:
    name = os.path.basename(path.rstrip('/'))
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in ('/scan', '/encoder/hz', '/lane_follow/steer_rad', '/drive/output_us') if t in types]))
    ev = []
    while r.has_next():
        tp, d, t = r.read_next(); ev.append((t * 1e-9, tp, deserialize_message(d, get_message(types[tp]))))
    ev.sort(key=lambda x: x[0])
    lo = LidarOdom({}, VEH); cp = None; steer = 0.0; dist = 0.0; us = 0.0; rows = []; uss = []
    for t, tp, m in ev:
        if tp == '/lane_follow/steer_rad':
            steer = float(m.data)
        elif tp == '/drive/output_us':
            us = float(m.data[0]); uss.append(us)
        elif tp == '/encoder/hz':
            c = float(m.data[2])
            if cp is not None and c >= cp:
                ds = (c - cp) * K0
                if 0 < ds < 0.2:
                    lo.predict(ds, steer); dist += ds
            cp = c
        else:
            info = lo.on_scan(scan_xy(m, VEH, 8.0))
            rows.append((t, dist, *lo.pose, us, info['icp_ok']))
    R = np.array(rows)
    if len(R) < 10:
        print(name, '데이터 부족'); continue
    u = np.array(uss); end = u.max() if np.median(u[u > 1700]) > 1700 else u.min() if len(u[u < 1500]) else np.nan
    sat = (np.abs(R[:, 5] - (u.max() if 'left' in name else u.min())) < 3)
    yaw = np.unwrap(R[:, 4])
    # 방향 변화율 / 거리 변화율 구간별(0.3 s) 곡률 -> 튀는 곳 제외
    k_seg = []; keep = np.zeros(len(R), bool)
    for i in range(len(R) - 3):
        dd = R[i + 3, 1] - R[i, 1]
        if dd > 0.04 and sat[i] and sat[i + 3] and R[i:i + 4, 6].min() > 0:
            k_seg.append((yaw[i + 3] - yaw[i]) / dd); keep[i:i + 4] = True
    k_seg = np.array(k_seg)
    if len(k_seg) < 5:
        print(name, '끝값 일정 구간 부족 (n=%d)' % len(k_seg)); continue
    med = np.median(k_seg); good = np.abs(k_seg - med) < 0.25 * abs(med)       # 걸려서 튄 구간 빼기
    k2 = np.median(k_seg[good])
    # 원 맞춤 (keep 구간 점)
    P = R[keep][:, 2:4]
    A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1)
    cx, cy, c0 = np.linalg.lstsq(A, b, rcond=None)[0]; Rc = math.sqrt(c0 + cx * cx + cy * cy)
    res = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - Rc)
    R2 = 1 / abs(k2)
    for nm, rad in (('원 맞춤', Rc), ('엔코더/방향', R2)):
        ang = math.atan(WB / rad)
        print('%-24s 끝값 %4.0f µs | %-10s 반경 %.3f m -> 실제 조향 %.3f rad (명령 0.33 의 %.2f배)%s' % (
            name, u.max() if 'left' in name else u.min(), nm, rad, ang, ang / 0.33,
            ' | 원 잔차 %.3f m, 점 %d' % (np.median(res), len(P)) if nm == '원 맞춤' else ' | 구간 %d (튐 %d 제외)' % (len(k_seg), (~good).sum())))
