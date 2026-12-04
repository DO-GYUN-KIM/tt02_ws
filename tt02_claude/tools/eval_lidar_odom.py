"""녹화로 LiDAR 위치(ICP+벽) vs 지금 방식(엔코더+조향) 비교. 사용: python3 eval_lidar_odom.py <bag>... [--nowall]
녹화 속 /lane_follow/steer_rad(낸 조향)와 /encoder/hz 로 예측, /scan 으로 ICP. 결과: 끝 위치·방향, ICP 성공률, 처리 ms"""
import sys, glob, math, time, os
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

nowall = '--nowall' in sys.argv
for path in [a for a in sys.argv[1:] if not a.startswith('--')]:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in ('/scan', '/encoder/hz', '/lane_follow/steer_rad') if t in types]))
    ev = []
    while r.has_next():
        tp, d, t = r.read_next(); ev.append((t, tp, deserialize_message(d, get_message(types[tp]))))
    ev.sort(key=lambda x: x[0])
    lo = LidarOdom(dict(wall=not nowall), VEH); dr = np.zeros(3)     # dr = 지금 방식(엔코더+조향만)
    c_prev = None; steer = 0.0; ms = []; ok = 0; n = 0; wu = 0; trace = []
    for t, tp, m in ev:
        if tp == '/lane_follow/steer_rad':
            steer = float(m.data)
        elif tp == '/encoder/hz':
            c = float(m.data[2])
            if c_prev is not None and c >= c_prev:
                ds = (c - c_prev) * VEH.enc_m_per_count
                if 0 < ds < 0.2:
                    lo.predict(ds, steer)
                    dy = ds / VEH.wb * math.tan(steer); th = dr[2] + dy / 2
                    dr = dr + np.array([ds * math.cos(th), ds * math.sin(th), dy])
            c_prev = c
        else:
            P = scan_xy(m, VEH, 8.0)
            t0 = time.perf_counter(); info = lo.on_scan(P); ms.append((time.perf_counter() - t0) * 1e3)
            n += 1; ok += info['icp_ok']; wu += info['wall_used']
            trace.append((t * 1e-9, *lo.pose, *dr))
    T = np.array(trace); ms = np.array(ms[3:])
    path_len = np.sum(np.hypot(np.diff(T[:, 1]), np.diff(T[:, 2])))
    print('## %s%s | 스캔 %d, ICP 성공 %.0f%%, 벽 보정 %.0f%% | 처리 중앙 %.1f / 느린5%% %.1f / 최대 %.1f ms' % (
        os.path.basename(path.rstrip('/')), ' (벽 끔)' if nowall else '', n, 100 * ok / max(n, 1), 100 * wu / max(n, 1),
        np.median(ms), np.percentile(ms, 95), ms.max()))
    print('   LiDAR : 끝 (%.2f, %+.2f) m, 방향 %+.1f°, 경로 %.2f m' % (T[-1, 1], T[-1, 2], math.degrees(T[-1, 3]), path_len))
    print('   지금  : 끝 (%.2f, %+.2f) m, 방향 %+.1f°' % (T[-1, 4], T[-1, 5], math.degrees(T[-1, 6])))
    k = np.linspace(0, len(T) - 1, 8).astype(int)
    print('   시간별 방향 LiDAR/지금:', ' '.join('%.0fs %+.0f/%+.0f' % (T[i, 0] - T[0, 0], math.degrees(T[i, 3]), math.degrees(T[i, 6])) for i in k))
