"""녹화로 조향 보정 맞추기 (12-03): LiDAR 위치(ICP+벽)로 잰 실제 회전 vs 낸 조향 명령.
0.5 초 구간마다 실제 곡률 k = Δ방향/Δ거리, 명령 곡률 k_cmd = tan(δ_cmd)/WB. 좌(+)·우(-) 따로 k = a·k_cmd 맞춤.
사용: python3 fit_steer.py <bag>..."""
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
SEG = []
for path in sys.argv[1:]:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    if '/lane_follow/steer_rad' not in types:
        continue
    r.set_filter(rosbag2_py.StorageFilter(topics=['/scan', '/encoder/hz', '/lane_follow/steer_rad']))
    ev = []
    while r.has_next():
        tp, d, t = r.read_next(); ev.append((t * 1e-9, tp, deserialize_message(d, get_message(types[tp]))))
    ev.sort(key=lambda x: x[0])
    lo = LidarOdom({}, VEH); cp = None; steer = 0.0; dist = 0.0; rows = []; sh = []
    for t, tp, m in ev:
        if tp == '/lane_follow/steer_rad':
            steer = float(m.data); sh.append((t, steer))
        elif tp == '/encoder/hz':
            c = float(m.data[2])
            if cp is not None and c >= cp:
                ds = (c - cp) * K0
                if 0 < ds < 0.2:
                    lo.predict(ds, steer); dist += ds
            cp = c
        else:
            info = lo.on_scan(scan_xy(m, VEH, 8.0))
            rows.append((t, dist, lo.pose[2], info['icp_ok']))
    R = np.array(rows); S = np.array(sh)
    if len(R) < 10 or len(S) < 10:
        continue
    for i in range(0, len(R) - 5, 5):
        a, b = R[i], R[i + 5]
        dd = b[1] - a[1]
        if dd < 0.08 or R[i:i + 6, 3].mean() < 0.99:
            continue
        sel = (S[:, 0] >= a[0] - 0.15) & (S[:, 0] < b[0] - 0.15)          # 조향은 약 0.15 s 먼저 낸 것이 회전에 나타남 [가정]
        if sel.sum() < 3:
            continue
        dc = S[sel, 1]
        if dc.std() > 0.05:                                              # 구간 안에서 조향이 크게 바뀐 곳은 뺌
            continue
        dyaw = math.atan2(math.sin(b[2] - a[2]), math.cos(b[2] - a[2]))
        SEG.append((float(dc.mean()), dyaw / dd, os.path.basename(path.rstrip('/'))))
A = np.array([(s[0], s[1]) for s in SEG])
print('구간 수', len(A), '녹화', len(set(s[2] for s in SEG)))
kc = np.tan(A[:, 0]) / WB
for name, m in (('왼쪽(+)', A[:, 0] > 0.03), ('오른쪽(-)', A[:, 0] < -0.03), ('거의 0', np.abs(A[:, 0]) <= 0.03)):
    if m.sum() < 5:
        print(name, '구간 부족', m.sum()); continue
    if name == '거의 0':
        print('%s: 구간 %d, 실제 곡률 중앙 %+.3f /m (반경 %s)' % (name, m.sum(), np.median(A[m, 1]), '%.1f m' % (1 / abs(np.median(A[m, 1]))) if abs(np.median(A[m, 1])) > 1e-3 else '직진'))
        continue
    a = np.sum(kc[m] * A[m, 1]) / np.sum(kc[m] ** 2)
    res = A[m, 1] - a * kc[m]
    # 명령 크기별
    bins = [0.03, 0.1, 0.2, 0.4]
    det = []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        mm = m & (np.abs(A[:, 0]) >= lo_) & (np.abs(A[:, 0]) < hi_)
        if mm.sum() >= 3:
            det.append('|명령| %.2f~%.2f rad: 실제/명령 곡률 중앙 %.2f (n=%d)' % (lo_, hi_, np.median(A[mm, 1] / kc[mm]), mm.sum()))
    print('%s: 구간 %d, 실제 곡률 = %.2f × 명령 곡률 (잔차 %.2f /m) | %s' % (name, m.sum(), a, res.std(), ' / '.join(det)))
