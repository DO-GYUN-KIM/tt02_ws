"""회피 녹화 요약 (12-02 an_all 재작성). 사용: python3 an_avoid_runs.py <bag 폴더>...
회피 구간마다: 시작 시각, 시작 순간 앞 물체(뒷축 기준 x, 옆 y 범위), 길 없음 횟수, 끝 위치, 방향 최대, 계획 ms"""
import sys, math, glob, os
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.cluster.hierarchy import fcluster, linkage

FRONT = 0.3225


def scan_xy(m, rmin=0.18):
    r = np.asarray(m.ranges, float); a = m.angle_min + np.arange(len(r)) * m.angle_increment + math.pi
    ok = np.isfinite(r) & (r > max(m.range_min, rmin)) & (r < 3.5)
    return np.c_[0.283 + r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


for path in sys.argv[1:]:
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in ('/avoid/state', '/scan', '/encoder/hz') if t in types]))
    S, SC, E = [], [], []
    while r.has_next():
        tp, d, t = r.read_next(); m = deserialize_message(d, get_message(types[tp])); t *= 1e-9
        if tp == '/avoid/state': S.append((t, np.array(m.data)))
        elif tp == '/scan': SC.append((t, m))
        else: E.append((t, m.data[2]))
    S.sort(key=lambda x: x[0]); SC.sort(key=lambda x: x[0]); E.sort(key=lambda x: x[0])
    name = os.path.basename(path.rstrip('/'))
    dist = (E[-1][1] - E[0][1]) * 0.000887 if E else float('nan')
    print('##', name, '| 길이 %.1f s, 엔코더 %.1f m, LiDAR %.1f Hz' % (S[-1][0] - S[0][0] if S else 0, dist, (len(SC) - 1) / (SC[-1][0] - SC[0][0])))
    if not S:
        continue
    T = np.array([x[0] for x in S]); A = np.array([x[1] for x in S]); t0 = T[0]; m = A[:, 0]
    starts = np.nonzero((m == 1) & np.r_[True, m[:-1] == 0])[0]
    if not len(starts):
        print('   회피 시작 없음')
    for i0 in starts:
        i1 = i0 + (np.argmax(m[i0:] == 0) if (m[i0:] == 0).any() else len(m) - 1 - i0)
        sc = [s for t, s in SC if t >= T[i0] - 0.15][:2]
        boxes = []
        if sc:
            P = np.vstack([scan_xy(s) for s in sc]); P = P[(np.abs(P[:, 1]) < 0.81) & (P[:, 0] > 0.3)]
            if len(P) > 3:
                lab = fcluster(linkage(P, 'single'), 0.08, 'distance')
                for c in np.unique(lab):
                    q = P[lab == c]
                    if len(q) >= 4:
                        boxes.append('x %.2f y %+.2f~%+.2f' % (q[:, 0].min(), q[:, 1].min(), q[:, 1].max()))
        seg = A[i0:i1 + 1]
        print('   %.1f~%.1f s | 시작 앞 물체: %s | 길 없음 %d회 | 끝 s %.2f d %+.2f | 방향 최대 %.0f° | 계획 중앙 %.1f / 최대 %.1f ms' % (
            T[i0] - t0, T[i1] - t0, '; '.join(boxes[:4]) or '없음', seg[:, 6].max(), seg[-1, 1], seg[-1, 2],
            math.degrees(np.abs(seg[:, 3]).max()), np.median(seg[:, 5]), seg[:, 5].max()))
