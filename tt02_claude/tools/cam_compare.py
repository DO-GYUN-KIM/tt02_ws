"""카메라 각도 비교 (12-03): 녹화마다 (1) 첫 장면 사진을 한 장에 모음 (2) /lane/points 로 BEV 차선 폭·중심 (x 0.6~0.9 m) 중앙값.
카메라가 숙여지거나 돌아가면 같은 직선 차선인데 BEV 폭(정상 약 0.5 m)과 중심이 바뀜.
사용: python3 cam_compare.py <출력.png> <bag>..."""
import sys, glob, os
import numpy as np, cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs_py import point_cloud2

out = sys.argv[1]; tiles = []
for path in sys.argv[2:]:
    name = os.path.basename(path.rstrip('/'))
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = [t for t in ('/camera/image_raw/compressed', '/lane/points') if t in types]
    r.set_filter(rosbag2_py.StorageFilter(topics=want))
    img = None; W = []; C = []; n = 0
    while r.has_next():
        tp, d, t = r.read_next()
        if tp == '/camera/image_raw/compressed':
            if img is None:
                m = deserialize_message(d, get_message(types[tp])); img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
            continue
        n += 1
        if n % 3:
            continue
        m = deserialize_message(d, get_message(types[tp]))
        P = np.array([[p[0], p[1]] for p in point_cloud2.read_points(m, field_names=('x', 'y'), skip_nans=True)], float).reshape(-1, 2)
        Q = P[(P[:, 0] > 0.6) & (P[:, 0] < 0.9)]
        L = Q[Q[:, 1] > 0]; R = Q[Q[:, 1] < 0]
        if len(L) > 5 and len(R) > 5:
            yl, yr = np.median(L[:, 1]), np.median(R[:, 1])
            if 0.3 < yl - yr < 1.0:
                W.append(yl - yr); C.append((yl + yr) / 2)
    wm = np.median(W) if W else float('nan'); cm = np.median(C) if C else float('nan')
    print('%-32s BEV 폭 중앙 %.3f m (n=%d, 25~75%% %.3f~%.3f) | 중심 %+.3f m' % (name, wm, len(W), *(np.percentile(W, [25, 75]) if W else (np.nan, np.nan)), cm))
    if img is not None:
        im = cv2.resize(img, (320, 240)); cv2.line(im, (0, 120), (320, 120), (0, 255, 255), 1)
        cv2.putText(im, name.replace('_run_1203', '')[:22], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.putText(im, 'BEV w %.2f c %+.2f' % (wm, cm), (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        tiles.append(im)
cols = 4; rows = (len(tiles) + cols - 1) // cols
blank = np.zeros_like(tiles[0])
grid = np.vstack([np.hstack([tiles[i] if i < len(tiles) else blank for i in range(r_ * cols, r_ * cols + cols)]) for r_ in range(rows)])
cv2.imwrite(out, grid); print('saved', out)
