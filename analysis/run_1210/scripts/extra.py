#!/usr/bin/env python3
"""segments.py 보충: (1) 코너 C1·C2 를 /odom 방향으로 잘라 따로 봄 (2) 서행이 걸린 흰 선마다 실제 감속 비율.

C1 = 방향이 처음 -10° 를 지나 -80° 에 닿을 때까지 (출발선에서 놓은 녹화만: odom 방향 = 도면 방향)
C2 = 그다음 -100° 를 지나 -170° 에 닿을 때까지
서행 비율 = 흰 선 이벤트 뒤 3 s 평균 v_enc / 이벤트 직전 0.2 s 평균 v_enc
사용: python3 extra.py <bag_dir> <out_dir>  -> <out_dir>/json/<bag>_extra.json
"""
import json
import math
import os
import re
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from segments import read, runs, STEER_SAT  # noqa: E402


def main(bag, out):
    meta = yaml.safe_load(open(os.path.join(bag, 'metadata.yaml')))['rosbag2_bagfile_information']
    t0 = meta['starting_time']['nanoseconds_since_epoch']
    name = os.path.basename(bag.rstrip('/'))
    od, lt, dbg, st, ev = [], [], [], [], []
    for tp, m, ts in read(bag, ['/odom', '/lane_to_drive/state', '/lane_follow/debug', '/lane_follow/steer_rad', '/mission/event']):
        t = (ts - t0) / 1e9
        if tp == '/odom':
            q = m.pose.pose.orientation
            od.append((t, math.degrees(2 * math.atan2(q.z, q.w))))
        elif tp == '/lane_to_drive/state':
            lt.append((t, m.data[3]))
        elif tp == '/lane_follow/debug':
            dbg.append((t, len(m.data) > 6 and m.data[6] >= 4))
        elif tp == '/lane_follow/steer_rad':
            st.append((t, m.data))
        else:
            ev.append((t, m.data))
    vt = np.array([x[0] for x in lt]); vv = np.array([x[1] for x in lt])

    def vmean(a, b):
        m = (vt >= a) & (vt < b)
        return round(float(vv[m].mean()), 3) if m.any() else None

    def stats(a, b):
        m = (vt >= a) & (vt < b)
        sw = [x for x in st if a <= x[0] < b]; dw = [x for x in dbg if a <= x[0] < b]
        tt = [x[0] for x in sw]
        return dict(t0=round(a, 2), t1=round(b, 2), dur=round(b - a, 2),
                    v_mean=vmean(a, b), v_min=round(float(vv[m].min()), 3) if m.any() else None,
                    steer_sat=[['L' if s > 0 else 'R', round(p, 2), round(q, 2)] for s in (1, -1)
                               for p, q in runs(tt, [s * x[1] > STEER_SAT for x in sw], 1.0)],
                    lane_lost=[[round(p, 2), round(q, 2)] for p, q in runs([x[0] for x in dw], [x[1] for x in dw], 0.5)])
    res = dict(bag=name)
    # 코너 (출발선 녹화만 의미 있음)
    if 'corner1' in name:
        def cross(after, cond):
            return next((t for t, h in od if t > after and cond(h)), None)
        a = cross(0, lambda h: h < -10); b = cross(a or 1e9, lambda h: h < -80)
        if a and b:
            res['C1'] = stats(a, b)
        elif a:
            res['C1'] = dict(note='-80° 에 못 닿음', **stats(a, od[-1][0]))
        c = cross(b or 1e9, lambda h: h < -100) if b else None
        d = cross(c or 1e9, lambda h: abs(h) > 170) if c else None
        if c and d:
            res['C2'] = stats(c, d)
    # 서행 흰 선
    sl = []
    for t, e in ev:
        mm = re.search(r'^(\S+) (.*?): 흰 가로선 \(남은 ([-+\d.]+) m\) -> 속도 상한 ([\d.]+)$', e)
        if mm and float(mm.group(4)) > 0.0:
            ve = vmean(t - 0.2, t)
            v3 = vmean(t, t + 3.0)
            sl.append(dict(t=round(t, 2), mission=mm.group(2), cap=round(float(mm.group(4)), 3), v_entry=ve, v_3s=v3,
                           ratio=round(v3 / ve, 2) if ve and v3 is not None and ve > 0.05 else None))
    res['slow_lines'] = sl
    json.dump(res, open(os.path.join(out, 'json', name + '_extra.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
