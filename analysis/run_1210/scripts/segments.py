#!/usr/bin/env python3
"""12-10 녹화를 미션 구간별로 나눔 (읽기만, 영상 디코드 없음).

사용: python3 segments.py <bag_dir> <out_dir>
  -> <out_dir>/json/<bag>.json (구간별 수치), <out_dir>/img/<bag>_<구간>.jpg (구간 가운데 시각 카메라 jpg 원본 바이트)

구간 = /mission/state[0] (mission.yaml 목록 번호) 가 바뀌는 곳.
  추가로 지그재그 미션 step 0 (서행 표지판 기다림) = C1, 회피 미션에서 /avoid/state[0]==1 되기 전 = C2 로 따로 뗌.
속도 = /lane_to_drive/state[3] v_enc (엔코더 실측 m/s).
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

MISSIONS = ['감속구간(2)', '지그재그(4)', '횡단보도(5)', '회피+갈림길(6,7)', '콘(8)', '서행+신호등(9,10)', '주차(11)']
SHORT = {'감속구간(2)': 'm2_slowzone', 'C1': 'c1', '지그재그(4)': 'm4_zigzag', '횡단보도(5)': 'm5_crosswalk', 'C2': 'c2',
         '회피+갈림길(6,7)': 'm6_7_avoid_fork', '콘(8)': 'm8_cone', '서행+신호등(9,10)': 'm9_10_slow_light',
         '주차(11)': 'm11_park', '대기': 'wait', '끝': 'end'}
NAMES_V8C = ['slow_down', 'no_speed_limit', 'parking', 'fork_a', 'fork_b', 'light_stop', 'light_go', 'road_slow',
             'road_crosswalk', 'road_a', 'road_b', 'box', 'cone']
START_POSE = (1.01, 5.58, 0.0)       # mission.yaml start_pose (출발선에서 놓았을 때만 맞음)
STEER_SAT = 0.29                     # vehicle.yaml 끝 -0.328 / +0.311 rad 근처
TOPICS = ['/mission/state', '/mission/event', '/lane_to_drive/state', '/odom', '/lane/points', '/drive', '/scan',
          '/lane_follow/debug', '/lane_follow/steer_rad', '/det/boxes', '/fork/state', '/avoid/state', '/cone/state',
          '/park/state', '/light/front', '/camera/image_raw/compressed']
IMG = '/camera/image_raw/compressed'


def read(bag, topics):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    cls = {}
    while r.has_next():
        tp, raw, ts = r.read_next()
        if tp not in cls:
            cls[tp] = get_message(types[tp])
        yield tp, deserialize_message(raw, cls[tp]), ts


def hz_stats(ts):
    """메시지 시각 목록 -> (평균 Hz, 간격으로 본 5% Hz, 가장 긴 공백 s)"""
    ts = np.asarray(ts)
    if len(ts) < 2:
        return 0.0, 0.0, None
    dt = np.diff(ts)
    mean = (len(ts) - 1) / (ts[-1] - ts[0]) if ts[-1] > ts[0] else 0.0
    p5 = 1.0 / np.percentile(dt, 95) if np.percentile(dt, 95) > 0 else 0.0
    return float(mean), float(p5), float(dt.max())


def runs(t, mask, min_s):
    """mask 가 참인 연속 구간 중 min_s 넘는 것 -> [(시작, 끝)]"""
    out = []; s = None
    for ti, m in zip(t, mask):
        if m and s is None:
            s = ti
        elif not m and s is not None:
            if ti - s > min_s:
                out.append((s, ti))
            s = None
    if s is not None and len(t) and t[-1] - s > min_s:
        out.append((s, t[-1]))
    return out


def to_map(x, y, a):
    x0, y0, a0 = START_POSE
    c, s = math.cos(a0), math.sin(a0)
    return x0 + c * x - s * y, y0 + s * x + c * y, a0 + a


def main(bag, out):
    meta = yaml.safe_load(open(os.path.join(bag, 'metadata.yaml')))['rosbag2_bagfile_information']
    t0 = meta['starting_time']['nanoseconds_since_epoch']
    dur = meta['duration']['nanoseconds'] / 1e9
    name = os.path.basename(bag.rstrip('/'))
    D = defaultdict(list)
    for tp, m, ts in read(bag, [t for t in TOPICS if t != IMG]):
        t = (ts - t0) / 1e9
        if tp == '/mission/event':
            D[tp].append((t, m.data))
        elif tp == '/odom':
            p = m.pose.pose; q = p.orientation
            D[tp].append((t, p.position.x, p.position.y, 2 * math.atan2(q.z, q.w)))
        elif tp in ('/lane/points', '/drive', '/scan'):
            D[tp].append((t,))
        elif tp == '/lane_follow/steer_rad':
            D[tp].append((t, m.data))
        else:
            D[tp].append((t, list(m.data)))

    ms = D['/mission/state']
    if not ms:
        json.dump(dict(bag=name, dur=dur, segments=[], note='/mission/state 없음'), open(os.path.join(out, 'json', name + '.json'), 'w'),
                  ensure_ascii=False, indent=1)
        return
    av = D['/avoid/state']
    first_avoid = lambda a, b: next((t for t, d in av if a <= t < b and d and d[0] > 0.5), None)

    # 미션 구간 나누기 (+ C1, C2)
    def label(d):
        i = int(d[0])
        if i < 0:
            return '대기'
        if d[11] > 0.5 or i >= len(MISSIONS):
            return '끝'
        return MISSIONS[i]
    segs = []
    cur = None
    for t, d in ms:
        lb = label(d)
        if lb == '지그재그(4)' and int(d[1]) == 0:
            lb = 'C1'
        if cur is None or lb != cur['name']:
            if cur:
                cur['t1'] = t
            cur = dict(name=lb, t0=t, t1=None); segs.append(cur)
    cur['t1'] = dur
    # C2: 회피 미션 안 회피 모드 들어가기 전
    out_segs = []
    for s in segs:
        if s['name'] == '회피+갈림길(6,7)':
            ta = first_avoid(s['t0'], s['t1'])
            if ta is not None and ta - s['t0'] > 0.3:
                out_segs.append(dict(name='C2', t0=s['t0'], t1=ta))
                out_segs.append(dict(name=s['name'], t0=ta, t1=s['t1']))
                continue
            if ta is None:
                out_segs.append(dict(name='C2', t0=s['t0'], t1=s['t1'], note='회피 모드 안 켜짐'))
                continue
        out_segs.append(s)
    segs = out_segs

    lt = D['/lane_to_drive/state']
    vt = np.array([t for t, d in lt]); vv = np.array([d[3] for t, d in lt]); fault = np.array([d[6] for t, d in lt])
    vtgt = np.array([d[2] for t, d in lt])
    odom = D['/odom']
    dbg = D['/lane_follow/debug']
    ev = D['/mission/event']
    st = D['/lane_follow/steer_rad']
    det = D['/det/boxes']
    t_last_any = max(x[-1][0] for x in D.values() if x)
    lane_ts = [x[0] for x in D['/lane/points']]

    def win(arr, a, b):
        return [x for x in arr if a <= x[0] < b]

    def v_at(t, w=0.2):
        m = (vt >= t - w) & (vt <= t)
        return float(vv[m].mean()) if m.any() else None

    res = []
    for k, s in enumerate(segs):
        a, b = s['t0'], s['t1']
        r = dict(bag=name, seg=s['name'], t0=round(a, 2), t1=round(b, 2), dur=round(b - a, 2), notes=[])
        if s.get('note'):
            r['notes'].append(s['note'])
        m = (vt >= a) & (vt < b)
        if m.any():
            r['v_mean'] = round(float(vv[m].mean()), 3); r['v_min'] = round(float(vv[m].min()), 3)
            r['v_max'] = round(float(vv[m].max()), 3)
            r['vtgt_mean'] = round(float(vtgt[m].mean()), 3)
            ve = v_at(a)
            m3 = (vt >= a) & (vt < min(b, a + 3.0))
            r['v_entry'] = None if ve is None else round(ve, 3)
            r['v_first3s'] = round(float(vv[m3].mean()), 3) if m3.any() else None
            r['slow_ratio'] = round(r['v_first3s'] / ve, 2) if ve and ve > 0.05 and r['v_first3s'] is not None else None
            stops = runs(vt[m], vv[m] < 0.03, 0.5)
            # 출발 전/처음 정지는 빼지 않고 다 적음
            r['stops'] = []
            for s0, s1 in stops:
                po = [o for o in odom if s0 <= o[0] <= s1]
                p = None
                if po:
                    x, y, h = po[0][1:]
                    p = dict(odom=[round(x, 2), round(y, 2)], map_if_startline=[round(c, 2) for c in to_map(x, y, h)[:2]])
                r['stops'].append(dict(t0=round(s0, 2), t1=round(s1, 2), pos=p))
            if (fault[m] > 0.5).any():
                r['notes'].append(f'lane_to_drive fault {sorted(set(int(f) for f in fault[m] if f > 0.5))}')
        # Hz
        lw = [t for t in lane_ts if a <= t < b]
        r['lane_hz'], r['lane_hz_p5'], gap = hz_stats(lw)
        r['lane_gap_max_s'] = None if gap is None else round(gap, 2)
        dw = [x[0] for x in win(D['/drive'], a, b)]
        r['drive_hz'], r['drive_hz_p5'], _ = hz_stats(dw)
        for kk in ('lane_hz', 'lane_hz_p5', 'drive_hz', 'drive_hz_p5'):
            r[kk] = round(r[kk], 1)
        # 센서 공백
        for tp in ('/scan', '/lane/points', '/drive'):
            ts_ = [x[0] for x in win(D[tp], a, b)]
            if len(ts_) > 1:
                g = np.diff(ts_)
                if g.max() > 0.5:
                    r['notes'].append(f'{tp} 공백 {g.max():.2f} s (t {ts_[int(g.argmax())]:.1f})')
        # 차선 잃음 (debug[6]: 4 hold, 5 lost)
        dw_ = win(dbg, a, b)
        if dw_:
            tt = [x[0] for x in dw_]; mo = [len(x[1]) > 6 and x[1][6] >= 4 for x in dw_]
            lost = runs(tt, mo, 0.5)
            r['lane_lost'] = [[round(p, 2), round(q, 2)] for p, q in lost]
        else:
            r['lane_lost'] = []
        # 조향 끝 1 s 넘게
        sw = win(st, a, b)
        if sw:
            tt = [x[0] for x in sw]
            satL = runs(tt, [x[1] > STEER_SAT for x in sw], 1.0)
            satR = runs(tt, [x[1] < -STEER_SAT for x in sw], 1.0)
            r['steer_sat'] = [['L', round(p, 2), round(q, 2)] for p, q in satL] + [['R', round(p, 2), round(q, 2)] for p, q in satR]
            r['steer_absmax'] = round(max(abs(x[1]) for x in sw), 3)
        else:
            r['steer_sat'] = []
        # YOLO
        cls = defaultdict(lambda: [0, 0.0])
        for t, d in win(det, a, b):
            n = int(d[1]) if len(d) > 1 else 0
            for i in range(n):
                c = d[2 + 8 * i: 10 + 8 * i]
                if len(c) < 8:
                    break
                kk = int(c[0])
                if 0 <= kk < len(NAMES_V8C):
                    e = cls[NAMES_V8C[kk]]; e[0] += 1; e[1] = max(e[1], c[1])
        r['yolo'] = {k_: [v[0], round(v[1], 2)] for k_, v in sorted(cls.items())}
        # 모드/상태 바뀜
        chg = []
        for tp, idx, nm in (('/avoid/state', 0, 'avoid'), ('/cone/state', 0, 'cone단계'), ('/park/state', 0, 'park'),
                            ('/mission/state', 2, 'mode')):
            prev = None
            for t, d in D[tp]:
                if not d:
                    continue
                v = int(round(d[idx]))
                if prev is not None and v != prev and a <= t < b:
                    chg.append([round(t, 2), f'{nm} {prev}->{v}'])
                prev = v
        r['changes'] = sorted(chg)
        r['events'] = [[round(t, 2), e] for t, e in ev if a - 0.05 <= t < b + 0.05]
        lf = [x for x in D['/light/front'] if a <= x[0] < b and x[1]]
        if lf:
            cols = defaultdict(int)
            for t, d in lf:
                cols[int(d[0])] += 1
            r['light_front'] = dict(cols)
        # 갈림길
        if s['name'] == '회피+갈림길(6,7)':
            fs = [x for x in D['/fork/state'] if a - 1 <= x[0] < b + 1]
            fk = dict(det_fork_a=r['yolo'].get('fork_a'), det_fork_b=r['yolo'].get('fork_b'))
            lock = next(((t, d) for t, d in fs if len(d) > 2 and d[1] > 0.5), None)
            if lock:
                t, d = lock
                fk.update(lock_t=round(t, 2), choice={0: '모름', 1: 'A', 2: 'B'}.get(int(round(d[2]))), SA=round(d[3], 2), SB=round(d[4], 2),
                          ratio=round(d[5], 2), votes_A=int(d[8]) if len(d) > 8 else None, votes_B=int(d[9]) if len(d) > 9 else None)
            else:
                fk['choice'] = '확정 없음'
            fk['floor_check'] = sorted(set(int(round(d[6])) for t, d in fs if len(d) > 6))
            fk['done'] = any(len(d) > 7 and d[7] > 0.5 for t, d in fs)
            last = fs[-1][1] if fs else None
            if last:
                fk['last_votes'] = [int(last[8]), int(last[9])] if len(last) > 9 else None
            # 실제 간 쪽: 섬(도면 x 2.53~4.26) 안 odom y 와 섬 앞(x 4.3~5.0) y 비교. 출발선 놓기(start_pose) 가정
            ob = [(t,) + to_map(x, y, h) for t, x, y, h in odom if a <= t < b + 3]
            pre = [p[2] for p in ob if 4.3 <= p[1] <= 5.0]
            isl = [p[2] for p in ob if 2.8 <= p[1] <= 4.0]
            if pre and isl:
                dy = float(np.mean(isl) - np.mean(pre))
                fk['driven'] = dict(y_before=round(float(np.mean(pre)), 2), y_island=round(float(np.mean(isl)), 2), dy=round(dy, 2),
                                    side='A(아래)' if dy < -0.1 else ('B(위)' if dy > 0.1 else '모름(차이 작음)'))
            else:
                fk['driven'] = '모름 (odom 이 섬 구간을 안 지남)'
            r['fork'] = fk
        # 주차
        if s['name'] == '주차(11)':
            ps = [x for x in D['/park/state'] if a <= x[0] < b]
            if ps:
                t, d = ps[-1]
                r['park'] = dict(final_state={0: 'WAIT', 1: 'SEARCH', 2: 'TURN', 3: 'STOP'}.get(int(d[0]), d[0]),
                                 park_pose=[round(v, 2) for v in d[1:4]], slot=[round(v, 2) for v in d[4:6]],
                                 src={0: '없음', 1: 'LiDAR', 2: '카메라'}.get(int(d[6]), d[6]),
                                 first_stop_t=next((round(t_, 2) for t_, d_ in ps if int(d_[0]) == 3), None))
        # 위치
        ow = [o for o in odom if a <= o[0] < b]
        if ow:
            r['odom_start'] = [round(v, 2) for v in ow[0][1:3]]; r['odom_end'] = [round(v, 2) for v in ow[-1][1:3]]
            r['map_end_if_startline'] = [round(v, 2) for v in to_map(*ow[-1][1:])[:2]]
            r['heading_end_deg'] = round(math.degrees(ow[-1][3]), 1)
        # 끝난 이유
        if k + 1 < len(segs):
            nxt = segs[k + 1]['name']
            why = [e for t, e in ev if abs(t - b) < 0.2 and '시작' in e]
            r['end'] = f'다음 구간 ({nxt})' + (f': {why[0].split(" ", 1)[-1]}' if why else '')
        else:
            v_end = v_at(dur, 0.3)
            lane_end = lane_ts[-1] if lane_ts else 0
            if lane_ts and dur - lane_end > 1.0 and t_last_any - lane_end > 1.0:
                r['end'] = f'노드 멈춤 의심: /lane/points 가 녹화 끝 {dur - lane_end:.1f} s 전에 끊김'
            elif v_end is not None and (v_end < 0.05 or (len(vt) and vv[vt > dur - 0.3].max(initial=0) < 0.05)):
                r['end'] = '차 정지 상태로 녹화 끝'
            else:
                r['end'] = f'움직이는 중 녹화 끝 (끝 속도 {v_end:.2f} m/s, 사람이 끔으로 보임)' if v_end is not None else '녹화 끝'
        res.append(r)

    # 사진: 구간 가운데 시각에 가장 가까운 jpg 원본 (디코드 없음)
    want = {k: (s['t0'] + s['t1']) / 2 for k, s in enumerate(segs)}
    best = {}
    for tp, m, ts in read(bag, [IMG]):
        t = (ts - t0) / 1e9
        for k, tm in want.items():
            if k not in best or abs(t - tm) < best[k][0]:
                if abs(t - tm) < 1.0:
                    best[k] = (abs(t - tm), t, bytes(m.data))
    os.makedirs(os.path.join(out, 'img'), exist_ok=True)
    for k, (dt, t, data) in best.items():
        fn = f"{name.replace('race_run_1210_', '')}_{k:02d}_{SHORT.get(segs[k]['name'], 'x')}.jpg"
        open(os.path.join(out, 'img', fn), 'wb').write(data)
        res[k]['img'] = 'img/' + fn
    json.dump(dict(bag=name, dur=round(dur, 2), segments=res), open(os.path.join(out, 'json', name + '.json'), 'w'),
              ensure_ascii=False, indent=1)
    print(name, [(r['seg'], r['dur']) for r in res])


if __name__ == '__main__':
    os.makedirs(os.path.join(sys.argv[2], 'json'), exist_ok=True)
    main(sys.argv[1], sys.argv[2])
