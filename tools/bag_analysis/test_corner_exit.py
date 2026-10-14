"""corner_exit.py 합성 데이터 시험 (ROS 없이: iter_bag을 가짜 메시지로 바꿔 끼운다).

두 run, 각 2바퀴(15 s 주기)에서 같은 코너(바퀴 시작 후 9 s)에 선을 놓치는 상황을 만들고
에피소드 검출, 같은 자리 대응, 프레임/요약 출력이 나오는지 본다.
  python3 -m pytest tools/bag_analysis/test_corner_exit.py
"""
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import corner_exit as ce  # noqa: E402

LANE = dict(bev_src_px=[228.15, 388.61, 397.51, 392.96, 245.23, 312.83, 374.79, 317.17],
            bev_dst_cm=[30.0, 8.75, 30.0, -8.75, 42.5, 8.75, 42.5, -8.75], px_per_cm=2.0, lookahead_m=0.5)
CFG = {'lane': {'ros__parameters': LANE},
       'drive': {'ros__parameters': {'throttle_us': [1560, 1630, 1680], 'throttle_neutral_us': 1560.0}},
       'controller': {'ros__parameters': {'curvature_slowdown': 0.575, 'steer_gain': 1.0}}}
PERIOD, LAPS, START = 15.0, 2, 2.0


def header(t_ns):
    return NS(stamp=NS(sec=t_ns // 1_000_000_000, nanosec=t_ns % 1_000_000_000))


def ground_image(glare=False):
    bev = ce.Bev(np.reshape(LANE['bev_src_px'], (4, 2)).tolist(), np.reshape(LANE['bev_dst_cm'], (4, 2)).tolist(), 2.0)
    g = np.full((bev.size[1], bev.size[0], 3), 25, np.uint8)
    for y, col in ((15, (255, 255, 255)), (-15, (255, 255, 255)), (35, (0, 220, 230)), (-35, (0, 220, 230))):
        u = int(bev.cm_to_px(0, y)[0])
        cv2.line(g, (u, 0), (u, g.shape[0]), col, 5)
    if glare:
        cv2.circle(g, (bev.size[0] // 2, bev.size[1] - 140), 50, (250, 250, 250), -1)
    return cv2.warpPerspective(g, np.linalg.inv(bev.H), (640, 480))


def fake_bag(phase_shift):
    t0 = 1_700_000_000_000_000_000
    msgs = []
    imgs = {False: ground_image(False), True: ground_image(True)}
    for k in range(int((START + PERIOD * LAPS + 2) * 30)):
        ts = k / 30.0
        t = t0 + int(ts * 1e9)
        stamp = t - 600_000_000                 # 카메라 stamp가 0.6 s 앞섬
        tl = ts - START + phase_shift
        lap_t = tl % PERIOD
        driving = 0 <= ts - START <= PERIOD * LAPS
        corner = driving and 7.0 <= lap_t <= 9.5
        lost = driving and 9.0 <= lap_t <= 9.6
        glare = driving and 8.6 <= lap_t <= 9.6
        steer = 0.33 if corner else 0.1 * math.sin(2 * math.pi * lap_t / PERIOD * 3)
        lat = 0.2 if corner else 0.03
        img = imgs[glare]
        msgs.append((ce.IMG_T, NS(header=header(stamp), height=480, width=640, step=640 * 3, encoding='bgr8',
                                  data=img.tobytes()), t + 5_000_000))
        if k == 0:
            msgs.append((ce.INFO_T, NS(k=[0.0] * 9, d=[], width=640, height=480), t))
        msgs.append((ce.LANE_T, NS(header=header(stamp), valid=not lost, lateral_m=lat, heading_rad=0.0,
                                   curvature=2.0 if corner else 0.0, lookahead_m=0.5, lines_seen=1 if lost else 2,
                                   branch_count=1, confidence=0.3 if lost else 1.0), t + 15_000_000))
        msgs.append((ce.AUTO_T, NS(drive=NS(steering_angle=steer, speed=0.5 if driving else 0.0)), t + 20_000_000))
        msgs.append((ce.OUT_T, NS(data=[1600.0, 1630.0 if driving else 1560.0]), t + 22_000_000))
    return msgs


def test_end_to_end(tmp_path, monkeypatch):
    bags = {'lane_corner_a': fake_bag(0.0), 'lane_corner_b': fake_bag(0.0)}
    for n in bags:
        (tmp_path / n).mkdir()
        (tmp_path / (n + '.yaml')).write_text(yaml.safe_dump(CFG))
        (tmp_path / (n + '.txt')).write_text('abc1234\n')

    def fake_iter(uri, topics):
        for topic, m, t in bags[Path(uri).name]:
            if topic in topics:
                yield topic, m, t
    monkeypatch.setattr(ce, 'iter_bag', fake_iter)
    out = tmp_path / 'analysis'
    assert ce.main([str(tmp_path), '--bags', 'lane_corner_b', 'lane_corner_a', '--ref', 'lane_corner_a',
                    '--out', str(out), '--stride', '3']) == 0
    summary = (out / 'summary.md').read_text()
    rows = list(csvrows(out / 'events.csv'))
    a = [r for r in rows if r['bag'] == 'lane_corner_a' and r['in_run'] == '1']
    # 바퀴마다 코너 이탈 하나 (코너 진입 big_lat + 9.0 s 끊김이 한 에피소드로 묶임)
    assert len(a) == LAPS, a
    for r, lap in zip(a, range(LAPS)):
        assert abs(float(r['t_run']) - (7.0 + PERIOD * lap)) < 0.2
        assert int(r['n_invalid']) > 0
        assert 'R' != r['turn']
    assert float(a[0]['sat_pre_frac']) >= 0 and float(a[0]['glare_ratio']) > 2.0
    m = list(csvrows(out / 'matches.csv'))
    cross = [x for x in m if x['src'] == 'lane_corner_a' and x['dst'] == 'lane_corner_b']
    assert cross and all(x['dst_ep'] != '-' for x in cross), cross
    assert any('같은 run' in x['dst'] and float(x['corr']) > 0.8 for x in m)
    assert '중앙 0.605 s' in summary                  # 카메라 stamp 지연 (0.6 s + 수신 5 ms)
    pngs = list((out / 'lane_corner_a').glob('E01_*.png'))
    assert len(pngs) >= 6
    assert (out / 'lane_corner_a' / 'timeline.png').exists() and (out / 'compare_steer.png').exists()


def csvrows(p):
    import csv
    with open(p) as f:
        yield from csv.DictReader(f)
