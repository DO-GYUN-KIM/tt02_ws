#!/usr/bin/env python3
"""json/*.json (segments.py) + 판정(VERDICT, 사람이 index.md 쓰면서 정함) -> segments.csv"""
import csv
import glob
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGNAME = {'C1': '위직선끝(C1 앞)'}
# (녹화 시각, 구간) -> (판정, 한 줄 이유). 구간 이름은 segments.py 이름
V = {
    ('140546', '대기'): ('미도달', '출발 신호(/mission/go) 없이 52 s 대기만 함'),
    ('141150', '대기'): ('미도달', '출발 신호 없이 28 s 대기만 함 (대기 중 차선 잃음·조향 끝)'),
    ('141454', '감속구간(2)'): ('통과', '표지판·흰 선 2개, 서행 실측 0.73x'),
    ('141454', 'C1'): ('통과', '위 직선 끝까지 이상 없음'),
    ('141454', '지그재그(4)'): ('실패', '29.3 s 부터 차선 잃고 30.8 s 정지, 사진에 트랙 밖 (C1 코너 안에서도 차선 잃음 0.8 s)'),
    ('141601', '감속구간(2)'): ('통과', '서행 실측 0.73x'),
    ('141601', 'C1'): ('통과', ''),
    ('141601', '지그재그(4)'): ('통과', 'C1 코너 오른쪽 조향 끝 3.6 s, 서행 0.72x'),
    ('141601', '횡단보도(5)'): ('통과', '정지선 앞 정지, 3.5 s 뒤 출발'),
    ('141601', 'C2'): ('의심', '차선 잃음 0.6 s (41.7 s)'),
    ('141601', '회피+갈림길(6,7)'): ('의심', '회피는 끝났지만 차선 잃음 5.8 s (50.1~55.9 s), 갈림길 A'),
    ('141601', '콘(8)'): ('미도달', '콘 미션 2.2 s 만에 녹화 끝 (코너 시험이라 끝냄)'),
    ('141727', '감속구간(2)'): ('통과', '서행 0.74x'),
    ('141727', 'C1'): ('통과', ''),
    ('141727', '지그재그(4)'): ('통과', '서행 0.81x'),
    ('141727', '횡단보도(5)'): ('통과', '정지 3.0 s 뒤 출발'),
    ('141727', 'C2'): ('통과', ''),
    ('141727', '회피+갈림길(6,7)'): ('통과', '갈림길 A'),
    ('141727', '콘(8)'): ('실패', '콘 모드 안 켜짐, 60.7 s 차선 잃고 62.3 s 정지, 사진에 벽'),
    ('142001', '콘(8)'): ('의심', '콘 주행 중 녹화 끝 (콘 끝 신호 전), /drive 12.6 Hz'),
    ('142119', '콘(8)'): ('의심', '콘 주행 중 녹화 끝, 좌·우 조향 끝 1.7·2.9 s, 차선 잃음 2.3 s'),
    ('142234', '서행+신호등(9,10)'): ('통과', '서행 0.34 m/s 상한, 정지선 정지 15.4 s, 초록 확인 뒤 출발'),
    ('142234', '주차(11)'): ('의심', 'STOP 까지 감, 끝 방향 -154° (다른 주차 -51~-84°)'),
    ('142503', '감속구간(2)'): ('통과', '서행 0.79x'),
    ('142503', 'C1'): ('통과', ''),
    ('142503', '지그재그(4)'): ('통과', '서행 0.82x'),
    ('142503', '횡단보도(5)'): ('통과', ''),
    ('142503', 'C2'): ('통과', ''),
    ('142503', '회피+갈림길(6,7)'): ('통과', '갈림길 A, 회피 안전 여유 미달 경고 11번'),
    ('142503', '콘(8)'): ('미도달', '콘 미션 2.0 s 만에 녹화 끝'),
    ('142711', '감속구간(2)'): ('통과', '첫 흰 선을 0.195 m 지나서 잡음, 서행 0.67x'),
    ('142711', 'C1'): ('통과', ''),
    ('142711', '지그재그(4)'): ('의심', 'C1 코너 안 차선 잃음 0.6 s, 오른쪽 조향 끝 2번'),
    ('142711', '횡단보도(5)'): ('실패', '27.3 s 차선 잃고 28.7 s 정지선 전에 정지, 사진에 차로 밖'),
    ('143416', '서행+신호등(9,10)'): ('의심', '초록 못 봄 (light/front 초록 0, YOLO light_go 0) -> 20 s 시간 끝으로 출발'),
    ('143416', '주차(11)'): ('의심', 'STOP 뒤 중립인데 0.1~0.25 m/s 로 4.7 s 계속 움직임'),
    ('143609', '감속구간(2)'): ('통과', '서행 0.73x'),
    ('143609', 'C1'): ('통과', ''),
    ('143609', '지그재그(4)'): ('통과', '서행 0.82x'),
    ('143609', '횡단보도(5)'): ('통과', ''),
    ('143609', 'C2'): ('통과', ''),
    ('143609', '회피+갈림길(6,7)'): ('통과', '갈림길 B, 안전 여유 미달 경고 21번'),
    ('143609', '콘(8)'): ('의심', '콘 단계 1 시작 직후 녹화 끝, 차선 잃음 0.6 s 2번'),
    ('143953', '감속구간(2)'): ('통과', '서행 0.77x'),
    ('143953', 'C1'): ('통과', ''),
    ('143953', '지그재그(4)'): ('통과', '서행 0.78x'),
    ('143953', '횡단보도(5)'): ('통과', ''),
    ('143953', 'C2'): ('통과', ''),
    ('143953', '회피+갈림길(6,7)'): ('통과', '갈림길 B, 안전 여유 미달 경고 21번'),
    ('143953', '콘(8)'): ('의심', '콘 확인 뒤 콘 단계 0 그대로, 차선 잃고 59.9 s 정지, 사진에 콘 차로 왼쪽'),
    ('144302', '서행+신호등(9,10)'): ('통과', '진입 속도 몰라 고정 0.30 m/s, 18.3 s 기다린 뒤 초록 확인'),
    ('144302', '주차(11)'): ('통과', 'STOP 뒤 정지, 끝 방향 -58° (칸 정렬은 영상 확인 필요)'),
    ('144435', '서행+신호등(9,10)'): ('통과', '정지선에서 이미 초록 -> 안 서고 지나감'),
    ('144435', '주차(11)'): ('통과', 'STOP 뒤 정지, 끝 방향 -65° (칸 정렬은 영상 확인 필요)'),
    ('144602', '서행+신호등(9,10)'): ('통과', '정지 14.9 s 뒤 초록 확인'),
    ('144602', '주차(11)'): ('의심', 'STOP 뒤 정지, 끝 방향 -51°, 도균 사진: 비스듬, 뒤가 칸 밖'),
}
COLS = ['bag', 'seg', 'verdict', 'verdict_note', 't0', 't1', 'dur', 'v_mean', 'v_min', 'v_entry', 'v_first3s', 'slow_ratio',
        'stops', 'lane_hz', 'lane_hz_p5', 'drive_hz', 'drive_hz_p5', 'lane_lost', 'steer_sat', 'end', 'yolo',
        'fork_choice', 'fork_votes_AB', 'fork_driven', 'park', 'map_end_if_startline', 'heading_end_deg', 'img']
rows = []
for f in sorted(glob.glob(os.path.join(OUT, 'json', 'race_run_1210_*[0-9a-z].json'))):
    if f.endswith('_extra.json'):
        continue
    d = json.load(open(f))
    key = d['bag'].replace('race_run_1210_', '')[:6]
    for r in d['segments']:
        v = V.get((key, r['seg']), ('', ''))
        fk = r.get('fork', {})
        img = r.get('img', '').replace('_c1.jpg', '_upper_straight_end.jpg')
        rows.append(dict(
            bag=d['bag'], seg=SEGNAME.get(r['seg'], r['seg']), verdict=v[0], verdict_note=v[1],
            **{k: r.get(k) for k in ('t0', 't1', 'dur', 'v_mean', 'v_min', 'v_entry', 'v_first3s', 'slow_ratio', 'lane_hz',
                                     'lane_hz_p5', 'drive_hz', 'drive_hz_p5', 'end', 'heading_end_deg')},
            stops=';'.join(f"{s['t0']}-{s['t1']}" for s in r.get('stops', [])),
            lane_lost=';'.join(f'{a}-{b}' for a, b in r['lane_lost']),
            steer_sat=';'.join(f'{s}{a}-{b}' for s, a, b in r['steer_sat']),
            yolo=' '.join(f'{k}:{n}/{c}' for k, (n, c) in r['yolo'].items()),
            fork_choice=fk.get('choice', ''), fork_votes_AB=f"{fk.get('votes_A')}/{fk.get('votes_B')}" if fk else '',
            fork_driven=(fk.get('driven', {}).get('side') if isinstance(fk.get('driven'), dict) else fk.get('driven', '')) if fk else '',
            park=json.dumps(r['park'], ensure_ascii=False) if 'park' in r else '',
            map_end_if_startline=r.get('map_end_if_startline') if 'corner1' in d['bag'] else '',
            img=img))
with open(os.path.join(OUT, 'segments.csv'), 'w', newline='', encoding='utf-8-sig') as fo:
    w = csv.DictWriter(fo, COLS); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows', sum(1 for r in rows if not r['verdict']), 'without verdict')
