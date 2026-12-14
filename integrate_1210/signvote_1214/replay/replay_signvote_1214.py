"""12-14 표지판 한 장 투표 재생 검증 (학교컴, ROS 없음).
녹화(mcap)의 /det/boxes, /stop_line/state, /avoid/state, /cone/state, /park/state, /fork/state, /lane_to_drive/state 를
sm_core.MissionSM 에 10 Hz 로 넣어, 투표 끔(지금 차) / 켬 을 각각 돌리고 미션 전환을 비교한다.
사용: python replay_signvote_1214.py <signvote_1214\\new 폴더> <mcap 폴더> [<mcap 폴더> ...]
출력: 판마다 한 줄 요약 + 바뀐 판만 전환 목록. 전체 기록은 replay_signvote_1214_결과.txt
"""
import glob
import json
import math
import os
import sys

import yaml
from mcap_ros2.reader import read_ros2_messages

NEW = sys.argv[1]
sys.path.insert(0, os.path.join(NEW, 'tt02_mission_test'))
from tt02_mission_test.sm_core import MissionSM, Obs, resolve   # noqa: E402

NAMES = ['slow_down', 'no_speed_limit', 'parking', 'fork_a', 'fork_b', 'light_stop', 'light_go', 'road_slow',
         'road_crosswalk', 'road_a', 'road_b', 'box', 'cone']
TOP = ['/det/boxes', '/stop_line/state', '/avoid/state', '/cone/state', '/park/state', '/fork/state',
       '/lane_to_drive/state', '/mission/state', '/mission/event']
P = yaml.safe_load(open(os.path.join(NEW, 'tt02_mission_test', 'config', 'mission.yaml'), encoding='utf-8'))['mission_sm']['ros__parameters']


def make_sm(vote):
    refs = dict(v_slow=float(P['v_slow']), stop_at=float(P['stop_at']))
    if float(P.get('v_slow_ratio', 0)) > 0 or float(P.get('v_slow_split', 0)) > 0:
        del refs['v_slow']
    z9 = float(P.get('v_slow_zone9', -1))
    refs['v_slow9'] = z9 if z9 > 0 else refs.get('v_slow', 'v_slow')
    M = resolve(json.loads(P['missions_json']), refs)
    conf = {'_default': float(P['conf_default'])}
    conf.update({n: float(v) for n, v in zip(P['conf_names'], P['conf_values']) if n})
    near = {a: (b, float(x)) for a, b, x in zip(P.get('near_names', []), P.get('near_base', []), P.get('near_x', [])) if a and b}
    cfg = dict(fix_signal_stop=P.get('fix_signal_stop', True), protect_signal_wait=P.get('protect_signal_wait', True), conf=conf,
               max_x={'cone': P['cone_start_x']}, max_y={'cone': P['cone_start_y']}, min_n={'cone': int(P['cone_start_n'])},
               skip_min_s=P['skip_min_s'], skip_frames=int(P['skip_frames']), streak_gap_s=P['streak_gap_s'],
               decel=P['decel'], v_creep=P['v_creep'], floor_gone_s=P['floor_gone_s'], floor_after_m=P['floor_after_m'],
               route_hold_m=float(P.get('route_hold_m', 0)), v_slow=float(P['v_slow']), v_slow_ratio=float(P.get('v_slow_ratio', 0)),
               v_slow_min=float(P.get('v_slow_min', 0.2)), pre_slow_s=float(P.get('pre_slow_s', 0)), pre_slow_frac=float(P.get('pre_slow_frac', 1)),
               v_slow_split=float(P.get('v_slow_split', 0)), v_slow_hi=float(P.get('v_slow_hi', 0.4)), v_slow_lo=float(P.get('v_slow_lo', 0.3)),
               bumper_ahead=float(P.get('bumper_ahead', 0)), line_pred_s=float(P.get('line_pred_s', 0)), stop_roll_s=float(P.get('stop_roll_s', 0)),
               near=near)
    cfg['max_x'].update({n: float(v) for n, v in zip(P.get('sign_d_names', []), P.get('sign_d_values', [])) if n})
    if vote:
        cfg.update(sign_vote_classes=tuple(n for n in P['sign_vote_classes'] if n), sign_vote_gate_m=float(P['sign_vote_gate_m']),
                   sign_vote_gap_s=float(P['sign_vote_gap_s']), sign_vote_vmax=float(P['sign_vote_vmax']))
    return MissionSM(M, cfg)


def load(path):
    msgs = []
    for m in read_ros2_messages(path, topics=TOP):
        t = m.log_time_ns * 1e-9
        d = m.ros_msg.data
        msgs.append((t, m.channel.topic, list(d) if not isinstance(d, str) else d))
    msgs.sort(key=lambda x: x[0])
    return msgs


def replay(msgs, vote, t_go):
    sm = make_sm(vote)
    st = dict(dets=[], new=False, line=None, wait=False, used=None, last=None, pulse=False, avoid=0, cone=False, park=0, fork=0, fdone=False, v=None)
    out, k, t, tend = [], 0, t_go, msgs[-1][0]
    while t <= tend:
        while k < len(msgs) and msgs[k][0] <= t:
            _, tp, d = msgs[k]; k += 1
            if tp == '/det/boxes' and len(d) >= 2:
                n = int(d[1]); ds = []
                for i in range(n):
                    c = d[2 + 8 * i: 10 + 8 * i]
                    if len(c) == 8 and 0 <= int(c[0]) < len(NAMES):
                        ds.append((NAMES[int(c[0])], float(c[1]), float(c[2]), float(c[3]), float(c[7] - c[5])))
                st['dets'], st['new'] = ds, True
            elif tp == '/stop_line/state':
                v = float(d[2]) if len(d) > 2 and d[0] > 0.5 and d[1] > 0.5 and math.isfinite(d[2]) else None
                # 녹화의 선 판정은 녹화 때 상태머신의 무장/초기화를 따름. 재생 상태머신이 선을 이미 썼으면
                # 녹화 쪽이 새 선을 잡을 때까지 (고정 풀림, 또는 남은 거리가 0.3 m 넘게 늘어남) 그 선을 다시 안 줌
                was_wait = st['wait']                      # 재생이 이미 그 선을 썼으면 풀림은 '밟음' 이 아님
                if st['wait'] and (v is None or v > st['used'] + 0.3):
                    st['wait'] = False
                # 녹화 상태머신이 선을 밟아 고정을 풀면 녹화에는 마지막 몇 cm 가 안 남음 (재생 쪽 판정 기준이 다르면 선을 영영 못 밟음).
                # 고정 선이 0.3 m 안에서 풀리면 그 선은 실제로 밟은 것 -> 재생에 '선 위(-0.05 m)' 를 한 주기 줌. 0.3 m 밖에서 풀린 것(건너뜀 등)은 안 줌
                if v is None and st['last'] is not None and st['last'] < 0.3 and not was_wait:
                    st['pulse'] = True
                st['last'] = v
                st['line'] = None if st['wait'] else v
            elif tp == '/avoid/state' and d:
                st['avoid'] = int(d[0])
            elif tp == '/cone/state':
                st['cone'] = len(d) > 6 and d[6] > 0.5
            elif tp == '/park/state' and d:
                st['park'] = int(d[0])
            elif tp == '/fork/state':
                st['fork'] = int(d[2]) if len(d) > 2 else 0
                st['fdone'] = len(d) > 7 and d[7] > 0.5
            elif tp == '/lane_to_drive/state' and len(d) > 3 and math.isfinite(d[3]):
                st['v'] = float(d[3])
        lr = -0.05 if st['pulse'] else st['line']
        st['pulse'] = False
        o = Obs(t=t, dets=st['dets'] if st['new'] else [], det_frame=st['new'], line_rem=lr, avoid_mode=st['avoid'],
                cone_done=st['cone'], park_state=st['park'], fork_choice=st['fork'], fork_done=st['fdone'],
                v=st['v'], v_entry=st['v'], v_entry_src='enc')
        st['new'] = False
        k0 = (sm.i, sm.k, sm.step() and sm.step()['type'])
        r = sm.update(o)
        if k0[2] == 'line' and (sm.i, sm.k) != k0[:2] and lr is not None and st['line'] is not None:
            st['wait'], st['used'], st['line'] = True, st['line'], None
        for e in r.events:
            out.append((t - t_go, e))
        t += 0.1
    return out, sm.missed


def key(evs):
    return [e for _, e in evs if '시작' in e or '건너뜀' in e or '넘김' in e or '끝' in e and '미션' in e]


def main():
    seen, files = set(), []
    for d in sys.argv[2:]:
        for f in sorted(glob.glob(os.path.join(d, '**', '*.mcap'), recursive=True)):
            b = os.path.basename(f)
            if b not in seen:
                seen.add(b); files.append(f)
    log = open('replay_signvote_1214_결과.txt', 'w', encoding='utf-8')
    for f in files:
        try:
            msgs = load(f)
        except Exception as ex:   # 깨진 파일
            print(f'{os.path.basename(f)}: 못 읽음 ({ex.__class__.__name__})'); continue
        st = [(t, d) for t, tp, d in msgs if tp == '/mission/state' and d and d[0] >= 0]
        if not st or not any(tp == '/det/boxes' for _, tp, _ in msgs):
            print(f'{os.path.basename(f)}: 미션/검출 없음 -> 건너뜀'); continue
        t_go = st[0][0]
        rec = [(t - t_go, d) for t, tp, d in msgs if tp == '/mission/event']
        off, moff = replay(msgs, False, t_go)
        on, mon = replay(msgs, True, t_go)
        skip_rec = sum('놓침' in str(e) for _, e in rec)
        same = key(off) == key(on)
        tdiff = max([abs(a[0] - b[0]) for a, b in zip([x for x in off if x[1] in key(off)], [x for x in on if x[1] in key(on)])] or [0])
        line = (f'{os.path.basename(f)}: 녹화 놓침 {skip_rec}, 재생 끔 놓침 {sum("놓침" in e for _, e in off)} {moff}, '
                f'켬 놓침 {sum("놓침" in e for _, e in on)} {mon}, 전환 {"같음" if same else "다름"} (시각 차 최대 {tdiff:.1f} s)')
        sk = lambda ev: ' '.join(f'{t:.1f}' for t, e in ev if '놓침' in str(e)) or '-'
        line += f' | 놓침 시각 녹화 [{sk(rec)}] 끔 [{sk(off)}] 켬 [{sk(on)}]'
        print(line); log.write(line + '\n')
        for nm, ev in (('녹화', rec), ('끔', off), ('켬', on)):
            log.write(f'  [{nm}]\n' + ''.join(f'    {t:7.2f} {e}\n' for t, e in ev))
        if not same:
            for nm, ev in (('끔', off), ('켬', on)):
                print(f'  [{nm}] ' + ' | '.join(f'{t:.1f} {e}' for t, e in ev if e in key(ev))[:900])
    log.close()


if __name__ == '__main__':
    main()
