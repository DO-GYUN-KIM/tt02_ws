"""12-10 도균: 출발 신호 뒤부터 미션 시간 / 서행 = 진입 속도 x 0.6 (ROS 없음)."""
import json
import os
import re

import pytest
import yaml

from tt02_mission_test.sm_core import MissionSM, Obs, resolve

HERE = os.path.dirname(__file__)


def load(ratio=0.6, v_slow_min=0.20):
    y = yaml.safe_load(open(os.path.join(HERE, '..', 'config', 'mission.yaml'), encoding='utf-8'))['mission_sm']['ros__parameters']
    refs = dict(stop_at=y['stop_at'])
    if ratio <= 0:
        refs['v_slow'] = y['v_slow']           # mission_sm_node 와 같음: 비율 0 이면 숫자로 바꿔 둠
    refs['v_slow9'] = refs.get('v_slow', 'v_slow')   # 12-12: 여기 시험은 9번 고정(v_slow_zone9) 끔 상태 = (2)(4) 와 같은 방식
    M = resolve(json.loads(y['missions_json']), refs)
    cfg = dict(conf={'_default': 0.5}, skip_min_s=3.0, skip_frames=3, decel=0.6, v_creep=0.12,
               v_slow=y['v_slow'], v_slow_ratio=ratio, v_slow_min=v_slow_min)
    return MissionSM(M, cfg), y


def name(sm):
    return re.sub(r'\(.*', '', sm.mis()['name']) if sm.mis() else 'end'


def run(sm, t0, t1, dt=0.1, **kw):
    out = None; ev = []; t = t0
    while t < t1 - 1e-9:
        t += dt
        out = sm.update(Obs(t=t, det_frame=True, **kw)); ev += out.events
    return out, ev, t


def test_yaml_defaults():
    _, y = load()
    assert y['wait_go'] is True and y['v_slow_ratio'] == 0.5 and y['v_slow_min'] == 0.20   # 12-12 도균 1/3 + 2/3 서행
    assert y['pre_slow_s'] == 0.0 and abs(y['pre_slow_frac'] - 1 / 3) < 0.01


def test_timeout_counts_from_first_update_after_go():
    """노드가 go 전엔 update 를 안 부름 -> 기다린 시간(여기선 100 s)은 첫 미션 시간에 안 들어감"""
    sm, y = load()
    to = json.loads(y['missions_json'])[0]['timeout_s']
    t_go = 100.0
    out = sm.update(Obs(t=t_go, det_frame=True))
    assert sm.t_mis == t_go and any('시작 (start)' in e for e in out.events)
    out, ev, t = run(sm, t_go, t_go + to - 0.2)
    assert name(sm) == '감속구간', ev
    out, ev, t = run(sm, t, t_go + to + 0.3)
    assert name(sm) == '지그재그' and any('넘음' in e for e in ev), ev


def to_line_cap(sm, v_entry, src='enc'):
    """감속구간: 표지판 3프레임 -> 선 고정 -> 앞바퀴 선 통과 -> 서행 상한"""
    t = 0.0
    for _ in range(3):
        t += 0.1; sm.update(Obs(t=t, det_frame=True, dets=[('slow_down', 0.9, 2.0, 0.0, 40)]))
    t += 0.1; sm.update(Obs(t=t, det_frame=True, line_rem=0.3))
    t += 0.1; out = sm.update(Obs(t=t, det_frame=True, line_rem=-0.01, v_entry=v_entry, v_entry_src=src))
    return out, t


@pytest.mark.parametrize('ve, cap', [(0.52, 0.6 * 0.52), (0.30, 0.20), (0.15, 0.15), (0.80, 0.48)])
def test_slow_cap_is_ratio_of_entry_with_floor(ve, cap):
    sm, _ = load()
    out, _ = to_line_cap(sm, ve)
    assert out.v_cap == pytest.approx(cap), out.events
    assert any('서행 상한 = 0.6 x 진입' in e for e in out.events), out.events


def test_slow_cap_fixed_for_mission():
    sm, _ = load()
    out, t = to_line_cap(sm, 0.50)
    for _ in range(20):        # 서행 중 속도가 떨어져도 상한은 그대로
        t += 0.1; out = sm.update(Obs(t=t, det_frame=True, v_entry=0.25, v_entry_src='enc'))
    assert out.v_cap == pytest.approx(0.30)


def test_slow_cap_fallback_fixed_when_entry_unknown():
    sm, y = load()
    out, _ = to_line_cap(sm, None, '')
    assert out.v_cap == pytest.approx(y['v_slow']) and any('진입 속도 모름' in e for e in out.events)


def test_ratio_zero_is_old_fixed_v_slow():
    sm, y = load(ratio=0.0)
    out, _ = to_line_cap(sm, 0.52)
    assert out.v_cap == y['v_slow'] and not any('서행 상한' in e for e in out.events)


def test_cap_step_slow_light_mission_uses_ratio():
    """서행+신호등(9,10): road_slow 표지판 -> cap 단계 = 그 순간 진입 속도 x 0.6"""
    sm, _ = load()
    sm.i = next(i for i, m in enumerate(sm.M) if m['name'].startswith('서행+신호등'))
    t = 0.0
    out = None
    for _ in range(3):
        t += 0.1; out = sm.update(Obs(t=t, det_frame=True, dets=[('road_slow', 0.9, 2.0, 0.0, 40)], v_entry=0.45, v_entry_src='v_set'))
    assert out.v_cap == pytest.approx(0.27), out.events
    assert any('(v_set)' in e for e in out.events)


# ---- 12-10 도균 '흰 선 순간 실측 (0.2초)': entry_speed ----
from tt02_mission_test.sm_core import entry_speed  # noqa: E402


def test_entry_speed_uses_last_02s_only():
    S = [(9.5, 0.30, 0.65), (9.7, 0.40, 0.65), (9.85, 0.50, 0.65), (9.95, 0.60, 0.65)]
    v, src = entry_speed(S, 10.0, win=0.2)
    assert src == 'enc' and v == pytest.approx(0.55)          # 9.85·9.95 만 (0.5 s 창이면 0.45)


def test_entry_speed_no_sample_in_window_uses_latest_if_fresh():
    S = [(9.0, 0.30, 0.65), (9.75, 0.48, 0.65)]               # 8 Hz 녹화처럼 0.2 s 안에 값 없음
    assert entry_speed(S, 10.0, win=0.2, stale_s=0.3) == (pytest.approx(0.48), 'enc')


def test_entry_speed_stale_or_slow_falls_back_to_v_set():
    assert entry_speed([(9.5, 0.48, 0.65)], 10.0, win=0.2, stale_s=0.3) == (pytest.approx(0.65), 'v_set')   # 0.5 s 묵음
    assert entry_speed([(9.9, 0.05, 0.65)], 10.0, win=0.2) == (pytest.approx(0.65), 'v_set')               # 0.1 m/s 미만
    assert entry_speed([], 10.0) == (None, '')


def test_yaml_window_02():
    _, y = load()
    assert y['v_entry_win_s'] == 0.2 and y['v_entry_stale_s'] == 0.3
