"""12-12 밤 도균 "0.75 이상 0.4 미만 0.3" + 서행(9) 0.40 고정 + 선 앞 미리 감속 끔 (ROS 없음)."""
import json
import os

import pytest
import yaml
from tt02_mission_test.sm_core import MissionSM, Obs, resolve

M = [{"name": "감속", "steps": [{"type": "line", "at": 0.0, "cap_after": "v_slow"},
                                {"type": "line", "at": 0.0, "cap_after": None}]}]
CFG = dict(bumper_ahead=0.076, line_pred_s=0.1, v_slow_ratio=0.5, v_slow_min=0.20, pre_slow_s=0.0,
           v_slow_split=0.75, v_slow_hi=0.40, v_slow_lo=0.30)


def cap_after_line(cfg, v):
    sm = MissionSM([json.loads(json.dumps(m)) for m in M], cfg)
    sm.update(Obs(t=0.0))
    r, t, caps = 1.0, 0.05, []
    while r > -0.3:
        o = sm.update(Obs(t=t, line_rem=r, v=v, v_entry=v, v_entry_src='enc'))
        caps.append((r, o.v_cap)); r -= v * 0.05; t += 0.05
    before = [c for rr, c in caps if rr > 0.2 and c is not None]
    after = next(c for rr, c in caps if c is not None)   # 선 판정(범퍼·예측 포함) 뒤 첫 상한
    return before, after


@pytest.mark.parametrize('v,want', [(0.80, 0.40), (0.75, 0.40), (0.74, 0.30), (0.60, 0.30), (0.28, 0.28)])
def test_split(v, want):
    before, after = cap_after_line(CFG, v)
    assert not before                                  # pre_slow_s 0: 선 앞에서는 안 줄임
    assert after == pytest.approx(want, abs=1e-6)       # 0.28 은 진입보다 높게 안 함


def test_split_off_is_ratio():
    _, after = cap_after_line(dict(CFG, v_slow_split=0.0), 0.80)
    assert after == pytest.approx(0.40, abs=1e-6)       # 0.5 x 0.8
    _, after = cap_after_line(dict(CFG, v_slow_split=0.0), 0.60)
    assert after == pytest.approx(0.30, abs=1e-6)


def test_yaml_and_zone9():
    y = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'mission.yaml'), encoding='utf-8'))
    p = y['mission_sm']['ros__parameters']
    assert (p['v_slow_split'], p['v_slow_hi'], p['v_slow_lo'], p['v_slow_zone9'], p['pre_slow_s']) == (0.75, 0.40, 0.30, 0.40, 0.0)
    ms = json.loads(p['missions_json'])
    z9 = [m for m in ms if m['name'].startswith('서행+신호등')][0]
    assert {'type': 'cap', 'cap': 'v_slow9'} in z9['steps']
    # 노드와 같은 refs: 9번 = 숫자 0.40, (2)(4) 는 'v_slow' 글자로 남아 sm_core 가 진입 속도로 정함
    out = resolve(ms, {'stop_at': 0.03, 'v_slow9': p['v_slow_zone9']})
    caps = [s.get('cap', s.get('cap_after')) for m in out for s in m['steps']]
    assert 0.40 in caps and 'v_slow9' not in caps and 'v_slow' in caps
