"""12-12 도균 "흰 선 전 1/3 감속, 선 넘고 나머지 2/3" 시험 (ROS 없음)."""
import pytest
from tt02_mission_test.sm_core import MissionSM, Obs

M = [{"name": "감속", "steps": [{"type": "line", "at": 0.0, "cap_after": "v_slow"},
                                {"type": "line", "at": 0.0, "cap_after": None}]}]
CFG = dict(bumper_ahead=0.076, line_pred_s=0.1, v_slow_ratio=0.5, v_slow_min=0.20, pre_slow_s=1.0)


def run(cfg, v=0.65, dt=0.05):
    sm = MissionSM([dict(m) for m in M], cfg)
    sm.update(Obs(t=0.0))
    out = []; r = 1.2; t = 0.05
    while r > -0.05:
        o = sm.update(Obs(t=t, line_rem=r, v=v, v_entry=v, v_entry_src='enc'))
        out.append((round(r, 3), o.v_cap, sm.k))
        r -= v * dt; t += dt
    return out


def test_third_before_line_rest_after():
    rows = run(dict(CFG, pre_slow_frac=1 / 3))
    pre = [c for _, c, k in rows if k == 0 and c is not None]
    assert pre                                                   # 선 앞에서 감속 시작
    assert min(pre) == pytest.approx(0.65 - 0.325 / 3, abs=0.02)  # 선 앞 최저 = 1/3 만 줄인 값 (약 0.54)
    assert min(pre) > 0.5
    hit = next(c for _, c, k in rows if k == 1)
    assert hit == pytest.approx(0.325)                           # 선 지나면 원래 속도의 절반


def test_frac_one_is_12_11_behaviour():
    a = run(dict(CFG, pre_slow_frac=1.0)); b = run(dict(CFG))
    assert a == b                                                # 기본값 1.0 = 예전과 같음
    pre = [c for _, c, k in a if k == 0 and c is not None]
    assert min(pre) == pytest.approx(0.325, abs=0.03)
