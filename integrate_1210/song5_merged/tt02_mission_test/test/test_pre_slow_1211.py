"""12-11 도균 "흰 선 밟기 전 0.5초 동안 천천히 감속" 시험 (ROS 없음)."""
import pytest
from tt02_mission_test.sm_core import MissionSM, Obs

M = [{"name": "감속", "steps": [{"type": "line", "at": 0.0, "cap_after": "v_slow"},
                                {"type": "line", "at": 0.0, "cap_after": None}]}]
CFG = dict(bumper_ahead=0.076, line_pred_s=0.1, v_slow_ratio=0.45, v_slow_min=0.20)


def run(cfg, v=0.65, dt=0.1):
    """일정 속도 v 로 선에 다가감 (선이 남은 거리 1.0 m 에서 보이기 시작). (남은 거리, 상한, 단계) 목록"""
    sm = MissionSM([dict(m) for m in M], cfg)
    sm.update(Obs(t=0.0))
    out = []; r = 1.0; t = 0.1
    while r > -0.05:
        o = sm.update(Obs(t=t, line_rem=r, v=v, v_entry=v, v_entry_src='enc'))
        out.append((round(r, 3), o.v_cap, sm.k))
        r -= v * dt; t += dt
    return out


def test_off_is_old_step():
    rows = run(dict(CFG))                       # pre_slow_s 없음 = 0
    caps = [c for _, c, _ in rows]
    first = next(i for i, c in enumerate(caps) if c is not None)
    assert caps[first] == pytest.approx(0.45 * 0.65)            # 선에서 한 번에
    assert all(c is None for c in caps[:first])


def test_ramp_starts_half_second_before_and_ends_at_target():
    rows = run(dict(CFG, pre_slow_s=0.5))
    caps = [(r, c, k) for r, c, k in rows if c is not None]
    r0 = caps[0][0]
    # 판정 지점 = 남은 거리 - v*0.1 <= 0.076 -> 감속 시작은 그보다 v*0.5 = 0.325 m 앞 (0.065 간격이라 한 칸 안)
    assert 0.076 + 0.065 + 0.325 - 0.07 <= r0 <= 0.076 + 0.065 + 0.325 + 0.001
    vals = [c for _, c, _ in caps]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:]))   # 계속 내려가기만
    assert max(a - b for a, b in zip(vals, vals[1:])) < 0.15    # 한 번에 크게 안 떨어짐 (예전 0.36)
    hit = next(c for r, c, k in rows if k == 1)
    assert hit == pytest.approx(0.45 * 0.65)                    # 서행 값 = 감속 시작 속도 x 비율


def test_target_uses_speed_at_ramp_start_not_reduced_speed():
    sm = MissionSM([dict(m) for m in M], dict(CFG, pre_slow_s=0.5))
    sm.update(Obs(t=0.0))
    sm.update(Obs(t=0.1, line_rem=0.45, v=0.65, v_entry=0.65))   # 감속 시작
    sm.update(Obs(t=0.2, line_rem=0.30, v=0.50, v_entry=0.50))   # 이미 느려짐
    o = sm.update(Obs(t=0.3, line_rem=0.10, v=0.35, v_entry=0.35))  # 판정
    assert sm.k == 1 and o.v_cap == pytest.approx(0.45 * 0.65)


def test_no_ramp_when_min_speed_already_higher():
    rows = run(dict(CFG, pre_slow_s=0.5, v_slow_min=0.45), v=0.42)   # 하한이 진입 속도보다 큼 -> 서행 = 진입 속도
    caps = [c for _, c, k in rows if k == 0]
    assert all(c is None for c in caps)                         # 줄일 것 없음 -> 선에서 예전대로


def test_exit_line_and_stop_line_untouched():
    sm = MissionSM([dict(m) for m in M], dict(CFG, pre_slow_s=0.5))
    sm.update(Obs(t=0.0))
    for i, r in enumerate([0.5, 0.3, 0.1]):
        sm.update(Obs(t=0.1 + i * 0.1, line_rem=r, v=0.65, v_entry=0.65))
    assert sm.k == 1
    sm.update(Obs(t=0.9))                                       # 나가는 선 새로 잡기 전
    cap_in = sm.cap
    for i, r in enumerate([0.9, 0.6, 0.3]):                     # 나가는 선 다가가는 동안 상한 그대로
        o = sm.update(Obs(t=1 + i * 0.1, line_rem=r, v=0.3, v_entry=0.3))
        assert o.v_cap == pytest.approx(cap_in)
