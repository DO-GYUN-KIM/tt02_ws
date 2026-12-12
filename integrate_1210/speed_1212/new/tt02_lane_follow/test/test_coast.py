"""coast.CoastGate 시험 (12-10, ROS 없음). python3 -m pytest test/test_coast.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from tt02_lane_follow.coast import CoastGate  # noqa: E402


def run(gate, tgt, a_neutral=0.69, v0=0.5, dt=0.05, n=80):
    """목표 tgt(t), 중립이면 a_neutral 로 줄고 아니면 목표로 1차 지연(0.3 s)으로 가는 단순 차. [(t, v, 중립)] 돌려줌"""
    v = v0; out = []
    for i in range(n):
        t = i * dt; vt = tgt(t)
        gate.note_target(t, vt)
        c = gate.update(t, vt, v)
        v = max(0.0, v - a_neutral * dt) if c else v + (vt - v) * dt / 0.3
        out.append((t, v, c))
    return out


def test_slow_cap_coasts_then_returns_to_pi():
    g = CoastGate()
    r = run(g, lambda t: 0.5 if t < 0.5 else 0.3)
    on = [t for t, v, c in r if c]
    assert on and abs(on[0] - 0.5) < 0.06                 # 상한이 내려간 그 주기에 중립
    assert on[-1] - on[0] < 0.35                           # 0.5 -> 0.32 m/s 는 약 0.26 s
    t_off = on[-1] + 0.05
    v_off = [v for t, v, c in r if abs(t - t_off) < 1e-6][0]
    assert 0.27 <= v_off <= 0.33


def test_disabled_never_coasts():
    g = CoastGate(enable=False)
    assert not any(c for _, _, c in run(g, lambda t: 0.5 if t < 0.5 else 0.3))


def test_cruise_overshoot_without_target_drop_does_not_coast():
    g = CoastGate()
    # 목표는 그대로인데 실측이 0.08 빠름 (출렁임) -> 안 켜짐
    for i in range(40):
        t = i * 0.05; g.note_target(t, 0.4)
        assert not g.update(t, 0.4, 0.48)


def test_small_target_change_does_not_coast():
    g = CoastGate()
    r = run(g, lambda t: 0.5 if t < 0.5 else 0.47)
    assert not any(c for _, _, c in r)


def test_max_s_guard():
    g = CoastGate(max_s=0.5)
    g.note_target(0.0, 0.5); g.note_target(0.1, 0.3)
    assert g.update(0.1, 0.3, 0.5)
    assert g.update(0.4, 0.3, 0.5)
    assert not g.update(0.7, 0.3, 0.5) and g.just_off      # 엔코더가 안 줄어도 0.5 s 뒤 PI 로


def test_cap_source_uses_noted_cap_not_command():
    """coast_source: cap 처럼 상한만 넣으면, 명령 목표가 코너에서 내려가도 상한이 그대로면 안 켜짐"""
    g = CoastGate()
    for i in range(20):
        g.note_target(i * 0.05, 0.8)                  # 상한 없음 = v_max_cmd
    assert not g.update(1.0, 0.45, 0.62)              # 코너 감속으로 목표 0.45, 실측 0.62 -> 안 켜짐
    g.note_target(1.05, 0.40)                         # 서행 흰 선: 상한 0.40
    assert g.update(1.05, 0.40, 0.62)



def test_step_params_declared_default_off():
    """12-12 바로 내림: 기본 0 (= 중립, 12-10 방식). 선언·사용 확인"""
    src = open(os.path.join(os.path.dirname(__file__), '..', 'tt02_lane_follow', 'lane_to_drive_node.py'), encoding='utf-8').read()
    assert 'P("coast_step_k", 0.0)' in src and 'P("coast_step_min_us", 1715.0)' in src
    assert 'if k <= 0.0:\n                return neutral' in src
    assert 'elif self.step_now:' in src
