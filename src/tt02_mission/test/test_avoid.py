"""회피 상태머신을 시간 순서대로 흘려 확인. python3 -m pytest src/tt02_mission/test"""
from tt02_mission.avoid import LEFT, RIGHT, Avoid, AvoidInput, AvoidParams

DT = 0.05


def run(a, t, seconds, **kw):
    """kw 입력을 seconds 동안 넣고 (끝 시각, 마지막 출력)."""
    out = None
    end = t + seconds
    while t < end - 1e-9:
        t += DT
        out = a.step(t, AvoidInput(**kw))
    return t, out


BASE = dict(straight=True, lane_ok=True)


def test_full_avoid_from_right_line_goes_left_and_passes():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 1.0, **BASE, lane_side=RIGHT)                 # 장애물 없음
    assert o.state == 'LANE' and o.target_line == 0
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, own_x=1.3)        # 1.3 m 앞 상자, 0.2 s 넘게
    assert o.state == 'AVOID_CHANGE' and o.target_line == LEFT and o.slow
    # lane이 왼쪽 선으로 바꿔 탐: 처음엔 횡오차 크고 점점 줄어든다
    t, o = run(a, t, 0.5, **BASE, lane_side=LEFT, lateral_m=0.25, right_x=0.9)
    assert o.state == 'AVOID_CHANGE'
    t, o = run(a, t, 0.4, **BASE, lane_side=LEFT, lateral_m=0.02, right_x=0.6)
    assert o.state == 'AVOID_PASS' and o.target_line == LEFT
    t, o = run(a, t, 0.6, **BASE, lane_side=LEFT, right_beside=True)   # 상자 옆을 지나는 중
    assert o.state == 'AVOID_PASS'
    t, o = run(a, t, 0.4, **BASE, lane_side=LEFT)                      # 뒤로 빠짐
    assert o.state == 'LANE' and o.target_line == 0 and not o.slow


def test_corner_blocks_trigger():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 1.0, straight=False, lane_ok=True, lane_side=RIGHT, own_x=1.0)
    assert o.state == 'LANE'


def test_single_scan_blip_ignored():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.1, **BASE, lane_side=LEFT, own_x=1.0)
    t, o = run(a, t, 0.5, **BASE, lane_side=LEFT)
    assert o.state == 'LANE'


def test_too_close_stops_then_releases_when_cleared():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=0.5)
    assert o.state == 'AVOID_STOP' and o.stop
    t, o = run(a, t, 1.2, **BASE, lane_side=LEFT)
    assert o.state == 'LANE' and not o.stop


def test_target_lane_blocked_stops():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=1.2, right_x=0.8)
    assert o.state == 'AVOID_STOP'


def test_change_timeout_stops():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=1.2)
    assert o.state == 'AVOID_CHANGE' and o.target_line == RIGHT
    t, o = run(a, t, 3.2, **BASE, lane_side=LEFT, lateral_m=0.30)   # 끝내 새 선에 못 붙음
    assert o.state == 'AVOID_STOP'


def test_pass_timeout_when_box_never_seen_beside():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=RIGHT, own_x=1.2)
    t, o = run(a, t, 0.4, **BASE, lane_side=LEFT, lateral_m=0.0)
    assert o.state == 'AVOID_PASS'
    t, o = run(a, t, 4.1, **BASE, lane_side=LEFT)
    assert o.state == 'LANE'


def test_return_to_line_option():
    a = Avoid(AvoidParams(return_to_line=True), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=RIGHT, own_x=1.2)
    t, o = run(a, t, 0.4, **BASE, lane_side=LEFT)
    t, o = run(a, t, 0.3, **BASE, lane_side=LEFT, right_beside=True)
    t, o = run(a, t, 0.4, **BASE, lane_side=LEFT)
    assert o.state == 'AVOID_RETURN' and o.target_line == RIGHT
    t, o = run(a, t, 0.4, **BASE, lane_side=RIGHT)
    assert o.state == 'LANE'


def test_unknown_side_picks_clear_direction():
    a = Avoid(AvoidParams(default_dir=LEFT), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=0, own_x=1.2, left_x=0.6)
    assert o.state == 'AVOID_CHANGE' and o.target_line == RIGHT
