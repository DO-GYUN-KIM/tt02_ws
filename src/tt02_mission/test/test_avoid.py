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


def test_corner_does_not_block_when_require_straight_off():
    """10-27 1521 bag 65.7 s: 휜 복도로 곡선 뒤 상자를 봤는데 코너 판정이 켜져 있음."""
    a = Avoid(AvoidParams(require_straight=False, max_start_heading_rad=0.8), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, straight=False, lane_ok=True, lane_side=LEFT, own_x=0.85, heading_rad=-0.45)
    assert o.state == 'AVOID_CHANGE' and o.target_line == RIGHT
    b = Avoid(AvoidParams(require_straight=False, max_start_heading_rad=0.8), log=lambda *_: None)
    t, o = run(b, 0.0, 0.5, straight=False, lane_ok=True, lane_side=LEFT, own_x=0.85, heading_rad=-0.9)
    assert o.state == 'LANE'                               # heading 조건은 그대로 막음 (0.9 > 0.8)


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


def test_no_stop_mode_changes_even_when_close_or_blocked():
    a = Avoid(AvoidParams(allow_stop=False), log=lambda *_: None)
    run(a, 0.0, 0.3, straight=True, lane_ok=True, lane_side=RIGHT, own_x=0.3, left_x=0.5)
    o = a.output()
    assert o.state == 'AVOID_CHANGE' and o.target_line == LEFT and not o.stop


def test_no_stop_mode_change_timeout_goes_back_to_lane():
    a = Avoid(AvoidParams(allow_stop=False), log=lambda *_: None)
    run(a, 0.0, 0.3, straight=True, lane_ok=True, lane_side=RIGHT, own_x=1.0)
    run(a, 0.3, 3.5, straight=True, lane_ok=False)
    o = a.output()
    assert o.state == 'LANE' and not o.stop


def test_two_boxes_alternating_changes_back():
    """10-21: 직선에 상자 2개가 번갈아. 첫 상자를 비킨 뒤 옮긴 선 위 두 번째 상자를 보면 반대쪽으로 다시 옮겨 탐."""
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=1.2)
    assert o.state == 'AVOID_CHANGE' and o.target_line == RIGHT
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, lateral_m=0.25, own_x=0.4)   # 첫 상자 아직 복도에: 다시 안 꺾음
    assert o.target_line == RIGHT
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, lateral_m=0.10)              # 첫 상자 빠짐 -> 다시 보기 준비
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, lateral_m=0.05, own_x=0.8)   # 두 번째 상자
    assert o.state == 'AVOID_CHANGE' and o.target_line == LEFT
    t, o = run(a, t, 0.5, **BASE, lane_side=LEFT, lateral_m=0.02)
    assert o.state == 'AVOID_PASS' and o.target_line == LEFT


def test_next_box_already_seen_when_change_finishes_retriggers_in_pass():
    """11-02 1327 bag 19.5~21.4 s: 옮긴 선 위 다음 상자를 CHANGE 중(1.7 m)부터 계속 보다가 PASS로 넘어감.
    예전엔 CHANGE->PASS에서 다시 보기 준비가 초기화돼 못 피하고 0.22 m에서 충돌."""
    a = Avoid(AvoidParams(require_straight=False), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=1.2)
    assert o.state == 'AVOID_CHANGE' and o.target_line == RIGHT
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, lateral_m=0.30)              # 첫 상자 빠짐 -> 준비
    t, o = run(a, t, 0.5, **BASE, lane_side=RIGHT, lateral_m=0.02, own_x=1.5)   # 다음 상자 멀리 보이는 채로 옮기기 끝
    assert o.state == 'AVOID_PASS'
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, lateral_m=0.0, own_x=0.9)    # 1.0 m 안으로
    assert o.state == 'AVOID_CHANGE' and o.target_line == LEFT


def test_far_obstacle_during_pass_ignored():
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 0.3, **BASE, lane_side=LEFT, own_x=1.2)
    t, o = run(a, t, 0.5, **BASE, lane_side=RIGHT, lateral_m=0.02)
    assert o.state == 'AVOID_PASS'
    t, o = run(a, t, 0.5, **BASE, lane_side=RIGHT, own_x=1.3)                   # retrigger_x_m(1.0) 밖
    assert o.state == 'AVOID_PASS' and o.target_line == RIGHT


def test_large_heading_blocks_start():
    """10-21: 코너 출구에서 차가 선과 크게 틀어져 있으면 정면 복도가 트랙 밖을 봄 -> 시작 안 함."""
    a = Avoid(AvoidParams(), log=lambda *_: None)
    t, o = run(a, 0.0, 1.0, **BASE, lane_side=RIGHT, own_x=0.8, heading_rad=-0.63)
    assert o.state == 'LANE'
    t, o = run(a, t, 0.3, **BASE, lane_side=RIGHT, own_x=0.8, heading_rad=-0.1)
    assert o.state == 'AVOID_CHANGE'
