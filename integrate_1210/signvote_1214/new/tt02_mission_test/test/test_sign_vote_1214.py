"""12-14 표지판 한 장 투표 (ROS 없음): 해제 표지판이 끝 선 직전 몇 장 서행으로 읽혀도 서행으로 세지 않음."""
from tt02_mission_test.sm_core import SignTrack

ON = dict(conf={'_default': 0.5}, min_h={}, max_x={}, max_y={}, min_n={},
          sign_vote_classes=('slow_down', 'no_speed_limit'))
OFF = dict(ON, sign_vote_classes=())


def run(cfg, frames, dt=1 / 15):
    tr, mx = SignTrack(), {}
    for i, dets in enumerate(frames):
        tr.update(i * dt, dets, True, cfg)
        for k in ('slow_down', 'no_speed_limit'):
            mx[k] = max(mx.get(k, 0), tr.count(k))
    return mx


def approach(names, x0=2.2, y0=1.37, x1=1.0, y1=0.85, conf=0.8):
    n = len(names)
    return [[(nm, conf, x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1), 60.0)] for i, nm in enumerate(names)]


def test_release_misread_near_end_line():          # 204448 처럼: 해제 20 장 뒤 서행 8 장
    fr = approach(['no_speed_limit'] * 20 + ['slow_down'] * 8)
    assert run(OFF, fr)['slow_down'] == 8
    m = run(ON, fr)
    assert m['slow_down'] == 0 and m['no_speed_limit'] == 28


def test_real_slow_sign_with_isolated_release():   # 서행 표지판 사이 해제 1~2 장: 서행 연속이 안 끊김
    fr = approach(['slow_down'] * 10 + ['no_speed_limit'] + ['slow_down'] * 5 + ['no_speed_limit'] * 2 + ['slow_down'] * 5)
    assert run(ON, fr)['slow_down'] == 23
    assert run(OFF, fr)['slow_down'] == 10


def test_two_signs_apart_are_separate():           # 다른 자리의 진짜 서행 표지판은 앞 해제 표지판 기록과 안 섞임
    fr = [[('no_speed_limit', 0.8, 1.2, 0.9, 60.0), ('slow_down', 0.8, 2.6, 1.3, 50.0)] for _ in range(10)]
    m = run(ON, fr)
    assert m['slow_down'] == 10 and m['no_speed_limit'] == 10


def test_gap_forgets_old_sign():                   # 1 s 넘게 안 보이면 새 표지판
    fr = approach(['no_speed_limit'] * 10) + [[]] * 20 + approach(['slow_down'] * 5)
    assert run(ON, fr)['slow_down'] == 5


def test_off_is_old_behaviour():
    fr = approach(['no_speed_limit'] * 5 + ['slow_down'] * 4 + ['cone'] * 2)
    a, b = SignTrack(), SignTrack()
    for i, d in enumerate(fr):
        a.update(i * 0.07, d, True, OFF); b.update(i * 0.07, d, True, dict(OFF, sign_vote_classes=None))
        assert a.n == b.n and a.since == b.since


def test_two_boxes_on_one_sign():                  # 190126 처럼: 끝 선 앞에서 같은 판에 서행·해제 상자가 같이 나옴
    fr = approach(['no_speed_limit'] * 20 + ['slow_down'] * 4)
    fr += [[('slow_down', 0.75, 1.5 - 0.05 * i, 1.05, 70.0), ('no_speed_limit', 0.6, 1.5 - 0.05 * i, 1.05, 70.0)] for i in range(6)]
    fr += [[('slow_down', 0.8, 1.2 - 0.05 * i, 0.95, 80.0)] for i in range(3)]
    assert run(OFF, fr)['slow_down'] >= 3
    assert run(ON, fr)['slow_down'] == 0
