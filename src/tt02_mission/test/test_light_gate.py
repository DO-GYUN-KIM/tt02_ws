from tt02_mission.light_gate import LightGate, LightGateParams

GO = ('light_go', 0.9, 300, 100, 360, 250)      # 정면, 높이 150 px, h/w 2.5
STOP = ('light_stop', 0.9, 300, 100, 360, 250)
SMALL_GO = ('light_go', 0.9, 300, 100, 320, 150)  # 높이 50 px (먼 거리)
SIDE_GO = ('light_go', 0.7, 300, 100, 330, 250)   # 폭 30, h/w 5 (옆면)
LOW_GO = ('light_go', 0.3, 300, 100, 360, 250)


def run(seq, dt=0.1, armed=True, **kw):
    g = LightGate(LightGateParams(**kw))
    if armed:
        g.arm(0.0)
    out = []
    for i, dets in enumerate(seq):
        out.append(g.update(i * dt, dets))
    return out


def test_not_armed_never_goes():
    assert not any(run([[GO]] * 10, armed=False))


def test_three_green_goes():
    assert run([[STOP], [GO], [GO], [GO]]) == [False, False, False, True]


def test_red_resets():
    assert not any(run([[GO], [GO], [STOP], [GO], [GO]]))


def test_small_side_lowconf_ignored():
    assert not any(run([[SMALL_GO]] * 5))
    assert not any(run([[SIDE_GO]] * 5))
    assert not any(run([[LOW_GO]] * 5))


def test_two_green_isolated_not_enough():
    # 측정에서 본 오인식 패턴: 최대 2장 연속
    assert not any(run([[GO], [GO], [], [], [STOP], [GO], [GO], []]))


def test_one_gap_tolerated_two_gaps_reset():
    assert run([[GO], [], [GO], [GO]])[-1] is True
    assert not any(run([[GO], [], [], [GO], [GO]]))


def test_duration_needed_at_high_rate():
    out = run([[GO]] * 10, dt=1 / 30, min_go_duration_s=0.2)
    assert out.index(True) == 6   # 0.2 s 지난 첫 프레임


def test_latched_until_disarm():
    g = LightGate(LightGateParams())
    g.arm(0.0)
    for i in range(3):
        g.update(i * 0.1, [GO])
    assert g.update(0.4, [STOP]) is True
    g.disarm()
    assert g.update(0.5, [GO]) is False


def test_from_dict_ignores_unknown():
    p = LightGateParams.from_dict({'min_go_frames': 5, 'foo': 1})
    assert p.min_go_frames == 5
