from tt02_lane_follow.lat_ramp import LatRamp


def run(r, v, t0, t1, R, dt=0.1):
    t = t0
    while t <= t1 + 1e-9:
        r.update(v, t, R); t += dt


def test_ramp_linear_at_04():
    r = LatRamp()
    run(r, 0.4, 0.0, 1.9, 1.5)            # 1.9 s * 0.4 = 0.76 m
    assert abs(r.ratio(1.5) - 0.76 / 1.5) < 0.02
    run(r, 0.4, 2.0, 5.0, 1.5)
    assert r.ratio(1.5) == 1.0


def test_no_growth_when_stopped():
    r = LatRamp()
    run(r, 0.0, 0.0, 10.0, 1.5)
    assert r.ratio(1.5) == 0.0


def test_off_when_zero():
    r = LatRamp()
    assert r.ratio(0.0) == 1.0
    assert r.update(0.4, 0.0, 0.0) is False


def test_once_only_after_restart():
    r = LatRamp()
    run(r, 0.5, 0.0, 4.0, 1.5)
    run(r, 0.0, 4.1, 8.0, 1.5)           # 횡단보도 정지
    assert r.ratio(1.5) == 1.0           # 재출발 때 다시 0 으로 안 감


def test_gap_capped():
    r = LatRamp()
    r.update(0.5, 0.0, 1.5); r.update(0.5, 5.0, 1.5)   # 5 s 끊김 -> 0.2 s 만 셈
    assert abs(r.dist - 0.1) < 1e-9


def test_done_flag_once():
    r = LatRamp(); flags = []
    t = 0.0
    for _ in range(100):
        flags.append(r.update(0.5, t, 1.5)); t += 0.1
    assert flags.count(True) == 1
