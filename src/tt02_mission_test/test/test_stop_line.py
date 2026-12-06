import math
import numpy as np
from tt02_mission_test.stop_line import (AnchorCfg, LineAnchor, x_of_row, row_of_x, fit_pitch, cross_line, split_passes)


def drive(anchor, line_x_world, xs, yaw_rate=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for x in xs:                       # 차가 +x 로 진행, 뒷축 위치 x
        seen = line_x_world - x
        out.append(anchor.observe((x, 0.0, 0.0), yaw_rate, seen + rng.normal(0, noise)))
    return out


def test_far_not_used_and_remaining():
    a = LineAnchor(AnchorCfg(anchor_max_x=0.8, wheel_ahead=0.257))
    r = drive(a, 3.0, np.arange(1.5, 2.45, 0.05))
    assert r[0] == 'far' and 'used' in r
    assert a.n_far > 0
    assert abs(a.remaining((2.7, 0.0, 0.0)) - (3.0 - 2.7 - 0.257)) < 1e-6


def test_turning_rejected():
    a = LineAnchor(AnchorCfg())
    r = drive(a, 3.0, np.arange(2.3, 2.45, 0.05), yaw_rate=math.radians(15))
    assert set(r) == {'turn'} and a.fixed and a.from_turn                  # 직선 관측이 없으면 회전 관측으로 대신
    assert abs(a.remaining((2.5, 0, 0)) - (3.0 - 2.5 - 0.257)) < 1e-6


def test_straight_overrides_turn():
    a = LineAnchor(AnchorCfg(wheel_ahead=0.0))
    a.observe((0, 0, 0), math.radians(20), 0.70)      # 회전 중 (5 cm 틀린 값)
    a.observe((0, 0, 0), 0.0, 0.75)                   # 직선
    a.observe((0, 0, 0), math.radians(20), 0.70)      # 직선 고정 뒤 회전 관측은 버림
    assert not a.from_turn and abs(a.remaining((0, 0, 0)) - 0.75) < 1e-9


def test_keeps_updating_median():
    a = LineAnchor(AnchorCfg(keep_n=3))
    a.observe((0, 0, 0), 0, 0.7); a.observe((0, 0, 0), 0, 0.72)
    a.observe((0, 0, 0), 0, 0.74); a.observe((0, 0, 0), 0, 0.76)
    assert abs(a.anchor()[0] - 0.74) < 1e-9          # 최근 3개 중앙값


def test_jump_rejected_and_rotated_pose():
    a = LineAnchor(AnchorCfg(wheel_ahead=0.25))
    a.observe((1.0, 1.0, math.pi / 2), 0, 0.6)          # 차가 +y 를 봄 -> 선 (1.0, 1.6)
    assert a.observe((1.0, 1.0, math.pi / 2), 0, 0.3) == 'jump'
    assert abs(a.remaining((1.0, 1.2, math.pi / 2)) - (1.6 - 1.2 - 0.25)) < 1e-9


def test_fit_pitch_recovers_true():
    fy, cy, h, cx = 480.0, 240.0, 0.234, 0.30
    passes = []
    for line in (2.0, 3.5):
        xs = np.arange(0.9, 1.6, 0.03); travel = xs - xs[0]
        dist = line - xs[::-1] if False else None
        pos = np.linspace(line - 1.25, line - 0.55, 20)
        seen = line - pos
        rows = row_of_x(seen, 23.0, fy, cy, h, cx)       # 실제 pitch 23°
        passes.append((rows, pos - pos[0]))
    r = fit_pitch(passes, fy, cy, h, cx)
    assert abs(r['pitch'] - 23.0) < 0.05 and r['rms_cm'] < 0.1


def test_row_x_roundtrip():
    x = np.array([0.6, 0.9, 1.2])
    v = row_of_x(x, 20.7, 480, 240, 0.218, 0.3)
    assert np.allclose(x_of_row(v, 20.7, 480, 240, 0.218, 0.3), x)


def test_cross_line_rejects_narrow_mark():
    y = np.linspace(-0.2, 0.2, 80)
    line = np.c_[0.9 + 0 * y, y]
    mark = np.c_[0.6 + 0 * y[:30], y[:30] * 0.3]          # 폭 좁은 글자 조각
    r = cross_line(np.vstack([line, mark]))
    assert r is not None and abs(r['x'] - 0.9) < 0.02


def test_split_passes():
    t = np.arange(20) * 0.1; x = np.r_[np.linspace(1.2, 0.6, 10), np.linspace(1.2, 0.6, 10)]
    p = split_passes(t, x, np.zeros(20), np.zeros(20), min_n=5)
    assert len(p) == 2
