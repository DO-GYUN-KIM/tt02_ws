"""12-11 콘 출구 선 착각: 차가 왼쪽 선 쪽으로 비스듬히 서면 그 선이 오른쪽 선으로 붙던 것 (pl_seed_e0)."""
import math
import numpy as np
from tt02_lane_follow import lane_core as LC
from tt02_lane_follow.perline import PerLineEstimator


def _line(d, ang, x0=0.12, x1=1.2, n=80):
    x = np.linspace(x0, x1, n)
    return np.c_[x, d - x * math.tan(ang)]


def _seed_sides(pts, e0):
    est = PerLineEstimator(LC, dict(seed_e0=e0))
    return {s: round(float(v[0][0]), 3) for s, v in est._seed(pts).items()}


def test_angled_left_line_old_gives_right_new_gives_left():
    pts = _line(0.15, math.radians(25))          # 왼쪽 선 (차 위치에서 +0.15 m), 앞에서 진행선 가로지름
    old = _seed_sides(pts, 0.0)
    new = _seed_sides(pts, 0.03)
    assert -1 in old and 1 not in old            # 예전: 오른쪽 선으로 붙음
    assert 1 in new and -1 not in new            # 수정: 왼쪽 선
    assert new[1] > 0.1


def test_straight_two_lines_unchanged():
    pts = np.r_[_line(0.26, 0.0), _line(-0.26, 0.0)]
    assert _seed_sides(pts, 0.0).keys() == _seed_sides(pts, 0.03).keys() == {1, -1}


def test_angled_right_line_symmetric():
    pts = _line(-0.15, -math.radians(25))       # 오른쪽 코너에서 오른쪽 선 쪽으로 비스듬히
    new = _seed_sides(pts, 0.03)
    assert -1 in new and 1 not in new
