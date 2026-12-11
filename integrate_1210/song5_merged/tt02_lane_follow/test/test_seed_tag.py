"""12-11 area 좌우 표시로 선 새로 잡기 (pl_side_tag): 차가 비스듬해 왼쪽 선이 앞을 가로질러도 왼쪽 선으로."""
import math
import numpy as np
from tt02_lane_follow import lane_core as LC
from tt02_lane_follow.perline import PerLineEstimator


def _line(d, ang, x0=0.12, x1=1.2, n=80):
    x = np.linspace(x0, x1, n)
    return np.c_[x, d - x * math.tan(ang)]


def _mode(tag, T, pts):
    est = PerLineEstimator(LC, dict(side_tag=tag))
    est.tags = T
    est.update(pts, 0.0)
    return est.mode


def test_crossing_left_line_tagged_left():
    pts = _line(0.15, math.radians(25))          # 왼쪽 선이 차 앞에서 진행선을 가로지름 (보이는 부분 대부분 y<0)
    T = np.ones(len(pts))                         # area: 길이 이 선의 오른쪽 -> 왼쪽 선
    assert _mode(0, T, pts) == "right_only"       # 예전: 오른쪽 선으로 착각
    assert _mode(1, T, pts) == "left_only"


def test_no_tags_same_as_before():
    pts = np.r_[_line(0.26, 0.0), _line(-0.26, 0.0)]
    assert _mode(1, np.zeros(len(pts)), pts) == _mode(0, None, pts) == "both"


def test_tagged_two_lines():
    pts = np.r_[_line(0.26, 0.0), _line(-0.26, 0.0)]
    T = np.r_[np.ones(80), -np.ones(80)]
    assert _mode(1, T, pts) == "both"
