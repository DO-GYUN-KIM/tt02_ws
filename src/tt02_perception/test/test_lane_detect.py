"""합성 BEV 마스크로 LaneDetector 확인 (numpy만 필요). python3 -m pytest src/tt02_perception/test"""
import numpy as np
import pytest

from tt02_perception.lane_detect import LaneDetector


class FakeBev:
    def __init__(self, ppc=1.0, width_cm=120, length_cm=150):
        self.ppc, self.length_cm = ppc, length_cm
        self.size = (int(width_cm * ppc), int(length_cm * ppc))

    def cm_to_px(self, x, y):
        return [self.size[0] / 2 - y * self.ppc, self.size[1] - x * self.ppc]

    def px_to_m(self, u, v):
        return (self.size[1] - v) / self.ppc / 100, (self.size[0] / 2 - u) / self.ppc / 100


def lane_mask(bev, offset_cm, width_cm=30, curv=0.0, drop=None, near_cm=21, extra=()):
    """중앙선 y = offset + curv/2 x^2 인 차로의 좌우 흰선 (선 폭 3 px)."""
    w, h = bev.size
    mask = np.zeros((h, w), np.uint8)
    for v in range(h):
        x_cm = (h - v) / bev.ppc
        if x_cm < near_cm:
            continue
        yc = offset_cm + 100 * curv / 2 * (x_cm / 100) ** 2
        ys = [yc + sgn * width_cm / 2 for side, sgn in (('left', 1), ('right', -1)) if side != drop]
        for y in ys + [yc + e for e in extra]:
            u = int(round(bev.cm_to_px(x_cm, y)[0]))
            mask[v, max(0, u - 1):max(0, u + 2)] = 255
    return mask


@pytest.mark.parametrize('offset', [0, 8, -8])
def test_both_lines_center(offset):
    bev = FakeBev()
    d = LaneDetector(bev)
    r = d(lane_mask(bev, offset))
    assert r.valid and r.lines_seen == 2
    assert r.lateral_m == pytest.approx(offset / 100, abs=0.01)
    assert d.lane_width_m == pytest.approx(0.30, abs=0.02)


@pytest.mark.parametrize('curv', [0.4, -0.6, 1.3])
def test_curve(curv):
    bev = FakeBev()
    r = LaneDetector(bev)(lane_mask(bev, 0, curv=curv))
    assert r.valid
    assert r.lateral_m == pytest.approx(curv / 2 * 0.5 ** 2, abs=0.02)
    assert r.curvature == pytest.approx(curv, abs=0.15)


def test_one_line_needs_width():
    bev = FakeBev()
    d = LaneDetector(bev, lane_width_cm=0)
    assert not d(lane_mask(bev, 0, drop='right')).valid       # 폭을 모르면 중앙 추정 불가
    d(lane_mask(bev, 0))                                       # 두 선이 보이면 폭 학습
    for drop in ('right', 'left'):
        r = d(lane_mask(bev, 8, drop=drop))
        assert r.valid and r.lines_seen == 1
        assert r.lateral_m == pytest.approx(0.08, abs=0.01)


def test_given_width_and_empty():
    bev = FakeBev()
    d = LaneDetector(bev, lane_width_cm=30)
    assert d(lane_mask(bev, -5, drop='left')).lateral_m == pytest.approx(-0.05, abs=0.01)
    assert not d(np.zeros((150, 120), np.uint8)).valid


def test_target_line_shift():
    bev = FakeBev()
    r = LaneDetector(bev)(lane_mask(bev, 0), target_line=1)
    assert r.lateral_m == pytest.approx(0.30, abs=0.02)


def test_picks_own_lane_among_parallel_lines():
    bev = FakeBev()
    r = LaneDetector(bev)(lane_mask(bev, 3, extra=(45, -45)))   # 옆 차로 흰선이 30 cm 간격으로 더 있음
    assert r.valid and r.lines_seen == 2
    assert r.lateral_m == pytest.approx(0.03, abs=0.01)


@pytest.mark.parametrize('curv', [0.0, 1.3])
def test_short_bev_2px_per_cm(curv):
    bev = FakeBev(ppc=2.0, length_cm=100)      # tt02.yaml 설정과 같은 BEV 크기
    r = LaneDetector(bev)(lane_mask(bev, 5, curv=curv))
    assert r.valid and r.lines_seen >= 1          # 급커브에선 안쪽 선이 중심을 넘어 한 선만 잡을 수 있다
    assert r.lateral_m == pytest.approx(0.05 + curv / 2 * 0.5 ** 2, abs=0.02)
