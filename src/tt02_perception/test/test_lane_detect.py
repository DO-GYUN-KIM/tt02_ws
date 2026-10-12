"""합성 BEV로 흰선 하나 추적(LaneDetector)과 흰선 마스크(LineMask) 확인. python3 -m pytest src/tt02_perception/test"""
import numpy as np
import pytest

from tt02_perception.lane_detect import LaneDetector


class FakeBev:
    def __init__(self, ppc=2.0, width_cm=120, length_cm=150):
        self.ppc, self.length_cm = ppc, length_cm
        self.size = (int(width_cm * ppc), int(length_cm * ppc))

    def cm_to_px(self, x, y):
        return [self.size[0] / 2 - y * self.ppc, self.size[1] - x * self.ppc]

    def px_to_m(self, u, v):
        return (self.size[1] - v) / self.ppc / 100, (self.size[0] / 2 - u) / self.ppc / 100


def lines_mask(bev, ys_cm, curv=0.0, near_cm=21, width_cm=3):
    """y = y0 + curv/2 x^2 모양 흰선들 (선 폭 width_cm)."""
    w, h = bev.size
    mask = np.zeros((h, w), np.uint8)
    half = max(1, int(width_cm * bev.ppc / 2))
    for v in range(h):
        x_cm = (h - v) / bev.ppc
        if x_cm < near_cm:
            continue
        for y0 in ys_cm:
            u = int(round(bev.cm_to_px(x_cm, y0 + 100 * curv / 2 * (x_cm / 100) ** 2)[0]))
            mask[v, max(0, u - half):max(0, u + half + 1)] = 255
    return mask


@pytest.mark.parametrize('offset', [0, 6, -6])
def test_follows_nearest_white_line_not_center(offset):
    bev = FakeBev()
    d = LaneDetector(bev)
    r = d(lines_mask(bev, [offset, offset + 30]))      # 차 근처 선과 30 cm 옆 선
    assert r.valid
    assert r.lateral_m == pytest.approx(offset / 100, abs=0.01)


@pytest.mark.parametrize('curv', [0.6, -0.6, 1.3])
def test_curve(curv):
    bev = FakeBev()
    r = LaneDetector(bev)(lines_mask(bev, [0, -30], curv=curv))
    assert r.valid
    assert r.lateral_m == pytest.approx(curv / 2 * 0.5 ** 2, abs=0.02)
    assert r.curvature == pytest.approx(curv, abs=0.2)


def test_keeps_tracked_line_when_car_drifts():
    bev = FakeBev()
    d = LaneDetector(bev)
    for y in [0, 3, 6, 9, 12, 15, 18]:                  # 차가 오른쪽으로 밀려 선이 왼쪽(+)으로 간다
        r = d(lines_mask(bev, [y, y - 30]))
        assert r.valid and r.lateral_m == pytest.approx(y / 100, abs=0.015)


def test_rejects_sudden_jump_to_other_line():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, 30]))
    r = d(lines_mask(bev, [30]))                        # 따라가던 선이 사라지고 옆 선만 보임
    assert not r.valid


def test_lane_change_moves_to_left_line():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, 30]))
    r = d(lines_mask(bev, [0, 30]), target_line=1)
    assert r.valid and r.lateral_m == pytest.approx(0.30, abs=0.01)


def test_empty():
    bev = FakeBev()
    assert not LaneDetector(bev)(np.zeros((300, 240), np.uint8)).valid


def test_mask_keeps_thin_white_drops_yellow_and_bright_floor():
    cv2 = pytest.importorskip('cv2')
    from tt02_perception.line_mask import LineMask
    img = np.full((300, 240, 3), 30, np.uint8)          # 검은 트랙
    img[:, 100:106] = (230, 230, 230)                   # 흰선 3 cm (2 px/cm)
    img[:, 160:166] = (40, 210, 230)                    # 노란선 (BGR)
    img[:, 200:] = (200, 200, 200)                      # 트랙 밖 밝은 바닥 20 cm
    m = LineMask(2.0)(img)
    assert m[:, 100:106].mean() > 200
    assert m[:, 160:166].max() == 0
    assert m[:, 205:].max() == 0
