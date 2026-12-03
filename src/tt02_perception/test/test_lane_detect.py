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


def lines_mask(bev, ys_cm, curv=0.0, near_cm=21, width_cm=3, slope=0.0):
    """y = y0 + slope x + curv/2 x^2 모양 흰선들 (선 폭 width_cm)."""
    w, h = bev.size
    mask = np.zeros((h, w), np.uint8)
    half = max(1, int(width_cm * bev.ppc / 2))
    for v in range(h):
        x_cm = (h - v) / bev.ppc
        if x_cm < near_cm:
            continue
        for y0 in ys_cm:
            u = int(round(bev.cm_to_px(x_cm, y0 + slope * x_cm + 100 * curv / 2 * (x_cm / 100) ** 2)[0]))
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


def test_own_line_lost_follows_partner_with_offset():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, 30]))                         # 차 밑 선(0)과 왼쪽 짝(30)
    r = d(lines_mask(bev, [30]))                        # 따라가던 선이 사라지고 짝만 보임
    assert r.valid and r.via_partner
    assert r.lateral_m == pytest.approx(0.0, abs=0.01)  # 옆 선(0.30)으로 갈아타지 않는다


def test_drifted_outward_reacquires_remembered_line_not_nearest():
    bev = FakeBev()
    d = LaneDetector(bev, lost_reset_frames=3)
    d(lines_mask(bev, [0, -30]))                        # 왼쪽 선(0)을 따라감, 짝은 오른쪽(-30)
    for _ in range(3):
        d(np.zeros((300, 240), np.uint8))               # 급커브에서 선을 다 놓침 -> 추적 위치 해제
    r = d(lines_mask(bev, [22, -8]))                    # 차가 오른쪽으로 밀려 짝(-8)이 차 중심에 더 가까움
    assert r.valid and r.lateral_m == pytest.approx(0.22, abs=0.015)


def test_single_line_after_reset_waits_when_side_known():
    bev = FakeBev()
    d = LaneDetector(bev, lost_reset_frames=1)
    d(lines_mask(bev, [0, -30]))
    d(np.zeros((300, 240), np.uint8))
    assert not d(lines_mask(bev, [-5])).valid           # 어느 쪽 선인지 모르면 잠시 잡지 않는다
    assert d(lines_mask(bev, [-5])).valid               # 계속 못 찾으면(2 x lost_reset_frames) 가까운 선으로 다시 잡는다


def test_never_accepts_jump_of_half_gap_or_more():
    bev = FakeBev()
    d = LaneDetector(bev, jump_accept_frames=2, search_half_cm=20)
    d(lines_mask(bev, [0]))
    for _ in range(4):
        r = d(lines_mask(bev, [16]))                    # 16 cm 옆에 선이 계속 보여도
        assert not (r.valid and r.lateral_m > 0.1)


def test_lane_change_moves_to_left_line():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, 30]))
    r = d(lines_mask(bev, [0, 30]), target_line=1)
    assert r.valid and r.lateral_m == pytest.approx(0.30, abs=0.01)
    assert r.own_line == 1 and r.centre_lateral_m == pytest.approx(0.15, abs=0.01)


def test_lane_change_target_is_absolute_and_reports_centre():
    bev = FakeBev()
    d = LaneDetector(bev)
    r = d(lines_mask(bev, [0, -30]))                    # 왼쪽 흰선(0) 위, 오른쪽 짝 -30
    assert r.own_line == 1 and r.centre_lateral_m == pytest.approx(-0.15, abs=0.01)
    r = d(lines_mask(bev, [0, -30]), target_line=1)     # 이미 왼쪽 선: 그대로
    assert r.lateral_m == pytest.approx(0.0, abs=0.01)
    r = d(lines_mask(bev, [0, -30]), target_line=-1)    # 오른쪽 흰선으로
    assert r.own_line == -1 and r.lateral_m == pytest.approx(-0.30, abs=0.01)
    assert r.centre_lateral_m == pytest.approx(-0.15, abs=0.01)   # 중앙은 어느 선을 따라가든 같다
    r = d(lines_mask(bev, [0, -30]), target_line=0)     # 0은 요청 없음: 오른쪽 선 유지
    assert r.own_line == -1 and r.lateral_m == pytest.approx(-0.30, abs=0.01)
    for y in [3, 6, 9, 12, 15]:                         # 옮겨 가는 동안 선이 차 쪽으로 다가와도 오른쪽 선을 지킨다
        r = d(lines_mask(bev, [y, y - 30]), target_line=0)
        assert r.valid and r.lateral_m == pytest.approx((y - 30) / 100, abs=0.015)
        assert r.centre_lateral_m == pytest.approx((y - 15) / 100, abs=0.015)


def test_lane_change_is_absolute_left_stays_left():
    """10-19: target_line은 절대 지정. 이미 왼쪽 선이면 +1이 와도 그대로."""
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, -30]))                       # 차 밑 선 + 오른쪽 선 -> 내 선은 왼쪽
    assert d.side == 'left'
    r = d(lines_mask(bev, [0, -30]), target_line=1)
    assert r.valid and r.lateral_m == pytest.approx(0.0, abs=0.01)


def test_lane_change_right_then_settles_and_keeps_with_zero():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, -30]))
    r = d(lines_mask(bev, [0, -30]), target_line=-1)
    assert d.side == 'right'
    assert r.valid and r.lateral_m == pytest.approx(-0.30, abs=0.01)
    for y in range(-28, 1, 2):                         # 차가 오른쪽 선 쪽으로 옮겨 감 (프레임당 2 cm)
        r = d(lines_mask(bev, [y, y + 30]), target_line=-1)
        assert r.valid and r.lateral_m == pytest.approx(y / 100, abs=0.015)
    r = d(lines_mask(bev, [0, 30]), target_line=0)     # 회피 끝: 0 = 지금 선 유지
    assert d.side == 'right' and r.lateral_m == pytest.approx(0.0, abs=0.01)


def test_lane_change_single_line_visible_uses_shifted_track():
    """틀이 애매할 때(선 하나만 새로 보임)도 옮겨 갈 선 근처에서 찾는다."""
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, 30]))
    assert d.side == 'right'
    r = d(lines_mask(bev, [30]), target_line=1)        # 내 선이 안 보이고 왼쪽 선만
    assert r.valid and r.lateral_m == pytest.approx(0.30, abs=0.02)


# 트랙 단면: 노랑 -20- 흰 -30- 흰 -20- 노랑. 아래에서 y는 cm, + 좌측

def test_washed_yellow_next_to_right_line_does_not_flip_side():
    bev = FakeBev()
    d = LaneDetector(bev)
    # 오른쪽 흰선(0) 위, 짝 흰선은 왼쪽(+30), 오른쪽 노란선(-20)이 빛반사로 하얗게 날아가 흰 마스크에 들어옴
    for _ in range(5):
        r = d(lines_mask(bev, [30, 0, -20]))
        assert r.valid and r.lateral_m == pytest.approx(0.0, abs=0.01)
        assert d.side == 'right'
    r = d(lines_mask(bev, [30, -20]))                    # 내 선이 사라짐: 짝 흰선(+30)을 따라가야 한다
    assert r.valid and r.via_partner and r.ref == 'W'
    assert r.lateral_m == pytest.approx(0.0, abs=0.015)
    assert d.side == 'right'


def test_yellow_mask_alone_keeps_own_line():
    bev = FakeBev()
    d = LaneDetector(bev)
    d(lines_mask(bev, [0, -30]), yellow=lines_mask(bev, [20]))   # 왼쪽 흰선(0), 바깥 노란선 +20
    assert d.side == 'left'
    r = d(np.zeros((300, 240), np.uint8), yellow=lines_mask(bev, [20]))
    assert r.valid and r.ref == 'Y'
    assert r.lateral_m == pytest.approx(0.0, abs=0.015)


def test_yellow_colour_breaks_single_line_ambiguity():
    bev = FakeBev()
    d = LaneDetector(bev, follow_line='right')
    # 흰선 한 줄(+10)과 그 오른쪽 20 cm 노란선만 보임 -> 그 흰선은 오른쪽 흰선이다
    r = d(lines_mask(bev, [10]), yellow=lines_mask(bev, [-10]))
    assert r.fit_ok and r.valid
    assert r.lateral_m == pytest.approx(0.10, abs=0.01)


def test_follow_line_param_picks_left_white_line():
    bev = FakeBev()
    d = LaneDetector(bev, follow_line='left')
    r = d(lines_mask(bev, [0, 30]))                      # 차 밑은 오른쪽 흰선이지만 왼쪽 흰선을 따라가라
    assert r.valid and r.lateral_m == pytest.approx(0.30, abs=0.01)


def test_slanted_lines_keep_side():
    bev = FakeBev()
    d = LaneDetector(bev)
    # 직선에서 출발해 30도까지 기울어진다. 기울면 가로로 잰 간격이 1/cos배로 넓어진다
    for k in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.577, 0.577, 0.5, 0.4, 0.3]:
        c = np.cos(np.arctan(k))
        r = d(lines_mask(bev, [0, 30 / c, -20 / c], slope=k))   # 오른쪽 흰선 위, 오른쪽 노란선이 흰색으로 보임
        assert r.valid and d.side == 'right'
        assert r.lateral_m == pytest.approx(0.5 * k, abs=0.02)
    r = d(lines_mask(bev, [30 / c, -20 / c], slope=k))         # 내 선을 놓침 (30도면 짝 흰선이 BEV 밖이라 17도에서)
    assert r.valid and r.via_partner
    assert r.lateral_m == pytest.approx(0.5 * k, abs=0.02)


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
