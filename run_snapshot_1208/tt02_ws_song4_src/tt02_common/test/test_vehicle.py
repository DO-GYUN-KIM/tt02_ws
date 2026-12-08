import math
import pytest
from tt02_common.vehicle import from_dict, FIELDS
from tt02_common.encoder import EncoderSpeed, EncoderDistance, Sustained

BASE = dict(wb=0.257, steer_angle_rad=[-0.3148, 0.0, 0.2970], steer_us=[1335.0, 1604.0, 1860.0],
            enc_m_per_count=0.000887, lidar_x=0.283, lidar_y=0.0, lidar_yaw=math.pi, lidar_self_r=0.18,
            cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0, body_center_ahead=0.13475)


def test_limits_and_radius():
    v = from_dict(BASE)
    assert v.max_left == pytest.approx(0.2970) and v.max_right == pytest.approx(0.3148)
    assert v.r_min_left() == pytest.approx(0.84, abs=0.005)     # 12-03 원 돌기 좌 0.84
    assert v.r_min_right() == pytest.approx(0.79, abs=0.005)    # 우 0.79


def test_to_us_ends_center_and_clip():
    v = from_dict(BASE)
    assert v.to_us(0.0) == 1604.0
    assert v.to_us(v.max_left) == 1860.0 and v.to_us(-v.max_right) == 1335.0
    assert v.to_us(1.0) == 1860.0 and v.to_us(-1.0) == 1335.0
    assert v.clip(0.5) == pytest.approx(0.2970)


def test_missing_value_names_field():
    d = dict(BASE); d.pop('cam_h')
    with pytest.raises(ValueError, match='vehicle.cam_h'):
        from_dict(d)


def test_table_must_be_sorted_with_zero():
    for bad in ([0.3, 0.0, -0.3], [-0.3, 0.1, 0.3]):
        d = dict(BASE); d['steer_angle_rad'] = bad
        with pytest.raises(ValueError):
            from_dict(d)


def test_encoder():
    s = EncoderSpeed(0.001, 0.1)
    s.update(0, 0.0); s.update(100, 0.1)
    assert s.v == pytest.approx(1.0) and s.hz == pytest.approx(1000.0)
    d = EncoderDistance(0.001)
    assert d.step(10) == 0.0 and d.step(30) == pytest.approx(0.02) and d.step(5) == 0.0


def test_encoder_burst_uses_stamp():
    """12-08: 0.1 s 끊겼다 한꺼번에 들어와도 stamp 로 계산하면 속도가 그대로 (실제 0.6 m/s 근처)."""
    k = 0.000868
    s = EncoderSpeed(k, 0.1)
    c = 0.0; vs = []
    for i in range(100):                      # 50 Hz, 700 카운트/s (0.61 m/s)
        t = i * 0.02; c = 700.0 * t
        s.update(c, t); vs.append(s.v)
    assert max(vs[10:]) == pytest.approx(700 * k, rel=0.03)
    assert s.hz < 1600


def test_sustained():
    h = Sustained(0.1)
    assert not h.update(True, 0.0)            # 한 번 튄 값
    assert not h.update(False, 0.1)
    assert not h.update(True, 0.2)
    assert h.update(True, 0.3)                # 창 두 개 연달아 = 0.1 s 이상 계속
    assert Sustained(0.0).update(True, 5.0)   # 0 = 예전처럼 즉시
