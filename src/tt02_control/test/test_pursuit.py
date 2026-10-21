"""뒷축 pure pursuit 기하 확인. python3 -m pytest src/tt02_control/test"""
import math
from tt02_control.pursuit import RearPursuit

L, AB, LA = 0.257, 0.06, 0.35
DT = 0.033


def fresh(**kw):
    kw.setdefault('lowpass', 1.0)
    kw.setdefault('delay_s', 0.0)
    return RearPursuit(wheelbase=L, axle_behind_bumper=AB, **kw)


def test_straight_on_line_is_zero():
    assert fresh().step(0.0, 0.0, 0.0, LA, 0.7, DT) == 0.0


def test_line_left_steers_left_and_symmetric():
    c = fresh()
    left = c.step(0.05, 0.0, 0.0, LA, 0.7, DT)
    c.reset()
    right = c.step(-0.05, 0.0, 0.0, LA, 0.7, DT)
    assert left > 0.02
    assert abs(left + right) < 1e-9


def test_circle_gives_turning_radius_steer():
    """차가 반지름 R 원 위에 접선 정렬: 조준점이 같은 원 위이므로 조향 = atan(L/R) 와 가까워야 한다 (2차식 근사 오차 수 % 이내)."""
    R = 1.25
    c = fresh(curv_scale=1.0)
    # 뒷축이 원 위, 범퍼 기준 x = la 지점의 선: 원 y = R - sqrt(R^2 - (x + AB + L)^2)
    xr = LA + AB + L
    y0 = R - math.sqrt(R * R - xr * xr)
    heading = math.atan(xr / math.sqrt(R * R - xr * xr))
    steer = c.step(y0, heading, 1.0 / R, LA, 0.7, DT)
    assert abs(steer - math.atan(L / R)) < 0.03


def test_curv_scale_halves_curvature_effect():
    a = fresh(curv_scale=1.0).step(0.0, 0.0, 1.0, LA, 0.7, DT)
    b = fresh(curv_scale=2.0).step(0.0, 0.0, 1.0, LA, 0.7, DT)
    assert 0 < b < a


def test_lowpass_approaches_command():
    c = fresh(lowpass=0.5)
    first = c.step(0.05, 0.0, 0.0, LA, 0.7, DT)
    for _ in range(20):
        last = c.step(0.05, 0.0, 0.0, LA, 0.7, DT)
    full = fresh().step(0.05, 0.0, 0.0, LA, 0.7, DT)
    assert abs(first - 0.5 * full) < 1e-9
    assert abs(last - full) < 1e-6


def test_prediction_moves_target_forward_on_straight():
    """지연 예측: 직진 중 선이 왼쪽에 있으면, 차가 앞으로 간 만큼 선 모델을 당겨도 횡위치는 그대로 (직선) -> 명령 동일."""
    a = fresh(delay_s=0.0).step(0.03, 0.0, 0.0, LA, 0.7, DT)
    b = fresh(delay_s=0.08).step(0.03, 0.0, 0.0, LA, 0.7, DT)
    assert abs(a - b) < 1e-6


def test_clipped_to_max_steer():
    c = fresh(max_steer=0.33)
    assert c.step(0.6, 0.5, 0.0, LA, 0.5, DT) == 0.33
