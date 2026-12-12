"""12-12 도균 '직진 0.8, 코너 0.6, 회피 0.6 (0.45 이상)': yaml 값과 회피 하한 코드 확인 (ROS 없음)."""
import os
import yaml

HERE = os.path.dirname(__file__)
PKG = os.path.join(HERE, '..')
LANE = os.path.join(PKG, '..', 'tt02_lane_follow', 'config', 'lane_test.yaml')


def _y(p):
    with open(p, encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_avoid_speed_values():
    a = _y(os.path.join(PKG, 'config', 'avoid.yaml'))['avoid']['ros__parameters']
    assert a['v_avoid'] == 0.60 and a['v_avoid_min'] == 0.45 and a['v_avoid_mode'] == 'fixed'


def test_avoid_floor_code():
    src = open(os.path.join(PKG, 'tt02_mission_test', 'avoid_node.py'), encoding='utf-8').read()
    assert "P('v_avoid_min', 0.0)" in src          # 기본 끔 = 예전
    assert "v_ref = max(v_ref, min(float(self.g('v_avoid_min')), float(self.v_run)))" in src
    assert "d_cmd, v = self.steer, 0.0" in src       # 길 없음은 그대로 0


def _floor(v_ref, v_min, v_run):                    # avoid_node 의 식과 같음
    return max(v_ref, min(v_min, v_run))


def test_avoid_floor_math():
    assert _floor(0.30, 0.45, 0.60) == 0.45          # 길이 휘어 줄인 속도 -> 하한
    assert _floor(0.60, 0.45, 0.60) == 0.60
    assert _floor(0.30, 0.0, 0.60) == 0.30           # 끄면 예전
    assert _floor(0.30, 0.45, 0.35) == 0.35          # var 로 회피 속도가 낮으면 그 이상 안 올림


def test_lane_speed_values():
    if not os.path.exists(LANE):
        return                                       # 패키지 따로 있을 때
    l = _y(LANE)
    lf, ld = l['lane_follow']['ros__parameters'], l['lane_to_drive']['ros__parameters']
    assert lf['v_set'] == 0.8 and lf['v_min'] == 0.6 and lf['v_steer'] == 0.6
    assert ld['v_max_cmd'] >= lf['v_set']            # 상한이 직진 목표를 깎지 않게
    assert ld['coast_step_k'] > 0                    # 서행 진입 = 바로 내림 (중립 1560 안 씀)
