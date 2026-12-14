"""미션 상태머신 계산 시험 (ROS 없음). mission.yaml 의 실제 미션 목록으로 한 바퀴 가짜 신호를 넣음."""
import json
import os
import re

import yaml

from tt02_mission_test.sm_core import MissionSM, Obs, resolve

HERE = os.path.dirname(__file__)


def load():
    y = yaml.safe_load(open(os.path.join(HERE, '..', 'config', 'mission.yaml'), encoding='utf-8'))['mission_sm']['ros__parameters']
    M = resolve(json.loads(y['missions_json']), dict(v_slow=y['v_slow'], v_slow9=y['v_slow'], stop_at=y['stop_at']))
    cfg = dict(conf={'_default': 0.5, 'cone': 0.4}, max_x={'cone': 1.2}, max_y={'cone': 0.6}, min_n={'cone': 2},
               skip_min_s=3.0, skip_frames=3, decel=0.6, v_creep=0.12, floor_gone_s=0.5, floor_after_m=0.5,
               near={a: (b, float(x)) for a, b, x in zip(y.get('near_names', []), y.get('near_base', []), y.get('near_x', []))})
    return MissionSM(M, cfg), y


class Sim:
    def __init__(self):
        self.sm, self.y = load(); self.t = 0.0; self.travel = 0.0; self.log = []

    def tick(self, n=1, dets=(), dt=0.1, v=0.3, **kw):
        out = None
        for _ in range(n):
            self.t += dt; self.travel += v * dt
            o = Obs(t=self.t, dets=list(dets), det_frame=True, travel=self.travel, **kw)
            out = self.sm.update(o); self.log += out.events
        return out


def sign(name, X=2.0, conf=0.9, h=40):
    return (name, conf, X, 0.0, h)


def name(sim):
    return re.sub(r'\(.*', '', sim.sm.mis()['name']) if sim.sm.mis() else 'end'


def test_full_lap_in_order():
    s = Sim()
    assert name(s.tick()) if False else name(s) == '감속구간'
    out = s.tick(3, [sign('slow_down')])
    assert out.arm_line and out.v_cap is None
    out = s.tick(2, line_rem=0.3)
    out = s.tick(1, line_rem=-0.01)
    assert out.v_cap == s.y['v_slow']
    s.tick(2, line_rem=None)
    out = s.tick(1, line_rem=-0.01)
    assert out.v_cap is None and name(s) == '지그재그'
    s.tick(3, [sign('slow_down')]); s.tick(2, line_rem=0.5); out = s.tick(1, line_rem=0.0)
    assert out.v_cap == s.y['v_slow']
    out = s.tick(3, [sign('road_crosswalk')])
    assert name(s) == '횡단보도' and out.v_cap == s.y['v_slow'], s.log      # keep_cap: 서행 이어 감
    out = s.tick(1, line_rem=0.5)
    assert out.v_cap < s.y['v_slow'] + 1e-9
    out = s.tick(1, line_rem=0.02)
    assert out.v_cap == 0.0
    out = s.tick(34)
    assert out.v_cap == 0.0
    out = s.tick(2)
    assert name(s) == '회피+갈림길' and out.mode == 'avoid' and out.v_cap is None
    s.tick(5, avoid_mode=1, fork_choice=2)
    out = s.tick(1, fork_choice=2)
    assert out.route_side == 'R'
    s.tick(3, [sign('road_b', X=0.8)])
    out = s.tick(10)
    assert name(s) == '회피+갈림길'           # 0.3 m 만 감: 아직
    out = s.tick(8)           # 글자 사라짐 + 0.5 s + 0.5 m
    assert name(s) == '콘' and out.mode == 'lane', s.log
    s.tick(3, [sign('cone', X=3.0, conf=0.9)])          # 멀리 있는 콘은 시작 안 함
    assert name(s) == '콘' and s.sm.k == 0
    out = s.tick(2, [sign('cone', X=0.9), ('cone', 0.8, 1.0, -0.3, 30)])
    assert out.mode == 'cone'
    out = s.tick(2, cone_done=True)
    assert name(s) == '서행+신호등' and out.mode == 'lane'
    out = s.tick(3, [sign('road_slow', X=1.5)])
    assert out.v_cap == s.y['v_slow'] and not out.arm_line     # 12-10: 가까운 횡단보도 전엔 정지선 안 찾음 (서행 시작선 오인 방지)
    out = s.tick(3, [sign('road_crosswalk', X=1.5)])
    assert not out.arm_line                                    # 1.2 m 밖
    out = s.tick(3, [sign('road_crosswalk', X=1.1)])
    assert out.arm_line
    out = s.tick(1, line_rem=0.02)
    assert out.v_cap == 0.0
    out = s.tick(50, [sign('light_stop')])
    assert out.v_cap == 0.0                     # 빨간불이면 계속 서 있음 (끝없이)
    s.tick(4, [sign('light_front_go')]); assert out.v_cap == 0.0
    out = s.tick(1, [sign('light_front_go')])
    assert name(s) == '주차' and out.v_cap is None, s.log
    out = s.tick(3, [sign('parking')])
    assert out.mode == 'park'
    assert s.sm.missed == []


def test_skip_ahead_when_sign_missed():
    s = Sim()
    s.tick(40)                                   # 서행 표지판 못 봄 (4 s)
    out = s.tick(3, [sign('slow_down')])         # 이건 감속구간 자기 표지판으로 받음 (위치 없음)
    assert name(s) == '감속구간'
    s = Sim(); s.tick(40)
    out = s.tick(3, [sign('road_crosswalk')])    # 감속구간·지그재그 다 놓치고 횡단보도 신호 -> 바로 횡단보도
    assert name(s) == '횡단보도' and s.sm.missed == ['감속구간(2)', '지그재그(4)'], s.log
    assert out.arm_line


def test_old_sign_does_not_skip():
    """미션 들어오기 전부터 보이던 표지판(위치 없음)은 건너뛰기에 안 씀"""
    s = Sim()
    s.tick(3, [sign('slow_down')])               # 감속구간 시작
    out = s.tick(10, [sign('slow_down')])        # 같은 표지판이 계속 보임 -> 지그재그로 건너뛰면 안 됨
    assert name(s) == '감속구간'


def test_position_force_and_window():
    s = Sim()
    out = s.tick(3, [sign('slow_down')], pose=(9.5, 4.5, -1.57))     # 지그재그 자리에서 본 서행 표지판 -> 감속구간 창 밖
    assert name(s) == '지그재그' or s.sm.k == 0, s.log
    s = Sim()
    out = s.tick(1, pose=(5.2, 5.58, 0.0))       # 감속구간 끝을 지남 -> 강제 진행
    assert name(s) == '지그재그' and s.sm.missed == ['감속구간(2)']


def test_fork_lock_transitions_immediately_without_delay():
    """앞 미션에 머물러 있더라도 갈림길 A/B 확정 즉시 회피+갈림길 전이 및 route_side 발행"""
    s = Sim()
    assert name(s) == '감속구간'
    out = s.tick(1, fork_choice=2)
    assert name(s) == '회피+갈림길' and out.mode == 'avoid' and out.route_side == 'R', (name(s), out)
    s2 = Sim()
    out2 = s2.tick(1, avoid_mode=1, fork_choice=1)
    assert name(s2) == '회피+갈림길' and out2.mode == 'avoid' and out2.route_side == 'L', (name(s2), out2)


def test_sensor_stop_only_on_sensor():
    s = Sim()
    out = s.tick(1, cam_ok=False)
    assert out.sensor_stop and out.v_cap == 0.0
    out = s.tick(1)
    assert not out.sensor_stop and out.v_cap is None


def test_no_skip_during_avoid_steering():
    s = Sim()
    s.sm._enter_mission(3, s.t, 'test', [])
    s.tick(40, avoid_mode=1)
    out = s.tick(3, [sign('cone', X=0.9), ('cone', 0.8, 1.0, -0.3, 30)], avoid_mode=1)
    assert name(s) == '회피+갈림길'
    out = s.tick(3, [sign('cone', X=0.9), ('cone', 0.8, 1.0, -0.3, 30)], avoid_mode=0)
    assert name(s) == '콘', s.log


def test_avoid_ends_on_fork_done_while_avoid_still_on():
    """183027 1바퀴: 바닥 A 지나고 갈림길 끝 신호(1 s 펄스)가 왔는데 회피 노드는 7 s 더 모드 1 -> 콘을 놓침. 이제는 넘어가야 함"""
    s = Sim()
    s.sm._enter_mission(3, s.t, 'test', [])
    s.tick(20, avoid_mode=1)
    s.tick(10, [sign('road_a', X=1.2)], avoid_mode=1)          # 바닥 글자
    s.tick(20, avoid_mode=1)                                    # 글자 지나감, 회피는 계속
    assert name(s) == '회피+갈림길'
    s.tick(5, avoid_mode=1, fork_done=True)                     # 갈림길 끝 펄스
    s.tick(5, avoid_mode=1)
    cones = [('cone', 0.8, 0.6, -0.2, 30), ('cone', 0.8, 0.7, 0.2, 30)]
    s.tick(4, cones, avoid_mode=1)
    assert name(s) == '콘', s.log


def test_same_sign_not_used_twice():
    """183027: 출발 4 s 뒤 서행 표지판 하나로 감속구간 확인 -> 같은 표지판으로 지그재그 건너뛰던 문제"""
    s = Sim()
    s.tick(40)                                   # 출발 대기 (표지판 안 보임)
    s.tick(30, [sign('slow_down')])             # 감속구간 표지판 계속 보임
    assert name(s) == '감속구간', s.log
    assert not s.sm.missed


def test_floor_release_and_route_hold():
    """12-10: 회피 중(avoid_mode 1)이어도 바닥 글자 지나고 0.5 m 가면 floor_passed 를 알리고,
    회피가 끝나 미션이 넘어간 뒤에도 바닥 글자 뒤 route_hold_m(2.0 m)까지 route_side 를 유지."""
    s = Sim(); s.sm.c['route_hold_m'] = 2.0          # 12-10 묶음에서는 기본 0 (꺼짐) -> 켠 경우를 시험
    s.sm.i = [i for i, m in enumerate(s.sm.M) if m.get('route_side')][0]; s.sm.k = 0; s.sm.t_mis = s.t
    out = s.tick(3, avoid_mode=1, fork_choice=1)
    assert out.route_side == 'L' and not out.floor_passed
    s.tick(3, [sign('road_a', X=0.8)], avoid_mode=1, fork_choice=1)
    out = s.tick(10, avoid_mode=1, fork_choice=1)          # 글자 사라진 뒤 1.0 s, 0.3 m: 아직
    assert not out.floor_passed and name(s) == '회피+갈림길'
    out = s.tick(8, avoid_mode=1, fork_choice=1)           # 0.54 m
    assert out.floor_passed and name(s) == '회피+갈림길' and out.mode == 'avoid'   # 회피 노드가 끝낼 차례 (sm 은 기다림)
    out = s.tick(1, avoid_mode=0, fork_choice=1)           # 회피 끝 -> 미션 끝, 길 신호는 유지
    assert name(s) == '콘' and out.route_side == 'L', s.log
    out = s.tick(40, fork_choice=1)                        # 바닥 글자 뒤 약 1.8 m
    assert out.route_side == 'L'
    out = s.tick(10, fork_choice=1)                        # 2.0 m 넘음 (약 2.07 m)
    assert out.route_side == ''
