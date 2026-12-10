"""12-10 흰 가로선 판정 시험 (ROS 없음): 범퍼 기준, 한 주기 예측, 정지 굴러갈 거리, 가까운 횡단보도 이름."""
from tt02_mission_test.sm_core import MissionSM, Obs

M_SLOW = [{"name": "감속", "steps": [{"type": "line", "at": 0.0, "cap_after": 0.3},
                                      {"type": "line", "at": 0.0, "cap_after": None}]}]
M_STOP = [{"name": "정지", "steps": [{"type": "line", "at": 0.03, "stop": True, "cap_after": 0.0},
                                      {"type": "hold", "time_s": 3.5}]}]
M_GATE = [{"name": "서행+신호등", "steps": [{"type": "sign", "classes": ["road_crosswalk_near"], "frames": 3},
                                            {"type": "line", "at": 0.03, "stop": True, "cap_after": 0.0}]}]


def first_hit(sm, rems, v=0.5, dt=0.1):
    """rems 를 차례로 넣어 단계가 넘어간 그 남은 거리를 돌려줌"""
    sm.update(Obs(t=0.0))                     # arm
    k0 = sm.k
    for i, r in enumerate(rems):
        sm.update(Obs(t=0.1 + i * dt, line_rem=r, v=v))
        if sm.k != k0:
            return r
    return None


def rems_from(a, b, step=-0.01):
    n = int(round((b - a) / step)) + 1
    return [round(a + i * step, 4) for i in range(n)]


def test_zero_values_same_as_1209():
    sm = MissionSM([dict(m) for m in M_SLOW], {})
    assert first_hit(sm, rems_from(0.2, -0.1)) == 0.0


def test_bumper_for_entering_line():
    sm = MissionSM(M_SLOW, dict(bumper_ahead=0.076))
    assert first_hit(sm, rems_from(0.2, -0.1)) == 0.07           # 첫 0.01 간격 값 <= 0.076


def test_exit_line_stays_front_wheel():
    sm = MissionSM(M_SLOW, dict(bumper_ahead=0.076))
    first_hit(sm, rems_from(0.2, -0.1))                           # 들어오는 선 통과
    k0 = sm.k
    for i, r in enumerate(rems_from(0.2, -0.1)):
        sm.update(Obs(t=5 + i * 0.1, line_rem=r, v=0.3))
        if sm.k != k0:
            assert r == 0.0; break
    else:
        assert False


def test_prediction_off_by_default_and_on_when_set():
    sm = MissionSM(M_SLOW, dict(bumper_ahead=0.076, line_pred_s=0.0))
    assert first_hit(sm, rems_from(0.2, -0.1), v=0.5) == 0.07
    sm = MissionSM(M_SLOW, dict(bumper_ahead=0.076, line_pred_s=0.1))
    assert first_hit(sm, rems_from(0.2, -0.1), v=0.5) == 0.12     # 0.12 - 0.05 <= 0.076


def test_stop_roll_subtracts_speed():
    sm = MissionSM(M_STOP, dict(bumper_ahead=0.076, stop_roll_s=0.26))
    assert first_hit(sm, rems_from(0.3, -0.1), v=0.3) == 0.10     # 0.10 - 0.078 <= 0.03 (0.11 은 0.032), 범퍼 기준 안 씀
    sm = MissionSM(M_STOP, dict(bumper_ahead=0.076, stop_roll_s=0.0))
    assert first_hit(sm, rems_from(0.3, -0.1), v=0.3) == 0.03


def test_no_speed_means_no_roll():
    sm = MissionSM(M_STOP, dict(stop_roll_s=0.26))
    assert first_hit(sm, rems_from(0.3, -0.1), v=None) == 0.03


def test_near_alias_counts_only_close_crosswalk():
    cfg = dict(near={'road_crosswalk_near': ('road_crosswalk', 1.2)})
    sm = MissionSM(M_GATE, cfg)
    far = [('road_crosswalk', 0.9, 1.5, 0.0, 40.0)]
    for i in range(5):
        out = sm.update(Obs(t=i * 0.1, dets=far, det_frame=True))
    assert sm.k == 0 and not out.arm_line                         # 1.5 m 는 안 셈 -> 정지선 찾기 안 켜짐
    near = [('road_crosswalk', 0.9, 1.1, 0.0, 40.0)]
    for i in range(3):
        out = sm.update(Obs(t=1 + i * 0.1, dets=near, det_frame=True))
    assert sm.k == 1 and out.arm_line
