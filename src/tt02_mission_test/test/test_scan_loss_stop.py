"""12-04 LiDAR 끊김 정지 시험 (ROS 없이 pytest).

1) lidar_odom_core: 빈 스캔·1~5점 스캔에서 죽지 않고, 기준 스캔(키프레임)을 바꾸지 않음.
2) mission_base -> lane_to_drive 를 가짜 ROS(시계 직접 돌림) 위에서 같이 돌려,
   '스캔만 끊기' / '빈 스캔 1장' / '빈 스캔 계속' 때 drive_auto 스로틀이 중립(1560 µs)이 되는 시각을 잼.
   lane 30 Hz, LiDAR 10 Hz, 미션 제어 20 Hz, 엔코더 50 Hz. drive_node(50 Hz 루프)는 여기 없음 -> 실제는 최대 +0.02 s.
"""
import math
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in ('..', '../../tt02_common', '../../tt02_lane_follow'):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, p)))

from tt02_common.vehicle import load_yaml                     # noqa: E402

VEH = load_yaml(os.path.join(HERE, '..', '..', 'tt02_bringup', 'config', 'vehicle.yaml'))


# ---------------- 가짜 ROS ----------------
class Clock:
    t = 0.0


class _Now:
    def __init__(self, t):
        self.nanoseconds = int(round(t * 1e9))

    def to_msg(self):
        return self.nanoseconds


class Bus:
    subs = {}
    timers = []

    @classmethod
    def reset(cls):
        cls.subs = {}; cls.timers = []


class _Param:
    def __init__(self, v):
        self.value = v


class _Log:
    def __getattr__(self, _):
        return lambda *a, **k: None


class FakeNode:
    def __init__(self, name):
        self._p = {}

    def declare_parameter(self, n, v=None):
        self._p.setdefault(n, v); return _Param(self._p[n])

    def get_parameter(self, n):
        return _Param(self._p[n])

    def has_parameter(self, n):
        return n in self._p

    def create_publisher(self, typ, topic, q):
        pub = types.SimpleNamespace(publish=lambda m, t=topic: [cb(m) for cb in list(Bus.subs.get(t, []))])
        return pub

    def create_subscription(self, typ, topic, cb, q):
        Bus.subs.setdefault(topic, []).append(cb)

    def create_timer(self, dt, cb):
        Bus.timers.append([dt, Clock.t + dt, cb])

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: _Now(Clock.t))

    def get_logger(self):
        return _Log()


class Msg:
    def __init__(self, data=None, **kw):
        self.data = data
        self.__dict__.update(kw)


def _install_fake_ros():
    m = {}
    m['rclpy'] = types.ModuleType('rclpy')
    m['rclpy.node'] = types.ModuleType('rclpy.node'); m['rclpy.node'].Node = FakeNode
    m['rclpy.qos'] = types.ModuleType('rclpy.qos'); m['rclpy.qos'].qos_profile_sensor_data = None
    m['rclpy.executors'] = types.ModuleType('rclpy.executors')
    for pkg, names in (('std_msgs.msg', ('Float32', 'Float32MultiArray')), ('nav_msgs.msg', ('Odometry',)),
                       ('sensor_msgs.msg', ('LaserScan',))):
        mod = types.ModuleType(pkg)
        for n in names:
            setattr(mod, n, Msg)
        m[pkg] = mod

    class Ack:
        def __init__(self):
            self.header = types.SimpleNamespace(stamp=None)
            self.drive = types.SimpleNamespace(steering_angle=0.0, speed=0.0, acceleration=0.0)
    m['ackermann_msgs.msg'] = types.ModuleType('ackermann_msgs.msg'); m['ackermann_msgs.msg'].AckermannDriveStamped = Ack
    rv = types.ModuleType('tt02_common.ros_vehicle'); rv.load_vehicle = lambda node: VEH
    m['tt02_common.ros_vehicle'] = rv
    for k in ('std_msgs', 'nav_msgs', 'sensor_msgs', 'ackermann_msgs'):
        m[k] = types.ModuleType(k)
    sys.modules.update(m)


_install_fake_ros()
from tt02_mission_test.lidar_odom_core import LidarOdom, DEFAULT_CFG as LO_CFG   # noqa: E402
from tt02_mission_test.mission_base import MissionNode                              # noqa: E402
from tt02_lane_follow.lane_to_drive_node import LaneToDrive                         # noqa: E402


# ---------------- 1) lidar_odom_core ----------------
def _room(n=400, seed=0):
    """2 x 4 m 사각 벽 (차 기준) 점"""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * math.pi, n)
    t = np.minimum(np.abs(1.0 / np.where(np.cos(a) == 0, 1e-9, np.cos(a))) * 2.0,
                   np.abs(1.0 / np.where(np.sin(a) == 0, 1e-9, np.sin(a))) * 1.0)
    return np.c_[t * np.cos(a), t * np.sin(a)]


@pytest.mark.parametrize('npts', [0, 1, 3, 5, 29])
def test_core_few_points_keeps_keyframe(npts):
    lo = LidarOdom(dict(LO_CFG), VEH)
    lo.on_scan(_room())
    kf0, kfp0 = lo.kf, lo.kf_pose.copy()
    lo.predict(0.05, 0.0)
    P = _room()[:npts]
    info = lo.on_scan(P)                     # 12-04 전에는 여기서 IndexError (normals k=6) -> 노드 종료
    assert info['scan_ok'] == 0 and info['icp_ok'] == 0
    assert lo.kf is kf0 and np.allclose(lo.kf_pose, kfp0)
    assert lo.pose[0] == pytest.approx(0.05)  # 위치는 엔코더 예측만으로 이어 감
    assert lo.on_scan(_room())['scan_ok'] == 1   # 다음 정상 스캔은 평소대로


def test_core_first_scan_empty_then_normal():
    lo = LidarOdom(dict(LO_CFG), VEH)
    lo.on_scan(np.zeros((0, 2)))
    assert lo.kf is None
    lo.on_scan(_room())
    assert lo.kf is not None


# ---------------- 2) mission_base -> lane_to_drive ----------------
class Mission(MissionNode):
    """회피 노드 흉내: mode 0 = 차선 통과(FOLLOW), 1 = 미션이 조향(AVOID)"""
    def __init__(self, mode):
        super().__init__('m', 3.5)
        self._p['enable'] = True
        self.mode = mode
        self.create_timer(1 / 20.0, self.ctrl)

    def driving_lane(self):
        return self.mode == 0

    def ctrl(self):
        if self.mode == 1:
            self.send(0.0, 0.4)


def _scan(n_valid):
    r = np.full(560, np.inf)
    r[:n_valid] = 1.5
    return Msg(ranges=list(r), range_min=0.05, range_max=12.0, angle_min=-math.pi,
               angle_increment=2 * math.pi / 560, header=None)


def run(mode, scan_fn, t_end=3.0):
    """scan_fn(k) -> None(안 보냄) 또는 유효 점 수. 반환: drive_auto 기록 [(t, µs)]"""
    Bus.reset(); Clock.t = 0.0
    MissionNode.__init__.__globals__  # noqa (import 확인)
    m = Mission(mode)
    ltd = LaneToDrive()
    for k, v in dict(neutral_us=1560.0, us_start=1640.0).items():
        ltd._p[k] = v
    out = []
    Bus.subs.setdefault('drive_auto', []).append(
        lambda msg: out.append((Clock.t, msg.drive.acceleration if msg.drive.speed > 0 else 1560.0)))
    counts = 0.0
    ev = [(0.0, 'enc', 0.02), (0.0, 'lane', 1 / 30.0), (0.0, 'scan', 0.1), (0.0, 'odom', 0.1)]
    k_scan = 0
    dt = 0.001
    while Clock.t < t_end:
        Clock.t = round(Clock.t + dt, 6)
        for tm in Bus.timers:
            if Clock.t + 1e-9 >= tm[1]:
                tm[1] += tm[0]; tm[2]()
        for i, (tn, kind, per) in enumerate(ev):
            if Clock.t + 1e-9 < tn:
                continue
            ev[i] = (tn + per, kind, per)
            if kind == 'enc':
                v = 0.4 if ltd.us_out > 1600 else 0.0
                counts += v * per / VEH.enc_m_per_count
                [cb(Msg(data=[0.0, 0.0, counts])) for cb in Bus.subs['/encoder/hz']]
            elif kind == 'lane':                       # lane_follow: 속도 먼저, 조향 나중 (실제 순서와 같음)
                [cb(Msg(data=0.4)) for cb in Bus.subs['/lane_follow_raw/speed_mps']]
                [cb(Msg(data=0.0)) for cb in Bus.subs['/lane_follow_raw/steer_rad']]
            elif kind == 'odom':                       # lidar_odom 은 스캔이 끊겨도 엔코더로 계속 냄 (문제 상황 그대로)
                o = Msg(pose=types.SimpleNamespace(pose=types.SimpleNamespace(
                    position=types.SimpleNamespace(x=0.0, y=0.0), orientation=types.SimpleNamespace(z=0.0, w=1.0))))
                [cb(o) for cb in Bus.subs['/odom']]
            elif kind == 'scan':
                n = scan_fn(k_scan); k_scan += 1
                if n is not None:
                    [cb(_scan(n)) for cb in Bus.subs['/scan']]
    return out


T_CUT = 1.5     # 이 시각부터 이상


def _first_neutral_after(out, t0):
    for t, us in out:
        if t >= t0 and us <= 1560.0:
            return t
    return None


def _moving_before(out, t0):
    return any(us > 1560.0 for t, us in out if t0 - 0.5 <= t < t0)


@pytest.mark.parametrize('mode', [0, 1])
def test_scan_stops(mode):
    out = run(mode, lambda k: 560 if k * 0.1 < T_CUT - 1e-9 else None)
    assert _moving_before(out, T_CUT)
    tn = _first_neutral_after(out, T_CUT)
    last_scan = max(k * 0.1 for k in range(30) if k * 0.1 < T_CUT - 1e-9)
    print(f'\n[mode {mode}] 스캔만 끊김: 마지막 정상 스캔 {last_scan:.2f} s -> 중립 {tn:.3f} s (+{tn - last_scan:.3f} s)')
    assert tn is not None and tn - last_scan <= 0.3 + 1 / 20.0 + 1e-6
    assert all(us <= 1560.0 for t, us in out if t >= tn)


@pytest.mark.parametrize('mode', [0, 1])
def test_one_empty_scan_keeps_driving(mode):
    k_bad = int(round(T_CUT / 0.1))
    out = run(mode, lambda k: 0 if k == k_bad else 560)
    print(f'\n[mode {mode}] 빈 스캔 1장 ({T_CUT:.1f} s): 중립 = {_first_neutral_after(out, T_CUT)}')
    assert _first_neutral_after(out, 0.5) is None     # 1장(0.1 s)은 허용 범위 안: 멈추지 않음


@pytest.mark.parametrize('mode', [0, 1])
def test_empty_scans_continue(mode):
    out = run(mode, lambda k: 560 if k * 0.1 < T_CUT - 1e-9 else 3)   # 3점짜리 스캔이 계속 옴
    last_scan = max(k * 0.1 for k in range(30) if k * 0.1 < T_CUT - 1e-9)
    tn = _first_neutral_after(out, T_CUT)
    print(f'\n[mode {mode}] 3점 스캔 계속: 마지막 정상 {last_scan:.2f} s -> 중립 {tn:.3f} s (+{tn - last_scan:.3f} s)')
    assert tn is not None and tn - last_scan <= 0.3 + 1 / 20.0 + 1e-6
