"""미션 상태머신 노드 (12-09). 계산은 sm_core.MissionSM (ROS 없음). 도균 12-09 정한 구조:
  이 노드가 게시판(/mission/state)에 '지금 미션·모드·속도 상한'을 올리고, 차선·회피·콘·주차 노드는 따름.
  그리고 이 노드가 모드에 맞는 명령 하나를 골라 속도 상한을 씌워 lane_to_drive 로 넘김 (명령 고르기).

명령 흐름 (race.launch.py)
  lane_follow -> /lane_follow_raw/*  ─┐
  avoid       -> /avoid/cmd/*         ├─ (이 노드: 모드에 맞는 것 하나 + 속도 상한) -> /lane_follow/* -> lane_to_drive -> drive
  cone        -> /cone/cmd/*          │
  park        -> /park/cmd/*         ─┘
  avoid·park 는 원래 /lane_follow/* 로 내던 것을 launch remap 으로 /avoid/cmd/*, /park/cmd/* 로 바꿈 (노드 코드 그대로).

입력
  /det/boxes [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n]  box_det_node (det_v8c 13 클래스)
  /stop_line/state [armed, fixed, 남은 거리, ...]                stop_line_node (PR #12)
  /odom                                                           lidar_odom (start_pose 로 도면 좌표로 바꿈)
  /lane_follow/debug (카메라·차선이 살아 있는지), /scan (LiDAR 가 살아 있는지)
  /avoid/state[0], /cone/state[6], /park/state[0], /fork/state[2]
출력
  /mission/state Float32MultiArray [미션 번호, 단계, 모드(0 차선 1 회피 2 콘 3 주차), 속도 상한(-1 없음), 센서 정지(1/0),
                                    놓친 미션 수, 위치 있음, x, y, 방향, 정지선 남은 거리, 다 끝남]
  /mission/event String (전환 이유 한 줄씩, 녹화해서 어디서 꼬였는지 봄)
  /stop_line/arm Bool, /lane_follow/route_side String
12-10 도균: 출발 신호. wait_go true 면 /mission/go (Bool, latched) true 를 받기 전엔 상태머신을 안 돌림 (미션 시간 안 셈),
  속도 0, /mission/state 미션 번호 -1 (대기). 조향은 차선 명령을 그대로 넘김. 받은 그 순간부터 미션 시작. 한 번 출발하면 끝까지.
  보내는 쪽 = ready_go 노드 (센서·노드 준비 확인 뒤 y).
12-10 도균: 서행 = 진입 속도 x v_slow_ratio. 진입 속도 = /lane_follow/debug [7] v_enc 직전 0.2 s 평균 (v_entry_win_s, 흰 선 순간 실측).
  그 안에 값이 없으면 가장 최근 값 (0.3 s 넘게 묵으면 안 씀), 0.1 m/s 미만이면 [8] v_set. 계산은 sm_core.entry_speed.
"""
import json
import re
import math
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, Float32MultiArray, String

from tt02_common.ros_vehicle import load_vehicle
from .sm_core import MissionSM, Obs, MODES, entry_speed, resolve

NAMES_V8C = ['slow_down', 'no_speed_limit', 'parking', 'fork_a', 'fork_b', 'light_stop', 'light_go', 'road_slow',
             'road_crosswalk', 'road_a', 'road_b', 'box', 'cone']
SRC = {'lane': '/lane_follow_raw', 'avoid': '/avoid/cmd', 'cone': '/cone/cmd', 'park': '/park/cmd'}


class MissionSMNode(Node):
    def __init__(self):
        super().__init__('mission_sm')
        P = self.declare_parameter
        for k, v in dict(fix_signal_stop=True, protect_signal_wait=True, speed_stamp_only=True,
                         rate_hz=10.0, use_pose=False, v_slow=0.30, start_pose=[0.0, 0.0, 0.0], cam_timeout_s=0.5, scan_timeout_s=0.5,
                         odom_timeout_s=0.5, det_timeout_s=1.0, src_timeout_s=0.3, route_side_pub=True,
                         conf_default=0.5, conf_names=[''], conf_values=[0.5], floor_after_m=0.5, floor_gone_s=0.5, route_hold_m=0.0,
                         cone_start_x=1.2, cone_start_y=0.6, cone_start_n=2, skip_min_s=3.0, skip_frames=3, streak_gap_s=3.0,
                         sign_h_names=[''], sign_h_values=[0.0], sign_d_names=[''], sign_d_values=[0.0], light_front_age_s=0.3,
                         decel=0.6, v_creep=0.12, stop_at=0.03, start_mission='', missions_json='[]',
                         wait_go=False, v_slow_ratio=0.0, v_slow_min=0.20, v_entry_win_s=0.2, v_entry_stale_s=0.3, pre_slow_s=0.0, pre_slow_frac=1.0,
                         v_slow_split=0.0, v_slow_hi=0.40, v_slow_lo=0.30, v_slow_zone9=-1.0,   # 12-12 서행 두 값 / 9번 고정 (0 이하 = 끔)
                         # 12-10 흰 가로선 판정 (기본값 0 / 빈 목록 = 12-09 판정 그대로). 값은 mission.yaml
                         bumper_ahead=0.0, line_pred_s=0.0, stop_roll_s=0.0, v_enc_age_s=0.3,
                         near_names=[''], near_base=[''], near_x=[0.0],
                         sign_vote_classes=[''], sign_vote_gate_m=0.5, sign_vote_gap_s=1.0, sign_vote_vmax=1.2).items():   # 12-14 표지판 한 장 투표 (빈 목록 = 끔)
            P(k, v)
        g = self.g
        refs = dict(v_slow=float(g('v_slow')), stop_at=float(g('stop_at')))
        if float(g('v_slow_ratio')) > 0.0 or float(g('v_slow_split')) > 0.0:
            del refs['v_slow']        # 'v_slow' 글자를 남겨 두면 sm_core 가 그 순간 진입 속도로 정함
        # 12-12 도균: 서행(9) 은 50 % 규칙 없음 -> v_slow_zone9 > 0 이면 그 값 고정, 아니면 'v_slow' 와 같게
        refs['v_slow9'] = float(g('v_slow_zone9')) if float(g('v_slow_zone9')) > 0.0 else refs.get('v_slow', 'v_slow')
        missions = resolve(json.loads(g('missions_json')), refs)
        if not missions:
            raise RuntimeError('mission.yaml missions_json 이 비었음')
        conf = {'_default': float(g('conf_default'))}
        conf.update({n: float(v) for n, v in zip(g('conf_names'), g('conf_values')) if n})
        cfg = dict(fix_signal_stop=g('fix_signal_stop'), protect_signal_wait=g('protect_signal_wait'),
                   conf=conf, max_x={'cone': g('cone_start_x')}, max_y={'cone': g('cone_start_y')},
                   min_n={'cone': int(g('cone_start_n'))}, skip_min_s=g('skip_min_s'), skip_frames=int(g('skip_frames')), streak_gap_s=g('streak_gap_s'),
                   decel=g('decel'), v_creep=g('v_creep'), floor_gone_s=g('floor_gone_s'), floor_after_m=g('floor_after_m'), route_hold_m=float(g('route_hold_m')),
                   v_slow=float(g('v_slow')), v_slow_ratio=float(g('v_slow_ratio')), v_slow_min=float(g('v_slow_min')), pre_slow_s=float(g('pre_slow_s')), pre_slow_frac=float(g('pre_slow_frac')),
                   v_slow_split=float(g('v_slow_split')), v_slow_hi=float(g('v_slow_hi')), v_slow_lo=float(g('v_slow_lo')),
                   bumper_ahead=float(g('bumper_ahead')), line_pred_s=float(g('line_pred_s')), stop_roll_s=float(g('stop_roll_s')),
                   near={a: (b, float(x)) for a, b, x in zip(g('near_names'), g('near_base'), g('near_x')) if a and b},
                   sign_vote_classes=tuple(n for n in g('sign_vote_classes') if n), sign_vote_gate_m=float(g('sign_vote_gate_m')),
                   sign_vote_gap_s=float(g('sign_vote_gap_s')), sign_vote_vmax=float(g('sign_vote_vmax')))
        # 표지판 거리: box_det X 는 상자 아래를 바닥으로 보고 투영 -> 표지판 판 높이(sign_h)로 고침 (song4 park_lane.sign_dist 와 같음)
        self.veh = load_vehicle(self)
        self.sign_h = {n: float(v) for n, v in zip(g('sign_h_names'), g('sign_h_values')) if n}
        cfg['max_x'].update({n: float(v) for n, v in zip(g('sign_d_names'), g('sign_d_values')) if n})
        start = self.resolve_start(str(g('start_mission')).strip(), missions)
        self.sm = MissionSM(missions, cfg, start=start)
        self.light_front = (0, -1e9)
        self.last_green_used = self.light_front[1]
        self.out = None
        t0 = -1e9
        self.t_cam = self.t_scan = self.t_odom = self.t_det = t0
        self.dets = []; self.det_new = False
        self.odom = None; self.odom_prev = None; self.travel = 0.0
        self.line_rem = None; self.prev_arm = False
        self.v_enc = None; self.t_venc = t0          # 12-10 엔코더 속도 (/lane_to_drive/state[3])
        self.avoid_mode = 0; self.cone_done = False; self.park_state = 0; self.fork_choice = 0; self.fork_done = False
        self.cmd = {m: {'v': 0.0, 't': t0} for m in SRC}
        self.vq = deque()            # (t, v_enc, v_set) /lane_follow/debug
        self.go = not bool(g('wait_go'))
        self.t_wait_log = -1e9
        sd = qos_profile_sensor_data
        self.create_subscription(Float32MultiArray, '/det/boxes', self.on_det, 10)
        self.create_subscription(Float32MultiArray, '/stop_line/state', self.on_line, 10)
        self.create_subscription(Float32MultiArray, '/lane_to_drive/state', self.on_l2d, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(Float32MultiArray, '/lane_follow/debug', self.on_cam, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, sd)
        self.create_subscription(Float32MultiArray, '/avoid/state', lambda m: setattr(self, 'avoid_mode', int(m.data[0]) if m.data else 0), 10)
        self.create_subscription(Float32MultiArray, '/cone/state', lambda m: setattr(self, 'cone_done', len(m.data) > 6 and m.data[6] > 0.5), 10)
        self.create_subscription(Float32MultiArray, '/park/state', lambda m: setattr(self, 'park_state', int(m.data[0]) if m.data else 0), 10)
        self.create_subscription(Float32MultiArray, '/fork/state', self.on_fork, 10)
        self.create_subscription(Float32MultiArray, '/light/front', lambda m: setattr(self, 'light_front', (int(m.data[0]) if m.data else 0, self.now())), 10)
        for mode, ns in SRC.items():
            self.create_subscription(Float32, ns + '/speed_mps', lambda m, mo=mode: self.on_v(mo, m), 10)
            self.create_subscription(Float32, ns + '/steer_rad', lambda m, mo=mode: self.on_d(mo, m), 10)
        self.pub_d = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pub_v = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.pub_st = self.create_publisher(Float32MultiArray, '/mission/state', 10)
        self.pub_ev = self.create_publisher(String, '/mission/event', 20)
        # 12-09: 마지막 값을 기억해서 늦게 뜬 노드(stop_line, lane_points)도 받음 (184744: 신호가 노드보다 0.4 s 먼저 나가 서행 선 감지가 꺼진 채였음)
        self.pub_arm = self.create_publisher(Bool, '/stop_line/arm', QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub_side = self.create_publisher(String, '/lane_follow/route_side', 5)
        self.create_subscription(Bool, '/mission/go', self.on_go,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(1.0 / float(g('rate_hz')), self.tick)
        self.get_logger().info(f"mission_sm 시작: 미션 {len(missions)}개 ({' -> '.join(m['name'] for m in missions)}), "
                               f"서행 {'%g x 진입 속도 (하한 %g)' % (g('v_slow_ratio'), g('v_slow_min')) if g('v_slow_ratio') > 0 else '%g m/s' % g('v_slow')}, "
                               f"출발 자세 {list(g('start_pose'))}, "
                               f"흰 선: 범퍼 +{cfg['bumper_ahead']:.3f} m, 미리 감속 {cfg['pre_slow_s']:.2f} s (몫 {cfg['pre_slow_frac']:.2f}), 예측 {cfg['line_pred_s']:.2f} s, 굴러감 {cfg['stop_roll_s']:.2f} s, 가까운 이름 {cfg['near']}, " + ('출발 신호(/mission/go) 기다림' if not self.go else '바로 시작'))

    @staticmethod
    def resolve_start(key, missions):
        # key: 비면 처음부터. 숫자 = 도면 미션 번호 (이름 괄호 안: 감속구간(2), 회피+갈림길(6,7) ...). 글자 = 이름 일부.
        if not key:
            return 0
        for i, m in enumerate(missions):
            nm = m['name']
            if key.isdigit() and key in re.findall(r'\d+', nm[nm.find('('):] if '(' in nm else ''):
                return i
            if not key.isdigit() and key in nm:
                return i
        raise RuntimeError(f"start_mission '{key}' 에 맞는 미션이 없음: {[m['name'] for m in missions]}")

    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------- 입력 ----------
    def on_det(self, m):
        d = list(m.data)
        if len(d) < 2:
            return
        n = int(d[1]); out = []
        for i in range(n):
            c = d[2 + 8 * i: 10 + 8 * i]
            if len(c) < 8:
                break
            k = int(c[0])
            if 0 <= k < len(NAMES_V8C):
                nm = NAMES_V8C[k]; X, Y = float(c[2]), float(c[3])
                sh = self.sign_h.get(nm, 0.0)
                if sh > 0.0 and sh < self.veh.cam_h:
                    f = (self.veh.cam_h - sh) / self.veh.cam_h; X = self.veh.cam_x + (X - self.veh.cam_x) * f; Y *= f
                out.append((nm, float(c[1]), X, Y, float(c[7] - c[5])))
        # 신호등 앞면 색 (light_node): 초록이면 'light_front_go' 한 프레임 (도균 12-09 옆면 불 무시)
        col, tl = self.light_front
        if not self.g('fix_signal_stop') and col == 3 and self.now() - tl <= self.g('light_front_age_s'):
            out.append(('light_front_go', 1.0, 0.0, 0.0, 999.0))
        self.dets = out; self.det_new = True; self.t_det = self.now()

    def on_line(self, m):
        d = m.data
        self.line_rem = float(d[2]) if len(d) > 2 and d[0] > 0.5 and d[1] > 0.5 and math.isfinite(d[2]) else None

    def on_l2d(self, m):
        if len(m.data) > 3 and math.isfinite(m.data[3]):
            self.v_enc = float(m.data[3]); self.t_venc = self.now()

    def on_odom(self, m):
        q = m.pose.pose.orientation
        x, y, a = m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)
        if self.odom_prev is not None:
            self.travel += math.hypot(x - self.odom_prev[0], y - self.odom_prev[1])
        self.odom_prev = (x, y); self.odom = (x, y, a); self.t_odom = self.now()

    def on_cam(self, m):
        self.t_cam = t = self.now()
        d = m.data
        if len(d) > 8:
            self.vq.append((t, float(d[7]), float(d[8])))
        while len(self.vq) > 1 and t - self.vq[0][0] > 1.0:     # 1 s 만 들고 있음 (가장 최근 값은 늘 남김)
            self.vq.popleft()

    def v_entry(self):
        """서행 상한 기준 -> (값, 'enc' | 'v_set') / (None, ''). sm_core.entry_speed"""
        return entry_speed(list(self.vq), self.now(), float(self.g('v_entry_win_s')), float(self.g('v_entry_stale_s')))

    def on_go(self, m):
        if self.go or not m.data:
            return                   # 한 번 출발하면 끝까지 (false 무시)
        self.go = True
        t = self.now()
        msg = '출발 신호 받음: 미션 시간 시작'
        self.get_logger().info(msg); self.pub_ev.publish(String(data=f'{t:.2f} {msg}'))
        self.tick(t)                 # 이 순간부터 첫 미션 시간을 셈

    def on_scan(self, m):
        self.t_scan = self.now()

    def map_pose(self, t):
        if not self.g('use_pose') or self.odom is None or t - self.t_odom > self.g('odom_timeout_s'):
            return None
        x0, y0, a0 = self.g('start_pose'); x, y, a = self.odom
        c, s = math.cos(a0), math.sin(a0)
        return (x0 + c * x - s * y, y0 + s * x + c * y, a0 + a)

    # ---------- 명령 고르기 ----------
    def cap_v(self, v, t):
        o = self.out
        if o is None:
            return 0.0
        if t - self.cmd[o.mode]['t'] > self.g('src_timeout_s'):
            return 0.0
        if o.v_cap is not None and v > o.v_cap:
            return float(max(0.0, o.v_cap))
        return float(v)

    def on_v(self, mode, m):
        self.cmd[mode]['v'] = float(m.data); self.cmd[mode]['t'] = self.now()

    def on_d(self, mode, m):
        """고른 모드의 조향이 올 때마다 속도(상한 적용) -> 조향 순서로 냄 (lane_to_drive 는 조향을 받을 때 움직임)"""
        if not self.go:              # 출발 전: 차선 조향만 넘기고 속도 0
            if mode == 'lane':
                self.pub_v.publish(Float32(data=0.0)); self.pub_d.publish(m)
            return
        if self.out is None or mode != self.out.mode:
            return
        t = self.now()
        if not self.g('speed_stamp_only'):
            self.cmd[mode]['t'] = t
        self.pub_v.publish(Float32(data=self.cap_v(self.cmd[mode]['v'], t)))
        self.pub_d.publish(m)

    def on_fork(self, m):
        d = m.data
        locked = len(d) > 1 and d[1] > 0.5
        done = len(d) > 7 and d[7] > 0.5
        self.fork_choice = int(round(d[2])) if (locked and not done and len(d) > 2) else 0
        self.fork_done = done

    # ---------- 주기 ----------
    def tick(self, t=None):
        t = self.now() if t is None else t
        g = self.g
        if not self.go:
            self.wait_tick(t); return
        ve, vsrc = self.v_entry()
        dets = list(self.dets) if self.det_new else []
        col, tl = self.light_front
        # 마지막 색을 여러 검출에서 재사용하지 않고 미션 진입 전의 색도 배제한다.
        if (g('fix_signal_stop') and self.det_new and col == 3 and self.sm.t_mis is not None and tl >= self.sm.t_mis
                and tl > self.last_green_used and 0.0 <= t - tl <= g('light_front_age_s')):
            self.last_green_used = tl
            dets.append(('light_front_go', 1.0, 0.0, 0.0, 999.0))
        o = Obs(t=t, dets=dets, det_frame=self.det_new, line_rem=self.line_rem,
                pose=self.map_pose(t), travel=self.travel,
                cam_ok=t - self.t_cam <= g('cam_timeout_s'), scan_ok=t - self.t_scan <= g('scan_timeout_s'),
                avoid_mode=self.avoid_mode, cone_done=self.cone_done, park_state=self.park_state,
                fork_choice=self.fork_choice, fork_done=self.fork_done, v_entry=ve, v_entry_src=vsrc,
                v=self.v_enc if t - self.t_venc <= g('v_enc_age_s') else None)
        self.det_new = False
        prev = self.out
        self.out = out = self.sm.update(o)
        for e in out.events:
            self.get_logger().info(e); self.pub_ev.publish(String(data=f'{t:.2f} {e}'))
        if out.sensor_stop and (prev is None or not prev.sensor_stop):
            self.get_logger().error(f"센서 끊김 (카메라 {'정상' if o.cam_ok else '끊김'}, LiDAR {'정상' if o.scan_ok else '끊김'}) -> 정지")
        if out.arm_line != self.prev_arm or out.line_reset:
            self.pub_arm.publish(Bool(data=bool(out.arm_line)))
            if out.line_reset:
                self.line_rem = None
        self.prev_arm = out.arm_line
        if g('route_side_pub'):
            self.pub_side.publish(String(data=out.route_side))
        if out.sensor_stop or out.v_cap == 0.0:
            self.pub_v.publish(Float32(data=0.0))     # 명령이 안 와도 멈추게
        p = o.pose or (float('nan'),) * 3
        self.pub_st.publish(Float32MultiArray(data=[float(v) for v in (
            out.mission, out.step, MODES.get(out.mode, 0), -1.0 if out.v_cap is None else out.v_cap, out.sensor_stop,
            len(self.sm.missed), o.pose is not None, *p, float('nan') if self.line_rem is None else self.line_rem,
            self.sm.done_all, out.floor_passed)]))   # [12] 12-10 바닥 글자 지남 (avoid_node floor_release)

    def wait_tick(self, t):
        """출발 신호 전: 상태머신 안 돌림. 속도 0, 미션 -1 (대기), 모드 0 (차선)"""
        g = self.g
        self.det_new = False
        cam_ok = t - self.t_cam <= g('cam_timeout_s'); scan_ok = t - self.t_scan <= g('scan_timeout_s')
        self.pub_v.publish(Float32(data=0.0))
        if self.prev_arm:
            self.pub_arm.publish(Bool(data=False)); self.prev_arm = False
        if g('route_side_pub'):
            self.pub_side.publish(String(data=''))
        if t - self.t_wait_log > 10.0:
            self.t_wait_log = t
            self.get_logger().info('출발 신호 기다림 (/mission/go). 속도 0')
        p = self.map_pose(t) or (float('nan'),) * 3
        self.pub_st.publish(Float32MultiArray(data=[float(v) for v in (
            -1, 0, 0, 0.0, not (cam_ok and scan_ok), 0, not math.isnan(p[0]), *p, float('nan'), 0)]))


def main():
    rclpy.init()
    n = MissionSMNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            n.pub_v.publish(Float32(data=0.0))
        except Exception:
            pass
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
