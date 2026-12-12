"""장애물 회피 시험 노드 (E안 격자 동적계획, 길 없으면 진행). 2026-12-01 첫 실차 시험용 최소 형태.

평소(FOLLOW): 차선 추종(lane_follow) 출력을 그대로 넘김.
  lane_follow의 /lane_follow/steer_rad·speed_mps 는 launch에서 /lane_follow_raw/... 로 바꿔 받고,
  이 노드가 /lane_follow/steer_rad·speed_mps 로 내서 기존 lane_to_drive -> cmd_mux -> drive 로 감 (기존 노드 수정 없음).
회피(AVOID): 내 차선 앞 trigger_x 안에 LiDAR 점이 trigger_min_pts 개 이상, trigger_scans 번 연속이면 시작.
  그 순간 차로 기준 좌표(s 앞, d 왼쪽, 가운데 차선 d=0)를 잡고 (12-04 A+B: 방향은 LiDAR 벽, 카메라와 agree_deg 넘게 다르면 시작 보류 -> lane_heading.py), lidar_odom 의 /odom 으로 위치를 이어 감 (12-04: 엔코더 적분 사본 없앰).
  차선이 보이면 차로 기준 옆 위치·방향을 조금씩 고침 (차선 한 칸 차이는 가까운 쪽으로 맞춤).
  LiDAR 점을 격자에 기억하고 plan_hz 로 E 경로를 다시 계획, ctrl_hz 로 pure pursuit.
  길이 없으면 충돌을 벌점으로 바꿔 다시 계획(진행), 그래도 없으면 직전 경로 유지.
  복귀 완료 지점(goal)을 지나 가운데로 돌아오면 FOLLOW로. max_avoid_len 넘으면 무조건 FOLLOW.
출력
  /lane_follow/steer_rad, /lane_follow/speed_mps  (lane_to_drive 입력)
  /avoid/state  Float32MultiArray [모드(0 평소/1 회피), s, d, 방향, goal, 계획 ms, 벌점경로 횟수, 직전유지 횟수,
                                    조향 rad, 속도, 기억 칸 수, e0, psi0, 차선 보정 횟수]
  /avoid/path   nav_msgs/Path (frame avoid, x=s, y=d) 녹화·확인용
12-08 갈림길 (fork_goal: true 일 때, fork_node 의 /fork/state 를 받음)
  - 상자 구간 바로 뒤가 갈림길 섬(가운데 차선 끝)이라, 회피가 끝나는 차선(goal_d)을 표지판 결정으로 바꿈:
    A = 왼쪽 차선 (+lane_w), B = 오른쪽 차선 (-lane_w). 확정(fork_node lock) 전에는 goal_d 값(가운데) 그대로.
  - 회피가 이미 끝나 차가 가운데 차선에 있는데 결정이 나오면, 장애물 없는 '차선 옮기기' 회피를 한 번 시작
    (같은 계획기·같은 /odom 좌표, 목표 거리 fork_shift_len). 시작 방향은 회피 시작과 같은 방식.
  - 지금 차선(lane_d_now): 회피가 끝날 때 d 를 차선 칸(lane_w 배수)으로 맞춰 기억. 갈림길 끝(/fork/state 끝=1)이면 entry_lane_d 로 되돌림.
"""
import math
import time
import numpy as np
import rclpy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32MultiArray

from tt02_common.geom import to_frame
from .avoid_core import AvoidPlanner, DEFAULT_CFG
from . import lane_heading as LH
from . import trigger_core as TC
from . import pole_pick as PP
from .mission_base import MissionNode


class AvoidNode(MissionNode):
    def __init__(self):
        super().__init__('avoid', scan_max_range=3.5)
        for k, v in DEFAULT_CFG.items():
            self.declare_parameter(k, v)
        P = self.declare_parameter
        P('v_avoid', 0.25)                 # 회피 중 목표 속도 [m/s] (12-03 도균 0.35 -> 0.25)
        # 12-08 도균: 회피 가변 속도 (시작 순간 상자 거리·차 방향으로 회피 속도를 정함). fixed = 위 v_avoid 그대로
        P('v_avoid_min', 0.0)              # 12-12 도균: 회피 중 길 곡률로 줄인 속도의 하한 [m/s] (0 = 예전, 하한 없음). 길 없음(속도 0)은 그대로
        P('v_avoid_mode', 'fixed')         # fixed | var
        P('v_var_fast', 0.5)               # 여유 있을 때 회피 속도 [m/s] (상자 회피 최대 속도 분석: 0.5, 범위 0.45~0.6)
        P('v_var_slow', 0.25)              # 여유 없을 때 [m/s] (12-07 까지 고정값)
        P('v_var_dist_lo', 1.2)            # 상자 거리 이하면 느리게 [m] (반대쪽만 열렸을 때 0.25 m/s 에 1.17 m 필요)
        P('v_var_dist_hi', 1.4)            # 상자 거리 이상이면 빠르게 [m] (0.5 m/s 에 1.31 m 필요 + 여유). 사이는 선형
        P('v_var_head_lo', 10.0)           # 차선 대비 차 방향 이하면 빠르게 [deg] (12-07 빠른 회차는 거의 곧게 들어와 통과)
        P('v_var_head_hi', 20.0)           # 이상이면 느리게 [deg] (코너 출구 시작 17~29° 에서 부딪힘). 사이는 선형
        P('v_var_yolo_bias', 0.25)         # YOLO 바닥 투영 거리가 실제보다 먼 양 [m] (12-07 재생 중앙 +0.16~0.34)
        P('trigger_x', 1.9)                # 뒷축 앞 이 거리 안 [m] (앞범퍼 앞 약 1.58 m)
        P('trigger_x_min', 0.35)
        P('corridor_half', 0.22)           # 내 차선 가운데에서 좌우 이 안 [m] (상자 반 0.15 + 여유)
        P('trigger_min_pts', 4)
        P('trigger_scans', 2)
        # 12-08 도균: 시작 조건 = YOLO 상자 검출 + 차선 따라 휘는 띠 (trigger_core.py 설명). 예전으로: trigger_mode lidar, trigger_band straight
        P('trigger_mode', 'yolo')          # lidar / yolo / yolo_lidar
        P('trigger_band', 'lane')          # LiDAR 띠: lane / straight
        for k in ('yolo_class', 'yolo_conf', 'yolo_dist', 'yolo_half', 'yolo_min_x', 'yolo_n', 'yolo_max_gap_s', 'yolo_arm_s', 'yolo_fresh_s'):
            P(k, TC.DEFAULT_CFG[k])
        P('det_topic', '/det/boxes')
        P('det_timeout_s', 1.0)            # YOLO 모드인데 검출 노드 출력이 이만큼 안 오면 경고 (회피 시작 못 함)
        P('entry_lane_d', 0.0)             # 회피 시작 때 차가 있는 차선 (0 = 가운데) [가정: 가운데로 진입]
        P('track_margin', 0.03)            # 바깥 노란 선 밖 이만큼 넘은 점은 버림 (벽·사람)
        P('zone_len', 4.8)                 # 회피 시작점에서 이 앞까지만 장애물로 기억 (구간 뒤 코너 벽이 차로 안에 찍히는 것 막기)
        P('lane_fix', False); P('lane_fix_gain_d', 0.2); P('lane_fix_gain_th', 0.2)
        P('cam_heading_with_lidar', False)  # 12-03 도균: 카메라 차선 방향(psi0)으로 방향을 고치지 않음(시작 방향 포함). true = 예전처럼
        P('psi_gate_deg', 10.0)            # 12-03 B: 차선 방향 값(psi0)이 이 각도를 넘으면 회피 시작·방향 보정에 안 씀. 0 = 끔
        P('lane_fix_gate', 0.12)
        # 12-04 도균 A+B: 회피 좌표 방향 = LiDAR 벽 방향, 카메라 psi0(부호 바로잡음)와 agree_deg 넘게 다르면 시작 보류
        P('start_heading', 'wall_cam')     # wall_cam = A+B / car = 12-03까지 방식(시작 순간 차 방향)
        P('heading_disagree', 'warn')      # 12-04 도균: warn = 벽 방향으로 바로 시작, 카메라 차이는 로그만 / hold = 회피 시작 미룸
        P('heading_hold_max_s', 0.3)       # 보류가 이보다 길면 벽 > 카메라 > 차 방향 순으로 시작 (상자에 그대로 다가가는 것 막기)
        for k, v in LH.DEFAULT_CFG.items():
            P('heading_' + k, v)
        P('plan_hz', 10.0); P('ctrl_hz', 20.0)
        P('max_avoid_len', 7.0)
        P('floor_release', False)          # 12-10 도균: 바닥 A/B 글자 지나고 floor_after_m(mission.yaml) 가면 회피 끝 (OR 기존 조건). false = 예전
        P('sign_release', False)           # 12-11 도균: 갈림 표지판(fork_a/b)과 바닥 글자(road_a/b)가 한 장면에 같이 보인 뒤, 표지판이 sign_gone_s 넘게
                                           # 안 보이고 차가 고른 차선(goal_d) sign_release_d 안이면 회피 끝 (OR 기존 조건). 갈림길 확정 때만. false = 예전
        P('sign_gone_s', 0.3)              # 표지판이 이만큼 안 보이면 '사라짐'
        P('sign_release_d', 0.10)          # 고른 차선 가운데에서 이 안 [m]. 12-10 저녁 9판: 표지판만 보면 B 에서 d -0.06~-0.24(섬 앞 0.5~0.9 m)로 너무 이름
        P('end_margin', 0.3)
        P('done_d', 0.08)
        P('fallback', 'proceed')           # proceed = 길 없으면 벌점 경로로 진행 (11-30 평가 기준) / stop
        P('Ld0', 0.3); P('kv', 0.5); P('Ld_min', 0.35)
        P('fix_fork_transition', True)
        P('fork_arrival_ratio', 0.5)      # 기존 반 차로 기준, avoid.yaml에서 설정
        P('fork_goal', False)              # 12-08 갈림길: true = /fork/state 결정으로 끝 차선 정함 (위 설명)
        P('fork_lane_change', True)        # 회피 끝난 뒤 결정이 나오면 차선 옮기기 회피 시작
        P('fork_shift_len', 1.9)           # 차선 옮기기 목표 거리 [m] (1.6 m 는 왼쪽 최대 곡률 1.25 에 여유 0.03 -> 1.9 m 로 여유 확보)
        P('fork_timeout_s', 0.5)           # /fork/state 가 이만큼 안 오면 갈림길 정보 안 씀
        P('island_virtual', True)          # 12-09: 표지판·바닥글자(또는 중앙 기둥 LiDAR)로 노란 육각형 섬을 가상 장애물로 등록
        P('fork_h_k', 44.0)                # 표지판 상자 높이 -> 앞 거리 [m*px] (h=20->2.2m, h=24->1.83m, h=40->1.1m)
        P('island_front', 0.30)            # 표지판 기둥 앞 육각형 꼭짓점까지 [m]
        P('island_back', 0.60)             # 표지판 기둥 뒤 육각형 끝까지 [m]
        P('island_half_w', 0.26)           # 육각형 섬 반폭 [m] (= 가운데 차선 반폭)
        P('island_tip_len', 0.20)          # 육각형 앞·뒤 뾰족한 구간 길이 [m]
        P('island_pole_first', False)      # 12-10: true = 확정 뒤 LiDAR 기둥으로 섬 (카메라보다 우선). 기둥 찾기가 상자를 잡는 경우가 있어 기본 끔
        # 12-10 도균: 섬 기둥 고르기. off = 예전 / lidar = island_pole_first true 와 같음 / yolo_lidar = YOLO 표지판 방향의 얇은 LiDAR 덩어리 (pole_pick.py)
        P('island_pole_mode', 'off')
        for k in ('tol_deg', 'cam_off_deg', 'max_w', 'box_excl_deg', 'dist_lo', 'dist_hi', 'pick', 'n_conf', 'gate'):
            P('island_pole_' + k, PP.DEFAULT_CFG[k])
        # 12-11 도균 "결론 내고 올려": 섬 기둥(가운데 차선 한가운데)이 확정되면 그 옆 위치 d 만큼 회피 좌표 0점을 옮김
        # (회피 0점 = 회피 시작 순간 차 위치라 0.1~0.28 m 틀려, B 끝에서 바퀴가 선 위 -> 차선 추종이 선을 못 본 채 넘겨받음). false = 예전
        P('pole_rezero', False)
        P('pole_rezero_max', 0.30)         # 기둥 d 가 이보다 크면 안 씀 [m] (12-10 저녁 9판 0.04~0.28)
        P('camera_info_topic', '/camera/camera_info')
        P('island_pole_scan_age_s', 0.1)   # 표지판 검출과 짝지을 LiDAR 스캔 최대 나이 [s]
        P('planner_compare', False)        # 12-02 시험용: 매 계획마다 python·numba 두 판을 모두 돌려 /avoid/compare 로 냄
        g = self.g
        self.pl = AvoidPlanner({k: g(k) for k in DEFAULT_CFG}, self.veh)
        from . import avoid_core
        if g('planner_impl') == 'numba' or g('use_heading') or g('planner_compare'):
            if avoid_core.SL is None:
                self.get_logger().warn('방향 격자(sl3)를 불러오지 못함: use_heading 켜도 numba E 판으로 계산')
            if avoid_core.NB is None:
                self.get_logger().warn('numba를 불러오지 못함: python 판으로 계산')
            else:
                self.get_logger().info(f'numba 판 미리 번역: {self.pl.warmup():.0f} ms')
        self.cmp = []
        self.pub_cmp = self.create_publisher(Float32MultiArray, '/avoid/compare', 10)
        self.mode = 0
        self.goal = 0.0
        self.fork = None; self.fork_t = -1e9      # /fork/state 마지막 값
        self.lane_d_now = float(self.g('entry_lane_d'))
        self.shift = False; self.shift_done = False
        self.last_goal_d = float(self.g('goal_d')); self.goal_floor = 0.0
        self.last_road_yaw = None; self.last_finish_t = -1e9; self.last_finish_d = float(self.g('entry_lane_d'))
        self.isl_obs = []; self.isl_pole = False                  # 회피 좌표계 기준 섬 중심 s 추정치 모음
        self.rezero_done = False; self.rezero_dd = 0.0            # 12-11 pole_rezero: 이번 회피에서 0점 옮김 여부 / 옮긴 양
        self.sr_both = False; self.sr_sign_t = -1e9               # 12-11 sign_release: 표지판+글자 같이 봄 / 표지판 마지막 본 시각
        self.pole_mode = str(g('island_pole_mode'))
        self.pole_cfg = dict(PP.DEFAULT_CFG); self.pole_cfg.update({k: g('island_pole_' + k) for k in
                             ('tol_deg', 'cam_off_deg', 'max_w', 'box_excl_deg', 'dist_lo', 'dist_hi', 'pick', 'n_conf', 'gate')})
        self.pole_cfg['fork_h_k'] = float(g('fork_h_k'))
        self.pole_trk = PP.PoleTrack(self.pole_cfg); self.cam_K = None; self.cam_D = None
        self.last_P = None; self.last_P_t = -1e9                 # yolo_lidar: 마지막 LiDAR 점 (차 기준)
        if self.pole_mode == 'yolo_lidar':
            from sensor_msgs.msg import CameraInfo
            self.create_subscription(CameraInfo, g('camera_info_topic'), self.on_cam_info, 2)
        self.create_subscription(Float32MultiArray, '/fork/state', self.on_fork, 10)
        self.path = None
        self.trig_n = 0
        tk = ('trigger_mode', 'trigger_band', 'trigger_x_min', 'trigger_x', 'corridor_half', 'trigger_min_pts', 'trigger_scans',
              'yolo_class', 'yolo_conf', 'yolo_dist', 'yolo_half', 'yolo_min_x', 'yolo_n', 'yolo_max_gap_s', 'yolo_arm_s', 'yolo_fresh_s')
        self.trig = TC.TriggerLogic({k: g(k) for k in tk})
        self.v_run = float(g('v_avoid'))     # 12-08: 이번 회피 속도 (v_avoid_mode var 면 시작 때 pick_speed 가 정함)
        self.det_t = -1e9
        self.create_subscription(Float32MultiArray, g('det_topic'), self.on_det, 10)
        self.pub_trig = self.create_publisher(Float32MultiArray, '/avoid/trigger', 10)
        self.hold_t = None; self.head_info = ''
        self.lh = LH.LaneHeading({k: self.g('heading_' + k) for k in LH.DEFAULT_CFG})
        self.plan_ms = 0.0; self.n_soft = 0; self.n_keep = 0; self.n_fix = 0; self.n_psi_rej = 0
        self.pub_st = self.create_publisher(Float32MultiArray, '/avoid/state', 10)
        self.pub_path = self.create_publisher(Path, '/avoid/path', 2)
        self.create_timer(1.0 / g('plan_hz'), self.replan)
        self.create_timer(1.0 / g('ctrl_hz'), self.control)
        self.get_logger().info(f"avoid 시작: enable={g('enable')} v_avoid={g('v_avoid')} trigger_x={g('trigger_x')} "
                               f"fallback={g('fallback')}, 계획 방식 {'3D sl3' if g('use_heading') else '2D ' + g('planner_impl')} (평소엔 차선 추종 그대로)")

    # ---------------- 12-08 갈림길 ----------------
    def on_fork(self, m):
        self.fork = list(m.data); self.fork_t = self.now()
        if len(self.fork) >= 8 and self.fork[7] >= 0.5:          # 갈림길 끝 -> 다음 바퀴 준비
            self.lane_d_now = float(self.g('entry_lane_d')); self.shift_done = False

    def fork_choice(self):
        """0 모름 / 1 A / 2 B (fork_goal 꺼짐, 오래됨, 무장 전, 끝난 뒤는 0)"""
        f = self.fork
        if not self.g('fork_goal') or f is None or self.now() - self.fork_t > self.g('fork_timeout_s') or len(f) < 8:
            return 0
        if f[0] < 0.5 or f[1] < 0.5 or f[7] >= 0.5:      # 무장 + 확정된 결정만 (확정 전 흔들리는 결정으로 옮기다 되돌아오면 선 이탈, 녹화 재생 14회 중 3회)
            return 0
        return int(round(f[2]))

    def goal_d(self):
        k = self.fork_choice()
        if k == 1:
            return float(self.g('lane_w'))
        if k == 2:
            return -float(self.g('lane_w'))
        return float(self.g('goal_d'))

    def on_goal_lane(self, d, gd):
        # 경계는 아직 도착하지 않은 쪽으로 처리한다. 끄면 예전 반 차로 판정이다.
        ratio = self.g('fork_arrival_ratio') if self.g('fix_fork_transition') else 0.5
        return abs(d - gd) < ratio * float(self.g('lane_w'))

    def maybe_fork_shift(self, P):
        """회피 밖(모드 0)인데 갈림길 결정이 나왔고 지금 차선이 고른 차선이 아니면 차선 옮기기 시작"""
        if not (self.g('fork_goal') and self.g('fork_lane_change')) or self.shift_done:
            return False
        if self.fork_choice() == 0 or self.on_goal_lane(self.lane_d_now, self.goal_d()):
            return False
        t = self.now()
        th0 = self.start_heading(t, 0.0)
        if th0 is None:
            # 직전 상자 회피의 차로 방향이 살아 있으면 보류(0.3 s 지연) 없이 즉시 시작
            if t - self.last_finish_t < 2.0 and self.last_road_yaw is not None and self.of.o is not None:
                th0 = LH.wrap(self.of.o[2] - self.last_road_yaw)
                if self.g('heading_recheck_now') and not abs(th0) <= math.radians(self.g('heading_max_dev_deg')):
                    return False
                self.head_info = '방향: 직전 회피 차로 방향 이어씀'
            else:
                return False
        if t - self.last_finish_t < 0.6:
            self.lane_d_now = self.last_finish_d
        self.start_session(P, th0, 0.0, 0.0, why='갈림길 차선 옮기기', shift=True)
        return True

    # ---------------- 평소: 차선 추종 그대로 (MissionNode 가 통과시킴) ----------------
    def driving_lane(self):
        return self.mode == 0

    def on_cam_info(self, m):
        self.cam_K = np.asarray(m.k, float).reshape(3, 3); self.cam_D = np.asarray(m.d, float)

    def _update_pole_yolo(self, D):
        """12-10 yolo_lidar: 표지판 방향 얇은 LiDAR 덩어리 -> 확정되면 그 기둥 + island_front/back 으로 섬 (카메라 섬보다 우선)."""
        if self.cam_K is None or self.last_P is None or self.now() - self.last_P_t > float(self.g('island_pole_scan_age_s')):
            return
        v = self.veh
        xy, info = PP.pick(self.last_P, D, self.cam_K, self.cam_D,
                           (float(v.cam_x), float(getattr(v, 'cam_y', 0.0)), float(getattr(v, 'cam_yaw_deg', 0.0))), self.pole_cfg)
        if xy is None:
            return
        pt = to_frame(np.array([xy]), self.pose)[0]
        was = self.pole_trk.conf
        sp = self.pole_trk.add(pt[0], pt[1])
        if sp is None:
            return
        if was is None:
            self.get_logger().info(f'섬 기둥 확정 (YOLO+LiDAR): s={sp[0]:.2f} d={sp[1]:+.2f}, 표지판 방위 {info["b_sign"]:+.1f}° 거리 {info["dist"]:.2f} m')
            sp = self._pole_rezero(sp)
        self.isl_pole = True
        self.pl.set_island(sp[0] - float(self.g('island_front')), sp[0] + float(self.g('island_back')),
                           float(self.g('island_half_w')), float(self.g('island_tip_len')))

    def _pole_rezero(self, sp):
        """12-11: 기둥 d 만큼 회피 좌표 전체(차 위치, /odom 이어붙임, 기억 격자, 기둥 후보, 경로)를 옆으로 옮겨 기둥을 d=0 에 둠.
        회피당 한 번, 차선 옮기기(shift) 세션에서는 안 함. 돌려주는 값 = 옮긴 뒤 기둥 (s, d)."""
        if not self.g('pole_rezero') or self.rezero_done or self.shift:
            return sp
        self.rezero_done = True
        p = float(sp[1]); mx = float(self.g('pole_rezero_max'))
        if abs(p) > mx:
            self.get_logger().warn(f'기둥 0점 맞추기 안 함: 기둥 d {p:+.2f} m 가 한계 ±{mx:.2f} m 넘음 (기둥 잘못 잡았을 수 있음)')
            return sp
        dd = -p
        d_old = float(self.pose[1])
        self.pose[1] += dd
        self.of.shift(dd=dd)
        self.pl.shift_d(dd)
        self.pole_trk.pts = [(a, b + dd) for a, b in self.pole_trk.pts]
        self.pole_trk.conf = (float(sp[0]), float(sp[1]) + dd)
        self.path = None                     # 다음 계획은 새 0점으로 처음부터
        self.rezero_dd = dd
        self.get_logger().info(f'기둥 0점 보정 {dd:+.2f} m: 차 d {d_old:+.2f} -> {self.pose[1]:+.2f}, 끝 차선 d {self.goal_d():+.2f}')
        return self.pole_trk.conf

    def on_det(self, m):
        """box_det_node 출력 [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n] (t_img = 받은 시각 - tau_cam)"""
        d = np.asarray(m.data, float)
        if len(d) < 2:
            return
        n = int(d[1]); D = d[2:2 + 8 * n].reshape(n, 8) if n > 0 else np.zeros((0, 8))
        self.det_t = self.now()
        if self.mode == 0:
            self.trig.on_yolo(self.det_t, D)    # 받은 시각 기준 (연속·신선도 판단용; 위치는 영상 시각 기준으로 이미 계산됨)
        else:
            self._sign_seen(D)
        if self.mode == 1 and self.g('island_virtual') and len(D):
            if self.pole_mode == 'yolo_lidar':
                self._update_pole_yolo(D)
            self._update_island_from_det(D)

    def _sign_seen(self, D):
        """12-11 sign_release: 회피 중 갈림 표지판·바닥 글자 검출 기록 (섬 위치 추정과 같은 문턱)"""
        sign = floor = False
        for row in D:
            cl = int(round(row[0])); cf = float(row[1])
            if cl in (3, 4) and cf >= 0.35 and float(row[7] - row[5]) >= 14.0:
                sign = True
            elif cl in (9, 10) and cf >= 0.45:
                floor = True
        if sign:
            self.sr_sign_t = self.det_t
            if floor and not self.sr_both:
                self.sr_both = True
                self.get_logger().info(f'갈림 표지판+바닥 글자 같이 봄: s {self.pose[0]:.2f} d {self.pose[1]:+.2f}')

    def _update_island_from_det(self, D):
        """회피 중 카메라 fork_a/b 표지판·road_a/b 바닥 글자 위치로 노란 육각형 섬의 s 위치를 추정해 가상 장애물로 등록."""
        s_car = float(self.pose[0]); g_lim = float(self.pl.c['grid_s1']) - 0.5
        hk = float(self.g('fork_h_k')); bias = float(self.g('v_var_yolo_bias'))
        added = False
        for row in D:
            cl = int(round(row[0])); cf = float(row[1]); X = float(row[2])
            h = float(row[7] - row[5])
            x_est = None
            if cl in (3, 4) and cf >= 0.35 and h >= 14.0 and float(row[4]) >= 8.0 and float(row[6]) <= 632.0:
                x_est = hk / h
            elif cl in (9, 10) and cf >= 0.45 and math.isfinite(X) and 0.3 < X < 4.5:
                x_est = max(0.3, X - bias)
            if x_est is None or not (0.25 < x_est < 4.5):
                continue
            pt = to_frame(np.array([[x_est, 0.0]]), self.pose)[0]
            if s_car + 0.15 < pt[0] < g_lim:
                self.isl_obs.append(float(pt[0])); added = True
        if added:
            self.isl_obs = self.isl_obs[-15:]
            sm = float(np.median(self.isl_obs))
            if self.isl_pole:              # 12-10: 기둥으로 이미 놓았으면 카메라로 덮지 않음
                return
            self.pl.set_island(sm - float(self.g('island_front')), sm + float(self.g('island_back')),
                               float(self.g('island_half_w')), float(self.g('island_tip_len')))

    def on_lane_obs(self):
        t = self.now()
        self.trig.on_lane(self.lane.lp, self.lane.mode, self.lane.t)
        if self.mode == 0 and self.lane.mode in (1, 2, 3) and self.of.o is not None:
            self.lh.add_cam(t, self.of.o[2], self.lane.psi0)
        if self.mode != 1 or not self.g('lane_fix') or not self.lane.good(t, self.g('lane_timeout_s')):
            return
        s, d, th = self.pose
        w = self.g('lane_w')
        c = self.g('entry_lane_d')
        d_raw = -self.lane.e0 * math.cos(self.lane.psi0)          # 차가 보고 있는 차선 가운데 기준 내 옆 위치
        k = round((d - c - d_raw) / w)                           # 몇 번째 차선을 보는지: 지금 추정에 가까운 쪽
        d_obs = c + d_raw + k * w
        if abs(d_obs - d) > self.g('lane_fix_gate'):
            return
        self.pose[1] = d + self.g('lane_fix_gain_d') * (d_obs - d)
        self.of.shift(dd=self.pose[1] - d)
        if self.lidar_heading():
            pass                                   # 방향은 LiDAR(ICP+벽)만 믿음
        elif self.psi_ok(self.lane.psi0):
            self.pose[2] = th + self.g('lane_fix_gain_th') * (-self.lane.psi0 - th)
            self.of.shift(dth=self.pose[2] - th)
        else:
            self.n_psi_rej += 1
        self.n_fix += 1

    def lidar_heading(self):
        return not self.g('cam_heading_with_lidar')            # 방향은 /odom(ICP+벽)만 믿음

    def psi_ok(self, psi0):
        g = float(self.g('psi_gate_deg'))
        return g <= 0 or abs(psi0) <= math.radians(g)

    # ---------------- LiDAR ----------------
    def on_points(self, P):
        if self.g('start_heading') == 'wall_cam' and self.odom_ok():
            self.lh.add_scan(self.now(), self.of.o[2], P)
        if self.mode == 0:
            if not self.my_turn():          # 12-09 상태머신: 회피 차례가 아니면 시작 판단 안 함 (12-07 위쪽 코너 상자 없는 시작 막음)
                self.trig_n = 0
                return
            if not self.maybe_fork_shift(P):
                self.check_trigger(P)
        else:
            if self.pole_mode == 'yolo_lidar':
                self.last_P = P; self.last_P_t = self.now()
            F = to_frame(P, self.pose)
            self.remember(F)

    def remember(self, F):
        # 계획 거리(self.goal) 안의 LiDAR 장애물은 zone_len(4.8 m) 너머라도 빠뜨리지 않고 전부 기억
        g_cur = max(float(self.goal), float(self.g('fork_shift_len')) if self.shift else float(self.g('min_goal')))
        zmax = (g_cur + 0.5) if self.shift else max(float(self.g('zone_len')), g_cur + 0.5)
        ok = (np.abs(F[:, 1]) <= self.g('yellow') + self.g('track_margin')) & (F[:, 0] <= zmax)
        org = to_frame(np.array([[self.veh.lidar_x, self.veh.lidar_y]]), self.pose)[0]   # 12-11 그림자 채우기용 LiDAR 위치
        self.pl.add_points(F[ok, 0], F[ok, 1], origin=org)

    def check_trigger(self, P):
        t = self.now()
        if self.lane.good(t, 1.0):
            e0, psi0 = self.lane.e0, self.lane.psi0
            if not self.psi_ok(psi0) or self.lidar_heading():   # 12-03 B / 도균: 카메라 방향으로 시작 방향을 잡지 않음
                e0, psi0 = 0.0, 0.0            # 12-03 (가): 방향을 안 믿으면 옆 위치도 안 믿음 -> 통로는 차 정면, 회피 좌표는 가운데 차선에서 시작
                                               # (18:58·18:59 코너에서 e0 -0.7 m 로 통로가 벽 쪽으로 옮겨져 벽을 상자로 잡음)
        else:
            e0, psi0 = 0.0, 0.0
        if self.g('trigger_mode') != 'lidar' and t - self.det_t > self.g('det_timeout_s'):
            self.get_logger().warn(f"YOLO 상자 검출({self.g('det_topic')})이 {self.g('det_timeout_s')} s 넘게 안 옴: box_det_node 확인. "
                                   "이대로면 회피가 시작되지 않음", throttle_duration_sec=2.0)
        if self.g('trigger_mode') == 'lidar' and self.g('trigger_band') == 'straight':
            # 12-07 까지 방식 그대로 (cam_heading_with_lidar true 면 직선 띠를 옆으로 옮기고 기울임)
            x = P[:, 0]; yc = e0 + x * math.tan(psi0)
            hit = (x > self.g('trigger_x_min')) & (x < self.g('trigger_x')) & (np.abs(P[:, 1] - yc) < self.g('corridor_half'))
            self.trig_n = self.trig_n + 1 if hit.sum() >= self.g('trigger_min_pts') else 0
            fire = self.trig_n >= self.g('trigger_scans'); n_hit = int(hit.sum())
        else:
            fire = self.trig.on_scan(t, P); n_hit = self.trig.info.get('n_lidar', 0)
        yb = self.trig.y_best or (float('nan'),) * 3
        self.pub_trig.publish(Float32MultiArray(data=[float(fire), float(n_hit), float(self.trig.y_n), *map(float, yb),
                                                      float(self.trig.lane_curve(t) is not None)]))
        if not fire:
            self.hold_t = None
            return
        th0 = self.start_heading(t, -psi0)
        if th0 is None:
            return                              # 보류: 다음 스캔에 다시 봄 (차선 추종 계속)
        self.start_session(P, th0, e0, psi0, why='상자', shift=False, n_hit=n_hit, yb=yb)

    def start_session(self, P, th0, e0, psi0, why='상자', shift=False, n_hit=0, yb=None):
        t = self.now()
        yb = yb or (float('nan'),) * 3
        # 회피 시작: 차로 기준 좌표를 지금 잡음 (12-08: 차선 = lane_d_now, 처음엔 entry_lane_d)
        self.reanchor([0.0, self.lane_d_now - e0 * math.cos(psi0), th0])   # 회피 좌표계 새로 시작
        self.pl.reset(); self.path = None; self.isl_obs = []; self.isl_pole = False; self.pole_trk.reset(); self.rezero_done = False; self.rezero_dd = 0.0; self.sr_both = False; self.sr_sign_t = -1e9; self.n_soft = self.n_keep = self.n_fix = self.n_psi_rej = 0
        self.shift = shift
        self.last_goal_d = self.goal_d()
        self.goal_floor = float(self.g('fork_shift_len')) if shift else 0.0
        self.pl.c['min_goal'] = float(self.g('fork_shift_len')) if shift else float(self.g('min_goal'))
        F = to_frame(P, self.pose)
        self.remember(F)
        self.mode = 1
        self.get_logger().info(f"계획 방식: {'3D sl3 (방향 격자)' if self.impl() == 'sl3' else '2D ' + self.impl()}, /odom {'정상' if self.odom_ok() else '끊김 (속도 0)'}")
        o = self.of.o or (float('nan'),) * 3
        self.get_logger().info(f"회피 시작 ({why if shift else self.g('trigger_mode')}, 끝 차선 d {self.goal_d():+.2f}): 띠 안 LiDAR 점 {n_hit}개, "
                               f"YOLO 연속 {self.trig.y_n}장, 상자 s {yb[0]:.2f} m l {yb[1]:+.2f} 점수 {yb[2]:.2f}, "
                               f"d {self.pose[1]:+.2f} 방향 {math.degrees(self.pose[2]):+.1f}°, 차선 {'봄' if self.lane.good(t, 1.0) else '못 봄'}, "
                               f"{self.head_info}, 원점 odom ({o[0]:.3f}, {o[1]:.3f}, {math.degrees(o[2]):+.1f}°)")
        self.hold_t = None
        self.v_run = self.pick_speed(yb, n_hit)
        self.replan()

    def pick_speed(self, yb, n_hit):
        """12-08 회피 가변 속도: 시작 순간 상자까지 거리와 차 방향으로 회피 속도 하나를 정함 (회피 끝날 때까지 유지)"""
        v0 = float(self.g('v_avoid'))
        if self.g('v_avoid_mode') != 'var':
            return v0
        dist = float(yb[0]) - float(self.g('v_var_yolo_bias')) if math.isfinite(float(yb[0])) else float('nan')
        head = abs(math.degrees(self.pose[2]))
        lin = lambda x, lo, hi: min(1.0, max(0.0, (x - lo) / (hi - lo))) if hi != lo else float(x >= hi)
        r_d = lin(dist, float(self.g('v_var_dist_lo')), float(self.g('v_var_dist_hi'))) if math.isfinite(dist) else 0.0
        r_h = 1.0 - lin(head, float(self.g('v_var_head_lo')), float(self.g('v_var_head_hi')))
        r = min(r_d, r_h)
        vs, vf = float(self.g('v_var_slow')), float(self.g('v_var_fast'))
        v = vs + r * (vf - vs)
        self.get_logger().info(f"회피 속도 {v:.2f} m/s: 상자 거리 {dist:.2f} m (YOLO, 보정 후) -> 비율 {r_d:.2f}, "
                               f"차 방향 {head:.1f}° -> 비율 {r_h:.2f}, 작은 쪽 {r:.2f} ({vs:.2f}~{vf:.2f} 사이)")
        return v

    def start_heading(self, t, th_old):
        """회피 좌표에서 지금 차 방향 (= -차 기준 차선 방향). None 이면 시작 보류"""
        if self.g('start_heading') != 'wall_cam' or self.of.o is None:
            self.head_info = '방향: 차 방향(옛 방식)'
            return th_old
        yaw = self.of.o[2]
        e = self.lh.estimate(t, yaw)
        deg = lambda v: '-' if v is None else f'{math.degrees(v):+.1f}°'
        info = f"벽 {deg(e['wall'])}({e['n_wall']}) 카메라 {deg(e['cam'])}({e['n_cam']})"
        if e['ok']:
            self.head_info = f'방향: 벽 ({info})'
            return -e['lane_rel']
        if self.g('heading_disagree') == 'warn' and e['wall'] is not None:
            self.get_logger().warn(f"회피 방향: 벽 방향으로 시작, {e['why']} ({info})")
            self.head_info = f"방향: 벽, 경고 {e['why']} ({info})"
            return -e['wall']
        if self.hold_t is None:
            self.hold_t = t
        if t - self.hold_t < self.g('heading_hold_max_s'):
            self.get_logger().warn(f"회피 시작 보류: {e['why']} ({info})", throttle_duration_sec=0.2)
            return None
        rel, src = self.lh.fallback(t, yaw)
        self.head_info = f"방향: {src} (보류 {t - self.hold_t:.2f} s 넘음, {e['why']}, {info})"
        return -rel

    # ---------------- 계획 ----------------
    def replan(self):
        if self.mode != 1:
            return
        s, d, th = self.pose
        gd = self.goal_d()
        self.pl.c['goal_d'] = gd                      # 12-08 갈림길: 표지판 결정에 따라 끝 차선
        if abs(gd - self.last_goal_d) > 0.1:
            # 목표 차선이 바뀌면 이전 경로 일관성(w_cons)을 풀고, 옮길 최소 거리를 확보
            self.path = None
            if abs(d - gd) > 0.15:
                self.goal_floor = max(self.goal_floor, s + float(self.g('fork_shift_len')))
            self.last_goal_d = gd
        g_lim = float(self.pl.c['grid_s1']) - 1.0
        if self.shift:
            self.goal = min(max(float(self.g('fork_shift_len')), self.goal_floor), g_lim)
        else:
            self.goal = min(max(self.pl.goal_s(0.0), self.goal_floor), g_lim)
        # 카메라 섬 관측이 없을 때(LiDAR 단독 재생 등), 갈림길 확정 상태면 가운데 차선 얇은 기둥을 육각형 섬으로 확장
        lidar_first = bool(self.g('island_pole_first')) or self.pole_mode == 'lidar'
        yolo_set = self.pole_mode == 'yolo_lidar' and self.pole_trk.conf is not None    # YOLO+LiDAR 로 이미 놓았으면 그대로
        if self.g('island_virtual') and abs(gd) > 0.1 and (not self.isl_obs or lidar_first) and not yolo_set:
            sp = self.pl.detect_center_pole(max(s + 0.3, 1.5), min(self.goal + 0.6, g_lim))
            if sp is not None:
                self.isl_pole = lidar_first   # 끔이면 예전처럼 카메라가 다시 덮을 수 있음
                self.pl.set_island(sp - float(self.g('island_front')), sp + float(self.g('island_back')),
                                   float(self.g('island_half_w')), float(self.g('island_tip_len')))
        vmax = float(self.v_run)
        t0 = time.perf_counter()
        st = (s, d, math.tan(th))
        if self.g('planner_compare'):
            self.compare(st, vmax)
            t0 = time.perf_counter()
        impl = self.impl()
        g_ext = min(max(self.goal, s + float(self.g('max_span'))), g_lim)
        # 최종 승인 순서: (1) hard @ goal -> (2) hard @ g_ext -> (3) 기존 안전 경로 유지 -> (4) proceed 시 여유 최대 후보
        newp = None; best_info = None
        for g_try, prev_try in ((self.goal, self.path), (g_ext, None)):
            cand = self.pl.plan(st, g_try, vmax, prev_try, soft=False, impl=impl)
            ok, ci = self.pl.check_path(cand, s, g_try)
            if ok:
                newp = cand; self.goal = g_try; best_info = ci
                break
        if newp is None and self.path is not None:
            ok_old, ci_old = self.pl.check_path(self.path, s, self.goal)
            if ok_old:
                self.n_keep += 1; newp = self.path; best_info = ci_old
        if newp is None and self.g('fallback') == 'proceed':
            self.n_soft += 1
            cands = []
            for g_try, prev_try in ((self.goal, self.path), (g_ext, None)):
                p_s = self.pl.plan(st, g_try, vmax, prev_try, soft=True, impl=impl)
                if p_s is not None:
                    _, ci = self.pl.check_path(p_s, s, g_try)
                    cands.append((ci['score'], g_try, p_s, ci))
            if self.path is not None:
                _, ci = self.pl.check_path(self.path, s, self.goal)
                cands.append((ci['score'], self.goal, self.path, ci))
            if not cands:
                p_d = self.pl.dense([s, g_ext], [d, gd], g_ext, math.tan(th))
                p_d = (p_d[0], np.clip(p_d[1], -self.pl.dlim, self.pl.dlim))
                _, ci = self.pl.check_path(p_d, s, g_ext)
                cands.append((ci['score'], g_ext, p_d, ci))
            cands.sort(key=lambda x: x[0], reverse=True)
            _, self.goal, newp, best_info = cands[0]
            self.get_logger().warn(f"회피 안전 여유 미달 폴백: obs {best_info['obs']*100:+.1f}cm edge {best_info['edge']*100:+.1f}cm "
                                   f"isl {best_info['isl']*100:+.1f}cm", throttle_duration_sec=0.5)
        self.plan_ms = (time.perf_counter() - t0) * 1e3
        if self.pl.last_error:
            self.get_logger().warn(self.pl.last_error, throttle_duration_sec=1.0); self.pl.last_error = ''
        if newp is None:
            self.get_logger().warn('길 없음 (fallback stop): 속도 0', throttle_duration_sec=1.0)
        self.path = newp
        self.publish_path()

    def impl(self):
        """이번 계획 방식: use_heading(주행 중 ros2 param set 으로 바꿀 수 있음)이 켜져 있으면 sl3, 아니면 planner_impl"""
        return 'sl3' if self.g('use_heading') else self.g('planner_impl')

    def compare(self, st, vmax):
        """같은 입력으로 python·numba 판 비교: [python ms, numba ms, 경로 차이 최대 m, 길 있음/없음 불일치(0/1)]"""
        out = {}
        other = 'sl3' if self.g('use_heading') else 'numba'
        for impl in ('python', other):
            t0 = time.perf_counter()
            out[impl] = (self.pl.plan(st, self.goal, float(self.v_run), self.path, impl=impl), (time.perf_counter() - t0) * 1e3)
        (a, ta), (b, tb) = out['python'], out[other]
        mis = float((a is None) != (b is None))
        diff = 0.0 if (a is None or b is None) else float(np.max(np.abs(np.interp(a[0], b[0], b[1]) - a[1])))
        self.cmp.append((ta, tb, diff, mis))
        self.pub_cmp.publish(Float32MultiArray(data=[ta, tb, diff, mis]))

    def control(self):
        if self.mode != 1:
            self.publish_state()
            return
        s, d, th = self.pose
        if s > self.g('max_avoid_len'):
            self.finish(f'최대 길이 {self.g("max_avoid_len")} m 넘음')
            return
        if (self.g('floor_release') and self.mis_floor and self.g('mission_gate')
                and self.now() - self.mis_t <= self.g('mission_timeout_s')):
            self.finish('바닥 글자 지남')       # 12-10: 상태머신(sm_core floor_passed)과 같은 판단. 갈림길 정답 여부는 안 봄
            return
        gd = self.goal_d()
        if (self.g('sign_release') and self.sr_both and abs(gd) > 0.1
                and self.now() - self.sr_sign_t > self.g('sign_gone_s') and (not self.g('fix_fork_transition') or self.on_goal_lane(d, gd))
                and abs(d - gd) < self.g('sign_release_d')):
            self.finish('갈림 표지판 사라짐 + 고른 차선 도착')
            return
        if (s > self.goal - self.g('end_margin') and abs(d - gd) < self.g('done_d')
                and (not self.g('fix_fork_transition') or not self.fork_choice() or self.on_goal_lane(d, gd))):
            self.finish('복귀 완료')
            return
        if self.path is None:
            d_cmd, v = self.steer, 0.0
        else:
            v_ref = self.pl.speed_at(self.path, s, float(self.v_run))
            v_ref = max(v_ref, min(float(self.g('v_avoid_min')), float(self.v_run)))   # 12-12 하한 (이번 회피 속도보다 높게는 안 함)
            d_cmd = self.pl.pursuit(self.path, self.pose, v_ref, self.g('Ld0'), self.g('kv'), self.g('Ld_min'))
            v = v_ref
        self.send(d_cmd, v)                  # enable 꺼짐·/odom 끊김이면 속도 0
        self.publish_state()

    def finish(self, why):
        s, d, th = self.pose
        self.get_logger().info(f"회피 끝 ({why}): s {s:.2f} d {d:+.2f} goal {self.goal:.2f}, 벌점경로 {self.n_soft}회, "
                               f"직전유지 {self.n_keep}회, 차선보정 {self.n_fix}회(방향 막이 {self.n_psi_rej}회) -> 차선 추종")
        # 12-11: 넘김 때 차선 노드 상태 (로그만, 동작 그대로). 유지·놓침이면 차선 추종이 선을 못 본 채 넘겨받는 것
        mn = {0: '시작', 1: '두 선', 2: '왼쪽만', 3: '오른쪽만', 4: '유지(못 봄)', 5: '놓침'}.get(self.lane.mode, str(self.lane.mode))
        self.get_logger().info(f"넘김 때 차선 상태: {mn}, e0 {self.lane.e0:+.2f} m, 마지막 차선 값 {self.now() - self.lane.t:.2f} s 전, "
                               f"기둥 0점 보정 {self.rezero_dd:+.2f} m")
        if self.cmp:
            c = np.array(self.cmp)
            self.get_logger().info(f"비교 {len(c)}회: python 중앙 {np.median(c[:,0]):.1f} / 최대 {c[:,0].max():.1f} ms, "
                                   f"{self.impl()} 중앙 {np.median(c[:,1]):.1f} / 최대 {c[:,1].max():.1f} ms, "
                                   f"경로 차이 최대 {c[:,2].max()*1000:.2f} mm, 불일치 {int(c[:,3].sum())}회")
            self.cmp = []
        w = float(self.g('lane_w'))
        self.last_finish_t = self.now()
        self.last_finish_d = float(np.clip(d, -0.55, 0.55))
        if self.of.o is not None:
            self.last_road_yaw = LH.wrap(self.of.o[2] - th)
        self.lane_d_now = float(np.clip(round(d / w), -1, 1) * w)     # 12-08: 끝난 차선 기억 (다음 회피·갈림길 옮기기 시작점)
        # 목표 도착과 별개로 바닥 통과·최대 길이도 현재 확정된 분기에 대한 종결이다.
        if self.shift or (self.fork_choice() and (self.g('fix_fork_transition')
                or self.on_goal_lane(self.lane_d_now, self.goal_d()))):
            self.shift_done = True
        self.shift = False
        self.mode = 0; self.trig_n = 0; self.trig.reset()
        self.publish_state()

    def publish_state(self):
        s, d, th = self.pose
        self.pub_st.publish(Float32MultiArray(data=[float(x) for x in (
            self.mode, s, d, th, self.goal, self.plan_ms, self.n_soft, self.n_keep, self.steer,
            self.v_out if self.mode == 1 else self.raw_v, self.pl.n_occ(), self.lane.e0, self.lane.psi0, self.n_fix)]))

    def publish_path(self):
        if self.path is None:
            return
        m = Path(); m.header.frame_id = 'avoid'; m.header.stamp = self.get_clock().now().to_msg()
        S, D = self.path
        for i in range(0, len(S), 2):
            p = PoseStamped(); p.header = m.header
            p.pose.position.x, p.pose.position.y = float(S[i]), float(D[i]); p.pose.orientation.w = 1.0
            m.poses.append(p)
        self.pub_path.publish(m)


def main():
    rclpy.init()
    n = AvoidNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.stop_output()
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
