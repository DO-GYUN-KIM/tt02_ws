"""ROS 2 Jazzy 차선 추종 노드 (실차 사용 중, 11-25~). 차 모델 값은 tt02_bringup/config/vehicle.yaml.

입력
  /lane/points   sensor_msgs/PointCloud2  노란 선 점 (x 앞, y 왼쪽, 뒷축 기준 m). header.stamp = 영상 촬영 시각 (지연 보상에 필수)
                 방식 A(고전 마스크)와 B(YOLO 분할) 둘 다 lane_points_node가 이 형식으로 낸다.
  /encoder/hz    std_msgs/Float32MultiArray  [hz, 마지막 에지 후 s, 누적 카운트]  (11-24 bag 형식 [추정])
                 속도 = 0.1 s 카운트 차분 x vehicle.enc_m_per_count (tt02_common.encoder)
  /lane_follow/route_side  std_msgs/String  'L' / 'R' / '' : 갈림길에서 따라갈 쪽 (임무 노드가 설정, 없으면 '')
출력
  /lane_follow/steer_rad   std_msgs/Float32  조향각 명령 [rad], + = 왼쪽
  /lane_follow/speed_mps   std_msgs/Float32  속도 명령 [m/s]
  /lane_follow/debug       std_msgs/Float32MultiArray [e0, psi0, k0, k1, k_far, Ld, mode_code, v_enc, v_set_eff]
  조향은 각도 [rad]만 낸다. µs 변환은 drive_node 한 곳 (vehicle.yaml 조향 표).

안전
  - 선을 hold_s 넘게 못 보면 속도 0.
  - 점 메시지가 timeout_s 넘게 안 오면 속도 0.
  - enable 파라미터가 false면 속도 0만 낸다 (기본 false: 켜려면 ros2 param set).
"""
import math, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float32MultiArray, String

from tt02_lane_follow.lane_core import (LaneFollower, LaneParams, PurePursuit, PPParams, Stanley, StanleyParams)
import tt02_lane_follow.lane_core as LC
from tt02_common.encoder import EncoderSpeed, stamp_s
from tt02_lane_follow.lat_ramp import LatRamp
from tt02_common.ros_vehicle import load_vehicle
from tt02_lane_follow.f_corner import corner_path

MODE_CODE = {"init": 0, "both": 1, "left_only": 2, "right_only": 3, "hold": 4, "lost": 5}


class LaneFollowNode(Node):
    def __init__(self):
        super().__init__("lane_follow")
        P = self.declare_parameter
        P("enable", False)
        P("controller", "PP2")            # PP0 / PP1 / PP2 / PP2f / S  (시뮬레이션 비교 결과 보고 고름)
        P("v_set", 0.4)
        P("timeout_s", 0.3)
        P("enc_timeout_s", 0.5)           # 엔코더 메시지가 이만큼 끊기면 경고 + 속도 0
        P("tau_cam", 0.10)                # 영상 지연 [s] 실측해서 넣기
        # 영상 촬영 시각을 무엇으로 볼지. receive = 받은 시각 - tau_cam (기본),
        # header = 카메라가 찍은 stamp. usb_cam stamp에 일정한 어긋남(11-24 약 0.38 s)이 있어 확인 전엔 receive [기록 10-19]
        P("stamp_source", "receive")
        P("tau_act", 0.05)                # 조향 지연 [s] 벤치 측정해서 넣기
        # 조향 한계·휠베이스는 vehicle.yaml (12-04 정리 C, 전: delta_max = atan(0.257/0.72) 코드 고정, 좌우 같음)
        P("steer_gain", 1.0)   # 12-04 song3: 조향 배율 (실행 중 ros2 param set /lane_follow steer_gain 1.3 가능)
        P("pp_ref", "rear")   # 12-04 song3: rear = lookahead 를 뒷축부터 (예전) / front = 앞축부터
        P("Ld0", 0.40); P("kv", 0.30); P("Ld_min", 0.45); P("Ld_max", 1.10)
        P("corner_lookahead", 0.0)
        # 12-10 코너 패치 고정값을 yaml 로 (기본 = 패치 원래 값). 설명: lane_core.PPParams / perline.DEF
        P("corner_turn_k0", 0.45); P("corner_turn_span", 0.75); P("corner_tight_k0", 0.45); P("corner_tight_span", 0.65)
        P("corner_nominal_gain", 1.0); P("corner_block_k", 0.85); P("corner_lpf_tau", 0.06)
        P("obs_k_tau", 0.10); P("obs_k_min", 0.55); P("obs_k_reset_s", 0.25)
        P("pl_reseed", 0); P("pl_reseed_s", 0.15)
        # 12-11 도균 "바로 그렇게 가자": 콘 모드(/mission/state[2]==2) 동안 + 끝난 뒤 pl_reseed_cone_after_s 초는 선 다시 잡기 끔
        # (12-10 191414·192806: 콘 출구에서 0.2~0.28 s 끊김 뒤 다시 잡기가 왼쪽 선을 오른쪽 선으로 붙임). false = 예전 그대로
        P("pl_side_tag", 0)   # 12-11: 1 = /lane/points z 의 area 좌우 표시로 선 좌우 정함 (lane_points area_side_tag 도 true 여야). 0 = 예전
        P("pl_reseed_cone_off", False); P("pl_reseed_cone_after_s", 1.5)   # 12-10 코너 출구 선 바뀜 수정 (0 = 예전 그대로)
        P("lpf_tau", 0.06)
        P("ff_gain", 0.5); P("ds_far", 0.5)
        P("a_lat_max", 0.3); P("v_min", 0.35)
        P("accel", 0.4); P("decel", 1.0)          # 속도 명령 변화 한계 [m/s^2]
        # 조향 기준 감속: 조향이 최대의 steer_slow_frac를 넘으면 목표 속도를 v_steer로 내린다.
        # 곡률 추정이 틀려도 차가 실제로 많이 꺾고 있으면 느려지게 하는 안전장치.
        P("steer_slow_frac", 0.7); P("v_steer", 0.45)
        P("lane_width", 0.52); P("gate", 0.12); P("hold_s", 1.0)
        # 엔코더 환산은 vehicle.yaml enc_m_per_count (12-04, 전: 여기 enc_k0/enc_k1 사본)
        # 12-01 코너 길 (lane_eval_1130/F_port). corner_mode: center = 차로 가운데 그대로 (11-30 Jetson 동작, 기본)
        #   inside = B (곡률만큼 안쪽으로 옮김) / inner = F (안쪽 선에서 d_in). 주행 중 ros2 param set 으로 바꿀 수 있음
        # 12-03 차선 추적기: old = lane_core.LaneEstimator (12-02까지) / perline = 선별 추적기 guard2 + numba(plfast)
        P("tracker", "perline")
        P("lat_offset", -0.08)              # 12-03 도균: 차로 가운데에서 옆으로 옮겨 달림 [m], + 왼쪽 / - 오른쪽. 직선·코너 모두
        P("lat_ramp_m", 1.5)                # 12-10 도균 선택: 첫 출발 뒤 이 거리 [m] 동안 lat_offset 을 0 -> 설정값으로 서서히 (0 = 끔). 정지 중 짧은 lookahead 로 lat_offset 이 큰 오른쪽 조향이 되는 것을 막음
        P("lat_straight_only", True)      # 12-08 도균: lat_offset 을 직선에서만 (곡률 커지면 줄여 코너에선 0). false = 직선·코너 모두
        P("lat_k_lo", 0.3); P("lat_k_hi", 0.6)   # [가정] 평균 |곡률| [1/m]: lo 이하 전부, hi 이상 0
        P("lat_total_max", 0.12)        # 코너 B 옮김과 합쳐 이 이상 안 옮김 [m] (노란 선 닿는 한계 약 0.145 [계산])
        P("corner_mode", "inside")
        P("dmax", 0.125); P("k_ref", 1.0); P("d_in", 0.15); P("in_k_min", 0.4); P("in_min_pts", 10)
        P("in_min_span", 0.15); P("in_gate_in", 0.10); P("in_gate_out", 0.18); P("in_extrap", 0.3); P("in_lim", 0.23)
        self.veh = V = load_vehicle(self)
        g = lambda n: self.get_parameter(n).value
        name = g("controller")
        if name == "S":
            ctrl = Stanley(StanleyParams(L=V.wb, delta_max=V.max_left, delta_right=V.max_right))
        else:
            ctrl = PurePursuit(PPParams(
                L=V.wb, delta_max=V.max_left, delta_right=V.max_right, ref_front=g("pp_ref") == "front", steer_gain=g("steer_gain"), Ld0=g("Ld0"), kv=g("kv"), Ld_min=g("Ld_min"), Ld_max=g("Ld_max"),
                delay_comp=name != "PP0", tau_cam=g("tau_cam"), tau_act=g("tau_act"),
                lpf_tau=0.0 if name == "PP0" else g("lpf_tau"),
                ff_on=name in ("PP2", "PP2f"), ff_gain=g("ff_gain"), ds_far=g("ds_far"),
                slow_on=name == "PP2", a_lat_max=g("a_lat_max"), v_min=g("v_min"),
                accel=g("accel"), decel=g("decel"), corner_lookahead=g("corner_lookahead"),
                corner_turn_k0=g("corner_turn_k0"), corner_turn_span=g("corner_turn_span"), corner_tight_k0=g("corner_tight_k0"),
                corner_tight_span=g("corner_tight_span"), corner_nominal_gain=g("corner_nominal_gain"), corner_block_k=g("corner_block_k"),
                corner_lpf_tau=g("corner_lpf_tau")))
        self.F = LaneFollower(ctrl, LaneParams(lane_width=g("lane_width"), gate=g("gate"), hold_s=g("hold_s")),
                              tau_act=g("tau_act"))
        self.F.modifier = self.corner
        from rcl_interfaces.msg import SetParametersResult
        def _live(params):   # 12-04 song3: steer_gain 만 실행 중 바꾸기
            for prm in params:
                if prm.name == "steer_gain" and hasattr(self.F.ctrl, "p"):
                    self.F.ctrl.p.steer_gain = float(prm.value)
                    self.get_logger().info(f"steer_gain = {float(prm.value)}")
            return SetParametersResult(successful=True)
        self.add_on_set_parameters_callback(_live)
        self.get_logger().info(f"조향 기준: lookahead 를 {'앞축' if g('pp_ref') == 'front' else '뒷축'}부터 (pp_ref={g('pp_ref')})")
        if g("tracker") == "perline":
            self.F.est = self.make_perline()
        self.cstat = {}; self.c_ms = 0.0; self.c_mode = ""; self.t_stat = 0.0
        self.pub_c = self.create_publisher(Float32MultiArray, "/lane_follow/corner", 10)
        # 12-08 주차 모드 (lane_points /lane/park_mode = 1): 차로 가운데에서 park_lat_offset 만큼 더 옆으로 (+ 왼쪽).
        #   /lane_follow/debug 의 e0 (주차 노드가 칸 위치 계산에 씀) 는 그대로 차로 가운데. 기본 0 = 예전 그대로.
        P("park_lat_offset", 0.0)
        # 12-10 직선 틈(유격) 보정: 조향이 바뀐 방향으로 bl_comp [rad] 만큼 더 보냄. |k0| < bl_comp_k (직선) 일 때만. 0 = 끔
        #   예측(F.ctrl.hist)과 F.last 에는 넣지 않고 내보내는 값에만 더함. sim: 직선 흔들림 4.2 -> 2.0 cm, C1 안쪽 51 -> 36 cm
        P("bl_comp", 0.0); P("bl_comp_k", 0.15)
        self.bl_dir = 0.0; self.bl_prev = 0.0
        self.park_mode = False
        self.create_subscription(Float32, "/lane/park_mode", self.on_park_mode, 10)
        self.spd = EncoderSpeed(V.enc_m_per_count, 0.1)
        self.v_meas = 0.0
        self.ramp = LatRamp()             # 12-10 출발 램프 (lat_ramp.py)
        self.t_last_pts = 0.0
        self.t_enc = None                 # 마지막 엔코더 메시지 시각
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(PointCloud2, "/lane/points", self.on_points, qos)
        # 12-08: state = /encoder/state stamp(엔코더가 센 시각)로 속도 / hz = 예전(받은 시각). 되돌릴 때 hz
        if self.declare_parameter("enc_source", "state").value == "state":
            self.create_subscription(JointState, "/encoder/state", self.on_state, 50)
        else:
            self.create_subscription(Float32MultiArray, "/encoder/hz", self.on_enc, 10)
        self.create_subscription(String, "/lane_follow/route_side", self.on_side, 10)
        self.cone_on = False; self.t_cone_end = -1e9
        self.create_subscription(Float32MultiArray, "/mission/state", self.on_mission, 10)
        self.pub_d = self.create_publisher(Float32, "/lane_follow/steer_rad", 10)
        self.pub_v = self.create_publisher(Float32, "/lane_follow/speed_mps", 10)
        self.pub_dbg = self.create_publisher(Float32MultiArray, "/lane_follow/debug", 10)
        self.create_timer(0.05, self.watchdog)
        self.get_logger().info(f"lane_follow 시작: controller={name}, enable={g('enable')} (false면 속도 0)")

    def _obs_q(self):
        g = lambda n: self.get_parameter(n).value
        return dict(obs_k_tau=float(g("obs_k_tau")), obs_k_min=float(g("obs_k_min")), obs_k_reset_s=float(g("obs_k_reset_s")),
                    reseed=int(g("pl_reseed")), reseed_s=float(g("pl_reseed_s")), side_tag=int(g("pl_side_tag")))

    def make_perline(self):
        """선별 추적기 (perline guard2). numba(plfast)가 있으면 그것으로 계산, 없으면 lane_core(numpy). 켤 때 한 번 미리 계산(JIT)."""
        from tt02_lane_follow.perline import PerLineEstimator
        try:
            from tt02_lane_follow.plfast import FastLC as core; kind = "numba"
        except Exception as e:
            core = LC; kind = f"numpy (numba 없음: {e})"
        t0 = time.perf_counter()
        x = np.linspace(0.3, 1.3, 60)
        try:
            w = PerLineEstimator(core, self._obs_q())      # 미리 계산용 (가짜 직선 차선 두 줄)
            for k in range(3):
                w.propagate(0.02, 0.0, 0.0); w.update(np.r_[np.c_[x, np.full(60, 0.26)], np.c_[x, np.full(60, -0.26)]], 0.05 * k)
        except Exception as e:                # numba 번역 파일이 깨졌을 때 등: numpy 판으로
            self.get_logger().error(f"perline numba 미리 계산 실패 -> numpy 판 (느림): {type(e).__name__}: {e}")
            core = LC; kind = "numpy (numba 실패)"
        self.get_logger().info(f"차선 추적기 = perline ({kind}), 미리 계산 {(time.perf_counter() - t0) * 1e3:.0f} ms")
        return PerLineEstimator(core, self._obs_q())

    def corner(self, lp, pts):
        """코너 길 (f_corner.corner_path). 장면당 시간·안쪽 선 사용 여부를 /lane_follow/corner 로 냄:
        [모드(0 center/1 inside/2 inner), ms, 이번 장면 코너?, 이번 장면 안쪽 선 씀?, 누적 코너 장면, 누적 안쪽 선 장면]"""
        g = lambda n: self.get_parameter(n).value
        m = g("corner_mode")
        if m != self.c_mode:
            self.get_logger().info(f"corner_mode = {m} (center 가운데 / inside B / inner F d_in {g('d_in')})")
            self.c_mode = m; self.cstat = {}
        # 12-08 도균 "직선구간만": lat_offset 은 앞 1.2 m 평균 |곡률|이 lat_k_lo 이하면 그대로, lat_k_hi 이상이면 0, 사이는 직선으로 줄임.
        # lat_straight_only false 면 예전처럼 직선·코너 모두. 주차 모드 옆 이동(park_lat_offset)은 줄이지 않음
        off_lat = float(g("lat_offset")) * self.lat_ramp()   # 12-10 출발 램프 (주차 옆 이동은 곱하지 않음)
        if off_lat != 0.0 and g("lat_straight_only"):
            kbar = abs(float(lp[2]) + float(lp[3]) * 0.6)   # k = k0 + k1*s 의 s 0~1.2 m 평균
            lo, hi = float(g("lat_k_lo")), float(g("lat_k_hi"))
            off_lat *= float(np.clip((hi - kbar) / max(hi - lo, 1e-3), 0.0, 1.0))
        off = off_lat + (float(g("park_lat_offset")) if self.park_mode else 0.0)   # 12-08 주차 모드 옆 이동
        if off != 0.0:                    # 차로 가운데 곡선을 옆으로 평행 이동 (차 기준 옆 위치 e0 에 더함, psi 는 그대로)
            lp = np.array(lp, float).copy(); lp[0] += off / max(math.cos(lp[1]), 0.5)
        if m == "center":
            return lp
        q = {k: g(k) for k in ("dmax", "k_ref", "d_in", "in_k_min", "in_min_pts", "in_min_span", "in_gate_in",
                               "in_gate_out", "in_extrap", "in_lim")}
        if off != 0.0:                    # 코너 옮김 + 옆 이동 합이 lat_total_max 를 넘지 않게
            q["dmax"] = max(0.0, min(q["dmax"], float(g("lat_total_max")) - abs(off)))
            q["in_lim"] = max(0.0, min(q["in_lim"], float(g("lat_total_max")) - abs(off)))
        q["corner_mode"] = m
        c0, i0 = self.cstat.get("corner", 0), self.cstat.get("inner", 0)
        t0 = time.perf_counter()
        out = corner_path(LC, lp, pts, self.F.est.w, q, self.cstat if m == "inner" else None)
        self.c_ms = (time.perf_counter() - t0) * 1e3
        cs, ins = self.cstat.get("corner", 0), self.cstat.get("inner", 0)
        self.pub_c.publish(Float32MultiArray(data=[float({"inside": 1, "inner": 2}.get(m, 0)), float(self.c_ms),
                                                   float(cs - c0), float(ins - i0), float(cs), float(ins)]))
        if time.time() - self.t_stat > 10.0 and m == "inner":
            self.t_stat = time.time()
            self.get_logger().info(f"F: 코너 장면 {cs}, 안쪽 선 씀 {ins} ({100.0 * ins / max(cs, 1):.0f}%), 이번 {self.c_ms:.1f} ms")
        return out

    def on_park_mode(self, m):
        on = m.data > 0.5
        if on and not self.park_mode:
            self.get_logger().info(f"주차 모드: 차로 가운데에서 {self.get_parameter('park_lat_offset').value:+.3f} m 옆으로")
        self.park_mode = on

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_enc(self, m):
        if len(m.data) >= 3:
            self.t_enc = self.now()
            self.v_meas = self.spd.update(float(m.data[2]), self.now())
            self.ramp_update(self.now())

    def on_state(self, m):
        if len(m.position) >= 1:
            self.t_enc = self.now()
            self.v_meas = self.spd.update(float(m.position[0]), stamp_s(m.header))
            self.ramp_update(self.now())

    def ramp_update(self, t):
        R = float(self.get_parameter("lat_ramp_m").value)
        if self.ramp.update(self.v_meas, t, R):
            self.get_logger().info(f"lat_offset 램프 끝: 출발 뒤 {self.ramp.dist:.2f} m, 이제 lat_offset 전부 적용")

    def lat_ramp(self):
        return self.ramp.ratio(float(self.get_parameter("lat_ramp_m").value))

    def on_mission(self, m):
        """콘 모드 동안(+끝난 뒤 잠깐) perline 선 다시 잡기(reseed) 끔. pl_reseed_cone_off false 면 아무것도 안 함"""
        on = len(m.data) > 2 and int(m.data[2]) == 2
        if self.cone_on and not on:
            self.t_cone_end = time.monotonic()
        self.cone_on = on
        self._apply_cone_reseed()

    def _apply_cone_reseed(self):
        est = getattr(self.F, "est", None)
        if est is None or not hasattr(est, "q") or "reseed" not in est.q:
            return
        g = lambda n: self.get_parameter(n).value
        base = int(g("pl_reseed"))
        off = bool(g("pl_reseed_cone_off")) and (self.cone_on or time.monotonic() - self.t_cone_end < float(g("pl_reseed_cone_after_s")))
        want = 0 if off else base
        if est.q["reseed"] != want:
            est.q["reseed"] = want
            self.get_logger().info(f"선 다시 잡기(pl_reseed) {'끔 (콘 구간)' if off else f'다시 {base}'}")

    def on_side(self, m):
        s = m.data.strip().upper()
        self.F.est.prefer = s if s in ("L", "R") else None
        self.F.est.prefer_force = s in ("L", "R")

    def on_points(self, msg):
        t_now = self.now()
        if self.get_parameter("stamp_source").value == "receive":
            t_img = t_now - float(self.get_parameter("tau_cam").value)
        else:
            t_img = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t_now - t_img > 1.0 or t_img > t_now + 0.05:
            # 시계가 안 맞으면 지연 보상이 엉뚱해짐: 카메라 stamp와 노드 시계 확인 (11-24 bag: 헤더가 수신보다 0.38 s 이름)
            self.get_logger().warn(f"영상 시각 차이 {t_now - t_img:.2f} s: stamp 확인 필요", throttle_duration_sec=2.0)
        if int(self.get_parameter("pl_side_tag").value):
            pz = np.array([[p[0], p[1], p[2]] for p in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)],
                          dtype=float).reshape(-1, 3)
            pts = pz[:, :2]
            if hasattr(self.F.est, "tags"):
                self.F.est.tags = pz[:, 2]
        else:
            pts = np.array([[p[0], p[1]] for p in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True)],
                           dtype=float).reshape(-1, 2)
        v_set = float(self.get_parameter("v_set").value)
        # 조향 기준 감속: 직전에 낸 조향이 크면 목표 속도부터 낮춘다 (곡률 감속과 함께 둘 중 느린 쪽)
        dmax = self.veh.max_left if self.F.last[0] > 0 else self.veh.max_right
        if abs(self.F.last[0]) > float(self.get_parameter("steer_slow_frac").value) * dmax:
            v_set = min(v_set, float(self.get_parameter("v_steer").value))
        d, v, info = self.F.on_frame(pts, t_img, t_now, self.v_meas, v_set)
        # 엔코더가 없으면 차가 움직인 만큼 차선 위치를 못 옮겨서 코너에서 거의 실패한다 [시뮬 11-25: 40회 중 39회].
        enc_ok = self.t_enc is not None and t_now - self.t_enc < float(self.get_parameter("enc_timeout_s").value)
        if not enc_ok:
            self.get_logger().warn("/encoder/hz 가 안 들어옴: 엔코더 노드(song2 encoder_node)를 켜야 함. 속도 0으로 둠",
                                   throttle_duration_sec=2.0)
            v = 0.0
        if not self.get_parameter("enable").value:
            v = 0.0
        self.t_last_pts = t_now
        bc = float(self.get_parameter("bl_comp").value)
        d_out = float(d)
        if bc > 0.0:
            if abs(d_out - self.bl_prev) > 0.002:
                self.bl_dir = 1.0 if d_out > self.bl_prev else -1.0
            self.bl_prev = d_out
            lp_ = info.get("lp", np.zeros(4))
            if abs(float(lp_[2])) < float(self.get_parameter("bl_comp_k").value):
                d_out += self.bl_dir * bc
                d_out = max(-self.veh.max_right, min(self.veh.max_left, d_out))
        self.pub_d.publish(Float32(data=d_out))
        self.pub_v.publish(Float32(data=float(v)))
        lp = info.get("lp", np.zeros(4))
        self.pub_dbg.publish(Float32MultiArray(data=[float(x) for x in lp] + [float(info.get("k_far", 0.0)),
                                                     float(info.get("Ld", 0.0)), float(MODE_CODE.get(info["mode"], -1)),
                                                     float(self.v_meas), float(v_set)]))

    def watchdog(self):
        if self.now() - self.t_last_pts > float(self.get_parameter("timeout_s").value):
            self.pub_v.publish(Float32(data=0.0))


def main():
    rclpy.init()
    n = LaneFollowNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.pub_v.publish(Float32(data=0.0))
        n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
