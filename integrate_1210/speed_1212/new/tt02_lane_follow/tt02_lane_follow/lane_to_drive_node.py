"""lane_follow 출력 -> 기존 drive 입력(/drive_auto, AckermannDriveStamped) 연결 + 속도 제어. 2026-11-25.

입력
  /lane_follow/steer_rad  std_msgs/Float32  조향각 [rad], + = 왼쪽
  /lane_follow/speed_mps  std_msgs/Float32  목표 속도 [m/s] (0이면 정지)
  /encoder/state          sensor_msgs/JointState (12-08) stamp = 엔코더가 센 시각, position[0] = 누적 카운트  <- 기본
  /encoder/hz             std_msgs/Float32MultiArray [hz, 마지막 에지 후 s, 누적 카운트]  (enc_source: hz 일 때만, 예전 방식)
출력
  /drive_auto             ackermann_msgs/AckermannDriveStamped -> cmd_mux -> /drive -> drive_node(µs 출력)
  /lane_to_drive/state    std_msgs/Float32MultiArray
                          [조향 rad, 스로틀 µs, 목표 v, 엔코더 v, 적분항 µs, 입력 나이 s, 고장코드, 엔코더 Hz(카운트/s),
                           기준 µs, 단계(0 정지 / 1 출발 / 2 주행)]
                          고장코드 0 정상 / 1 조향 입력 끊김 / 2 엔코더 끊김 / 3 스로틀 주는데 안 움직임 / 4 과속 / 5 엔코더 400 Hz 이상(불감대)

속도 제어 (speed_mode: pi)
  스로틀 µs = us_start + kp*(목표-실측) + 적분. us_start는 "바닥에서 겨우 움직이는 µs"로 둔다.
  엔코더 속도 = 0.1 s 카운트 차분 x vehicle.enc_m_per_count (tt02_common.encoder, 12-04).
  12-08: 시간은 '엔코더가 센 시각'(encoder/state stamp). 예전엔 '받은 시각'이라 Jetson 과부하로 메시지가 몰려 들어오면
  속도가 2배까지 튀어 fault 4/5 로 섰다 (143411_fast 1.17 m/s, 174030 2409 카운트/s; 실제 0.6 m/s 근처).
  출발 (11-30): 목표가 0 -> 양수가 되면 us_start(이전 출발 µs-kick_back_us가 더 크면 그 값)부터 kick_rate_us/s로
  올리다가 엔코더 카운트가 move_counts 늘면 그 µs-base_drop_us를 PI 기준(base)으로 기억하고 PI로 넘긴다.
  kick_max_us까지 올려도 stall_s 동안 안 움직이면 고장 3 래치. 주행 중 stall_s 넘게 멈추면 출발 단계로 돌아간다.
  speed_mode: fixed 로 두면 예전처럼 run_throttle_us 한 값만 낸다 (제어 끔).

안전 (상한 µs 대신 '속도'와 '응답'으로 막는다)
  - 엔코더 카운트 속도가 enc_hz_max(1600 카운트/s = 한 상 400 Hz) 이상이면 불감대라 값을 믿을 수 없음 -> 즉시 중립 + 래치.
    (불감대에서는 카운트가 줄어 실제보다 느려 보이고, 그러면 PI가 스로틀을 더 올리는 폭주가 된다)
  - 목표 속도 상한 v_max_cmd, 실측 속도가 v_fault를 넘으면 중립 + 래치 (사람이 다시 켜야 함)
  - 12-08: fault 4/5 는 넘은 상태가 fault_hold_s(기본 = enc_win_s, 겹치지 않는 속도 창 2개 연속) 이상 계속될 때만.
    한 창만 넘은 값은 경고 로그만 남긴다. fault_hold_s: 0 이면 예전처럼 한 번에 정지.
  - 스로틀이 us_start+stall_us 이상인데 enc 속도가 stall_v 아래로 stall_s 넘게 유지되면 중립 + 래치
    (엔코더가 끊기거나 바퀴가 헛돌 때 적분이 µs를 계속 올리는 것을 막는다)
  - 엔코더 메시지가 enc_timeout_s 넘게 없으면 중립 (래치 아님)
  - 적분항 상한 i_max_us, µs 변화 속도 상한 us_rate
  - 조향 입력이 timeout_s 넘게 없으면 아무것도 안 보냄 -> drive_node 타임아웃으로 중립
모든 숫자는 config/lane_test.yaml.
"""
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32, Float32MultiArray
from tt02_common.encoder import EncoderSpeed, Sustained, stamp_s
from tt02_common.ros_vehicle import load_vehicle
from .coast import CoastGate


class LaneToDrive(Node):
    def __init__(self):
        super().__init__("lane_to_drive")
        P = self.declare_parameter
        P("speed_mode", "pi")          # pi = 엔코더로 속도 맞춤 / fixed = run_throttle_us 고정
        P("neutral_us", 1560.0)
        P("run_throttle_us", 1560.0)   # fixed 모드에서 쓰는 µs
        P("us_start", 1640.0)          # 바닥에서 겨우 움직이는 µs [기록 10-14] -> 오늘 4단계에서 확인
        P("kp_us", 120.0)              # µs per (m/s) [가정]
        P("ki_us", 150.0)              # µs per (m/s·s) [가정]
        P("i_max_us", 60.0)            # 적분항 상한 [µs]
        P("us_rate", 100.0)            # µs 변화 속도 상한 [µs/s]
        P("enc_win_s", 0.1)             # 속도 창 [s]. 1 카운트 길이는 vehicle.yaml enc_m_per_count (12-04)
        P("enc_timeout_s", 0.5)
        P("enc_hz_max", 1600.0)        # 카운트/s. 쿼드러처 1600 = 한 상 400 Hz (불감대 시작) [기록 도균 11-25, 계산 11-30]
        P("v_max_cmd", 0.8)            # 목표 속도 상한 [m/s]
        P("v_fault", 1.1)              # 실측이 이보다 빠르면 고장으로 보고 정지 [m/s]
        # 12-08: state = /encoder/state stamp(엔코더가 센 시각)로 속도 계산 / hz = 예전(받은 시각). 되돌릴 때 hz
        P("enc_source", "state")
        # 12-08: fault 4/5 가 걸리려면 넘은 상태가 이만큼 계속돼야 함 [s]. 음수 = enc_win_s 와 같게(속도 창 2개 연속). 0 = 예전(즉시)
        P("fault_hold_s", -1.0)
        P("stall_us", 30.0); P("stall_v", 0.05); P("stall_s", 1.0)
        P("steer_sign", 1.0)
        P("steer_trim_rad", 0.0)
        P("timeout_s", 0.3)
        P("rate_hz", 20.0)             # trigger: timer 일 때만 씀
        # 12-03 도균: steer = /lane_follow/steer_rad 받을 때마다 바로 냄 (출력 Hz = 입력 Hz, 20 Hz 타이머 대기 없음)
        #             timer = 12-03까지 방식 (rate_hz 타이머가 최신 값을 가져감). 되돌릴 때 timer
        P("trigger", "steer")
        # 출발 단계 (11-30, 도균: 엔코더를 보며 올리기)
        P("kick_rate_us", 150.0)      # 출발 때 µs 올리는 속도 [µs/s]
        P("kick_max_us", 2000.0)      # 출발 때 이 µs까지 올림 (= drive throttle_max_us). 여기서 stall_s 더 기다려도 안 움직이면 래치
        P("move_counts", 8.0)         # 출발 뒤 카운트가 이만큼 늘면 '움직임' (쿼드 0.868 mm/카운트 -> 약 7 mm)
        P("base_drop_us", 10.0)       # 움직인 µs에서 이만큼 뺀 값을 PI 기준으로 (구르기 시작하면 덜 필요)
        P("kick_back_us", 30.0)       # 다음 출발은 (기억한 기준 - 이 값)부터 올림
        # 12-10 도균: 목표 속도가 내려가면 스로틀 중립으로 빨리 줄이기 (coast.py). 되돌리기 = coast_enable false
        P("coast_enable", True)
        P("coast_source", "cap")      # cap = 미션 속도 상한(/mission/state[3])이 내려갈 때만 / target = 목표 속도가 내려갈 때 (코너·회피·콘·주차 포함)
        P("coast_on_dv", 0.05)        # 실측이 목표보다 이만큼 넘게 빠르면 중립 [m/s]
        P("coast_off_dv", 0.02)       # 실측 <= 목표 + 이 값이면 PI 로 돌아감 [m/s]
        P("coast_drop_dv", 0.05)      # 최근 coast_drop_win_s 안에 상한(또는 목표)이 이만큼 넘게 내려갔을 때만 (정속 주행 출렁임에는 안 켜짐)
        P("coast_drop_win_s", 1.0)
        P("coast_max_s", 2.0)         # 이보다 길게 중립이면 PI 로 돌아감 (엔코더 이상 대비)
        # 12-12 도균 "선 넘고 나머지 2/3 는 바퀴 안 잠기게 최대한 빨리": 중립(1560, 이 ESC 는 바퀴 잠김) 대신 '바로 내림'.
        #   coast 가 켜질 순간 한 번: PI 기준 µs = max(coast_step_min_us, 지금 µs - coast_step_k x (실측 - 목표)), 적분 0,
        #   그 한 번은 us_rate 안 거치고 바로 냄. 그 뒤는 PI. 0 = 12-10 방식 (중립).
        #   175 µs per m/s = 12-10/11 녹화로 맞춘 정속 µs 기울기. 1715 = 녹화에서 0.2~0.3 m/s 로 달리던 하위 µs (1711~1719)
        P("coast_step_k", 0.0)
        P("coast_step_min_us", 1715.0)
        g = self.g
        self.veh = load_vehicle(self)
        self.spd = EncoderSpeed(self.veh.enc_m_per_count, g("enc_win_s"))
        hold = g("fault_hold_s"); hold = g("enc_win_s") if hold < 0 else hold
        self.over_v = Sustained(hold); self.over_hz = Sustained(hold)
        self.trip_v = False; self.trip_hz = False
        self.use_state = self.get_parameter("enc_source").value == "state"
        self.d = None; self.t_d = None
        self.v_tgt = 0.0; self.v_enc = 0.0; self.t_enc = None
        self.i_us = 0.0; self.us_out = g("neutral_us")
        self.t_stall = None; self.fault = 0
        self.c_now = None                     # 최근 누적 카운트
        self.phase = 0                        # 0 정지 / 1 출발 / 2 주행
        self.base_us = g("us_start")          # PI 기준 µs (출발 때 찾은 값으로 바뀜)
        self.us_kick = g("us_start"); self.c_kick0 = None
        self.step_now = False                 # 12-12 바로 내림: 이번 주기 us_rate 건너뜀
        self.step_keep = None                 # 12-12 (바로 내림 전 기준 µs, 그때 목표). 목표가 다시 오르면 기준 되돌림
        self.coast = CoastGate(bool(self.get_parameter("coast_enable").value), g("coast_on_dv"), g("coast_off_dv"),
                               g("coast_drop_dv"), g("coast_drop_win_s"), g("coast_max_s"))
        self.coast_cap = self.get_parameter("coast_source").value == "cap"
        if self.coast_cap:
            self.create_subscription(Float32MultiArray, "/mission/state", self.on_mission, 10)
        self.create_subscription(Float32, "/lane_follow/steer_rad", self.on_d, 10)
        self.create_subscription(Float32, "/lane_follow/speed_mps", self.on_v, 10)
        if self.use_state:
            self.create_subscription(JointState, "/encoder/state", self.on_state, 50)
        else:
            self.create_subscription(Float32MultiArray, "/encoder/hz", self.on_enc, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, "drive_auto", 10)
        self.pub_state = self.create_publisher(Float32MultiArray, "/lane_to_drive/state", 10)
        self.dt = 1.0 / g("rate_hz")
        self.event = self.get_parameter("trigger").value == "steer"
        self.t_tick = None
        if self.event:
            self.create_timer(0.1, self.watchdog)    # 조향 입력이 끊겼을 때 상태(고장 1)만 냄. 명령은 안 보냄 -> drive 타임아웃 중립
        else:
            self.create_timer(self.dt, self.tick)
        self.get_logger().info(f"lane_to_drive 시작: mode={self.get_parameter('speed_mode').value}, "
                               f"us_start={g('us_start')}, v_fault={g('v_fault')}, "
                               f"enc_source={self.get_parameter('enc_source').value}, fault_hold_s={hold}")

    def g(self, n):
        return float(self.get_parameter(n).value)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_d(self, m):
        self.d = float(m.data); self.t_d = self.now()
        if self.event:
            self.tick()

    def watchdog(self):
        if self.t_d is not None and self.now() - self.t_d > self.g("timeout_s"):
            self.tick()                              # tick 의 타임아웃 쪽만 탐

    def on_v(self, m):
        self.v_tgt = min(float(m.data), self.g("v_max_cmd"))
        if not self.coast_cap:
            self.coast.note_target(self.now(), self.v_tgt)

    def on_mission(self, m):                        # 12-10 coast_source: cap. [3] = 속도 상한 (-1 없음)
        if len(m.data) > 3:
            cap = float(m.data[3])
            self.coast.note_target(self.now(), self.g("v_max_cmd") if cap < 0 else min(cap, self.g("v_max_cmd")))

    def on_enc(self, m):                            # 예전 방식 (enc_source: hz): 받은 시각으로 계산
        if len(m.data) >= 3:
            self.t_enc = self.now()
            self.c_now = float(m.data[2])
            self.v_enc = self.spd.update(self.c_now, self.t_enc)
            if self.spd.fresh:
                self.check_over(self.t_enc)

    def on_state(self, m):                          # 12-08 기본: 엔코더가 센 시각으로 계산
        if len(m.position) >= 1:
            self.t_enc = self.now()                     # 끊김 판정(enc_timeout_s)은 받은 시각으로
            self.c_now = float(m.position[0])
            ts = stamp_s(m.header)
            self.v_enc = self.spd.update(self.c_now, ts)
            if self.spd.fresh:
                self.check_over(ts)

    def check_over(self, ts):
        """속도 창이 새로 끝날 때마다 과속·불감대 판정. 계속 넘을 때만 trip."""
        hz_max, v_f = self.g("enc_hz_max"), self.g("v_fault")
        ov_hz = self.spd.hz >= hz_max
        ov_v = v_f > 0 and self.v_enc > v_f
        if (ov_hz or ov_v) and self.fault == 0 and not (self.trip_hz or self.trip_v):
            self.get_logger().warn(f"엔코더 한 창 넘음: {self.v_enc:.2f} m/s, {self.spd.hz:.0f} 카운트/s (계속되면 정지)",
                                   throttle_duration_sec=1.0)
        self.trip_hz = self.trip_hz or self.over_hz.update(ov_hz, ts)
        self.trip_v = self.trip_v or self.over_v.update(ov_v, ts)

    def latch(self, code, why):
        if self.fault == 0:
            self.get_logger().error(f"정지(래치): {why}. 노드를 다시 켜야 풀린다")
        self.fault = code
        self.i_us = 0.0

    def throttle_us(self, t):
        """목표 속도 -> 스로틀 µs. 정지면 중립."""
        neutral = self.g("neutral_us")
        if self.fault in (3, 4, 5):           # 12-10: 2(엔코더 끊김)는 래치 아님 -> 돌아오면 아래에서 풀림 (예전엔 여기서 막혀 영구 정지)
            return neutral
        if self.trip_hz:
            self.latch(5, f"엔코더 {self.spd.hz:.0f} 카운트/s >= {self.g('enc_hz_max'):.0f} 가 계속됨 (불감대, 값을 믿을 수 없음)")
            return neutral
        if self.trip_v:
            self.latch(4, f"실측 속도 {self.v_enc:.2f} m/s > v_fault 가 계속됨"); return neutral
        if self.get_parameter("speed_mode").value != "pi":
            return self.g("run_throttle_us") if self.v_tgt > 0.0 else neutral
        if self.v_tgt <= 0.0:
            if self.step_keep is not None:      # 12-12: 정지면 바로 내림 전 기준 µs 로 (다음 출발 µs 가 낮아지지 않게)
                self.base_us = max(self.base_us, self.step_keep[0]); self.step_keep = None
            self.i_us = 0.0; self.t_stall = None; self.phase = 0; self.coast.reset()
            return neutral
        if self.t_enc is None or t - self.t_enc > self.g("enc_timeout_s") or self.c_now is None:
            if self.fault != 2:
                self.get_logger().warn(f"엔코더 끊김(>{self.g('enc_timeout_s'):.1f} s): 중립으로 둠. 돌아오면 출발 단계부터 다시")
            self.i_us = 0.0; self.fault = 2; self.phase = 0
            return neutral                      # 엔코더 끊김: 래치 아님, 돌아오면 다시 감 (출발부터)
        self.fault = 0
        if self.phase == 0:                     # 출발 시작
            self.start_kick(max(self.g("us_start"), self.base_us - self.g("kick_back_us")))
        if self.phase == 1:                     # 출발: 엔코더가 움직임을 볼 때까지 µs를 올림
            if self.c_now - self.c_kick0 >= self.g("move_counts"):
                self.base_us = max(self.g("us_start"), self.us_kick - self.g("base_drop_us"))
                self.get_logger().info(f"출발 확인: {self.us_kick:.0f} µs에서 움직임 -> PI 기준 {self.base_us:.0f} µs")
                self.phase = 2; self.i_us = 0.0; self.t_stall = None
            else:
                self.us_kick = min(self.g("kick_max_us"), self.us_kick + self.g("kick_rate_us") * self.dt)
                if self.us_kick >= self.g("kick_max_us"):
                    self.t_stall = t if self.t_stall is None else self.t_stall
                    if t - self.t_stall > self.g("stall_s"):
                        self.phase = 0
                        self.latch(3, f"{self.g('kick_max_us'):.0f} µs까지 올려도 엔코더가 안 움직임"); return neutral
                return self.us_kick
        # 12-10 목표가 내려갔는데 실측이 빠르면 중립 (주행 단계에서만). 끝나면 적분 0 에서 PI 로
        if self.coast.update(t, self.v_tgt, self.v_enc):
            self.i_us = 0.0; self.t_stall = None
            k = self.g("coast_step_k")
            if k <= 0.0:
                return neutral
            # 12-12 바로 내림: 기준 µs 를 새 목표의 정속 µs 쪽으로 한 번에 옮기고 PI 로 (중립 안 씀)
            if self.step_keep is None:
                self.step_keep = (self.base_us, self.v_tgt)
            else:
                self.step_keep = (self.step_keep[0], self.v_tgt)
            self.base_us = max(self.g("coast_step_min_us"), min(self.base_us, self.us_out - k * (self.v_enc - self.v_tgt)))
            # 적분이 비례항(kp x e, e < 0)을 상쇄해 첫 µs = 새 기준 µs (적분 0 이면 1715 까지 떨어져 목표보다 0.1 m/s 처짐, 학교컴 모의 12-12)
            im = self.g("i_max_us")
            self.i_us = max(-im, min(im, self.g("kp_us") * (self.v_enc - self.v_tgt)))
            self.coast.reset(); self.step_now = True
            self.get_logger().info(f"바로 내림: 목표 {self.v_tgt:.2f}, 실측 {self.v_enc:.2f} m/s -> PI 기준 {self.base_us:.0f} µs")
        if self.step_keep is not None and self.v_tgt > self.step_keep[1] + 0.05:
            self.base_us = max(self.base_us, self.step_keep[0]); self.step_keep = None   # 서행 끝 (상한 풀림): 기준 µs 되돌림
        e = self.v_tgt - self.v_enc
        self.i_us += self.g("ki_us") * e * self.dt
        self.i_us = max(-self.g("i_max_us"), min(self.g("i_max_us"), self.i_us))
        us = self.base_us + self.g("kp_us") * e + self.i_us
        if self.step_keep is not None:
            us = max(us, self.g("coast_step_min_us"))   # 12-12: 서행 중엔 녹화로 확인된 µs (1715) 아래로 안 내림
        us = max(self.g("neutral_us"), us)
        # 주행 중 멈춤 (바퀴가 섰음): 래치하지 않고 지금 µs부터 다시 출발 단계로
        if self.v_enc < self.g("stall_v"):
            self.t_stall = t if self.t_stall is None else self.t_stall
            if t - self.t_stall > self.g("stall_s"):
                self.get_logger().warn("주행 중 1 s 넘게 멈춤 -> 출발 단계로 다시")
                self.start_kick(max(us, self.g("us_start")))
                return self.us_kick
        else:
            self.t_stall = None
        return us

    def start_kick(self, us0):
        self.phase = 1; self.us_kick = us0; self.c_kick0 = self.c_now
        self.i_us = 0.0; self.t_stall = None

    def tick(self):
        t = self.now()
        if self.t_d is None:
            return
        age = t - self.t_d
        if age > self.g("timeout_s"):
            self.i_us = 0.0; self.t_stall = None
            self.phase = 0
            self.pub_state.publish(Float32MultiArray(
                data=[0.0, 0.0, self.v_tgt, self.v_enc, self.i_us, float(age), 1.0, self.spd.hz,
                      float(self.base_us), 0.0]))
            return                                   # 안 보냄 -> drive_node 타임아웃 -> 중립
        if self.event:                               # 적분·출발 올림·µs 변화 한계에 쓰는 dt = 실제 간격 (5~100 ms로 자름)
            self.dt = 1.0 / self.g("rate_hz") if self.t_tick is None else min(0.1, max(0.005, t - self.t_tick))
            self.t_tick = t
        us = self.throttle_us(t)
        rate = self.g("us_rate") * self.dt
        if us <= self.g("neutral_us"):
            self.us_out = us                         # 중립으로 내릴 때는 바로
        elif self.step_now:
            self.us_out = us; self.step_now = False  # 12-12 바로 내림: 한 번은 us_rate 안 거침
        elif self.coast.just_off:
            self.us_out = us                         # 12-10 중립 감속 끝: PI 값으로 바로 (us_start 부터 올리면 목표 밑으로 더 떨어짐)
        elif self.phase == 1:
            self.us_out = us                         # 출발 단계는 kick_rate_us로 이미 제한됨
        else:
            if self.us_out <= self.g("neutral_us"):
                self.us_out = min(us, self.g("us_start"))   # 출발은 최저 µs로 바로 (1차 drive 방식과 같음)
            self.us_out += max(-rate, min(rate, us - self.us_out))
        steer = self.g("steer_sign") * self.d + self.g("steer_trim_rad")
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = steer
        if self.us_out > self.g("neutral_us"):
            msg.drive.speed = 0.5                    # 0보다 크기만 하면 됨 (µs 직접 지정 방식)
            msg.drive.acceleration = self.us_out
        else:
            msg.drive.speed = 0.0
        self.pub.publish(msg)
        self.pub_state.publish(Float32MultiArray(
            data=[float(steer), float(self.us_out), float(self.v_tgt), float(self.v_enc),
                  float(self.i_us), float(age), float(self.fault), float(self.spd.hz),
                  float(self.base_us), float(self.phase)]))


def main():
    rclpy.init()
    n = LaneToDrive()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
