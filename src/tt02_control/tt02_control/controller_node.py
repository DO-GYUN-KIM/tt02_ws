"""MissionCmd + LaneInfo (+ Walls) -> drive_auto (AckermannDriveStamped)."""
import math
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool
from tt02_interfaces.msg import LaneInfo, MissionCmd, Walls
from tt02_control.pursuit import RearPursuit


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        p = self.declare_parameter
        self.wheelbase = p('wheelbase_m', 0.257).value       # CAD 대략값
        self.max_steer = p('max_steer_rad', 0.33).value      # 최저속 회전 지름 1.5 m에서 역산 (추정)
        self.steer_gain = p('steer_gain', 1.0).value         # 트랙에서 튜닝: 늦게 꺾이면 키우고, 좌우로 흔들리면 줄인다
        self.lane_hold_s = p('lane_hold_s', 0.4).value       # 차선을 잠깐 놓쳐도 마지막 값으로 버티는 시간
        self.use_mission = p('use_mission', True).value      # false면 mission 없이 cruise_speed_mps로 차선만 따라감
        self.cruise_speed = p('cruise_speed_mps', 0.5).value
        self.k_wall = p('wall_gain', 1.5).value
        # 조향 방식. stanley: 가까운 지점(lane lookahead_m)의 횡오차+방향으로 선을 차 밑에 붙들어 둔다 (10-15).
        # pure_pursuit: 미리보기 한 점을 향함 (이전 방식, 선이 바퀴 밖으로 나가는 일이 잦았음)
        # pursuit_rear (10-21): 뒷축 기준 pure pursuit + 지연 예측 + 저역통과 (tt02_control/pursuit.py).
        #   10-20 오프라인 시뮬에서 선이 차 중심 ±4 cm 안에 있는 시간 50% -> 82% (상대 비교, 트랙 미측정). 실주행 미검증
        self.steer_mode = p('steer_mode', 'stanley').value
        self.k_lat = p('stanley_k_lateral', 2.0).value       # 횡오차 10 cm -> atan(0.2) = 0.20 rad
        self.k_head = p('stanley_k_heading', 0.3).value
        self.k_ff = p('stanley_k_curv_ff', 0.3).value        # 곡률 앞먹임 비율 (0이면 끔)
        # 10-19: 횡오차를 미리보기 지점이 아니라 앞바퀴 축에서 잼 (선 곡선을 축까지 연장).
        # 미리보기 지점만 맞추면 커브에서 차체가 곡률 x 거리^2 / 2 만큼 안쪽으로 파고듦 (직선은 차이 없음)
        self.at_axle = p('stanley_at_axle', True).value
        self.axle_behind = p('front_axle_behind_bumper_m', 0.06).value   # 앞범퍼->앞바퀴 축 (사용자 실측 약 60 mm, 10-19)
        # pursuit_rear 계수 [시뮬 기준, 트랙 튜닝 전]. 목표 거리 L_d = a + b x 속도(이름표). 조향 한계에 자주 닿으면 a를 줄인다
        self.pursuit = RearPursuit(
            wheelbase=self.wheelbase, axle_behind_bumper=self.axle_behind, max_steer=self.max_steer,
            lookahead_a=p('pursuit_lookahead_a_m', 0.3).value,
            lookahead_b=p('pursuit_lookahead_b_s', 0.5).value,
            delay_s=p('pursuit_delay_s', 0.08).value,           # 카메라 노출~제어까지 지연 추정 (처리 14~16 ms 실측 + 나머지 가정). 0이면 예측 끔
            lowpass=p('pursuit_lowpass', 0.5).value,            # 명령 저역통과 계수 (1이면 끔)
            curv_scale=p('pursuit_curv_scale', 2.0).value,      # lane 곡률(2차식)이 실제의 약 2배 [시뮬] -> 나눔. 원 맞춤으로 바꾸면 1.0
            servo_tau_s=p('pursuit_servo_tau_s', 0.06).value)   # 지연 예측용 서보 1차 지연 [가정]
        # 코너/직선 2상태: |곡률|이 enter를 넘으면 즉시 코너(최저속), exit 아래로 exit_hold_s 유지되면 직선(cruise).
        # 직선 복귀 후 가속은 drive의 throttle_ramp_us_per_s가 천천히, 감속은 즉시
        self.corner_enter = p('corner_enter_curv', 1.0).value
        self.corner_exit = p('corner_exit_curv', 0.6).value
        self.corner_exit_hold = p('corner_exit_hold_s', 0.3).value
        self.corner_enter_hold = p('corner_enter_hold_s', 0.1).value   # 한 프레임짜리 곡률 튐 무시
        self.curv_alpha = p('curvature_alpha', 0.3).value              # 곡률 지수평균 (1이면 평균 안 함)
        # lane은 점이 4개 미만이면 직선으로 맞춰 곡률을 정확히 0.0으로 보냄 (10-19 bag: 유효 프레임의 12~20%).
        # 이 0.0은 코너 판정 평균에 넣지 않고 직전 평균 유지, 이 시간 넘게 이어지면 0을 받아들임 (10-19 오프라인 비교)
        self.curv_zero_hold = p('curvature_zero_hold_s', 0.5).value
        self.zero_t = None
        self.min_speed = p('min_speed_mps', 0.5).value
        # 속도 방식 (10-19): curvature_linear = 곡률 평균이 speed_k_lo 이하면 명목 속도, speed_k_hi 이상이면 min_speed,
        # 사이는 직선 보간 (가속 램프·µs 표는 drive). corner_state = 코너/직선 2상태 (corner_enter/exit)
        self.speed_mode = p('speed_mode', 'curvature_linear').value
        self.speed_k_lo = p('speed_k_lo', 0.5).value
        self.speed_k_hi = p('speed_k_hi', 1.3).value
        # 차선 변경 (10-19): lane이 따라가는 흰선을 바꾸면(own_line 변화) 목표 위치를 트랙 중앙 기준으로
        # 옛 선 -> 새 선까지 이 시간 동안 S자(smoothstep)로 옮긴다. 그동안 최저속, 코너 감속 판정은 쉰다.
        # 엔코더가 없어 거리 대신 시간. 끝까지 꺾어도 30 cm 옮기는 데 전방 약 0.9 m 필요 (회전 지름 1.5 m에서 추정)
        # 0이면 한 번에 바꿈. 10-19 직선 시뮬(지연 0.1 s): 0 -> 약 1.1 m, 0.6 s -> 1.2~1.6 m에 새 선 ±2 cm 안착, 둘 다 지나침 없음
        self.lc_s = p('lane_change_s', 0.6).value
        self.lc = None                                       # 진행 중인 차선 변경 (시작 시각, 시작 오프셋, 끝 오프셋)
        self.own_prev = 0
        self.off_prev = 0.0                                  # 직전 프레임 따라가던 선의 트랙 중앙 기준 위치 (m)
        self.lane = None
        self.lane_t = None
        self.walls = None
        self.cmd = MissionCmd()
        self.in_corner = False
        self.calm_t = None                                   # |곡률| < exit 이 시작된 시각
        self.sharp_t = None                                  # |곡률| > enter 가 시작된 시각
        self.k_avg = None
        self.k_sig = 0.0                                     # 부호 있는 곡률 평균 (앞먹임용)
        self.create_subscription(LaneInfo, 'perception/lane', self.on_lane, 10)
        self.create_subscription(Walls, 'lidar/walls', lambda m: setattr(self, 'walls', m), 10)
        self.create_subscription(MissionCmd, 'mission/cmd', lambda m: setattr(self, 'cmd', m), 10)
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive_auto', 10)
        self.corner_pub = self.create_publisher(Bool, 'control/in_corner', 10)   # mission: 회피는 직선에서만
        self.create_timer(0.033, self.tick)

    def on_lane(self, msg):
        if not msg.valid:
            return
        now = self.get_clock().now()
        if msg.own_line != 0:
            off = msg.lateral_m - msg.centre_lateral_m
            if self.own_prev != 0 and msg.own_line != self.own_prev:
                d = self.lc_offset(now)                      # 변경 도중 또 바뀌면 지금 목표 위치에서 다시 시작
                self.lc = (now, self.off_prev if d is None else d, off)
                self.get_logger().info('차선 변경 %+d -> %+d (%.2f s)' % (self.own_prev, msg.own_line, self.lc_s))
            self.own_prev, self.off_prev = msg.own_line, off
        self.lane, self.lane_t = msg, now

    def lc_offset(self, now):
        """진행 중인 차선 변경의 목표 위치(트랙 중앙 기준, m). 변경 중이 아니면 None."""
        if self.lc is None:
            return None
        t0, a, b = self.lc
        u = (now - t0).nanoseconds * 1e-9 / max(self.lc_s, 1e-3)
        if u >= 1.0:
            self.lc = None
            return None
        return a + (b - a) * u * u * (3.0 - 2.0 * u)

    def lane_ok(self):
        if self.lane_t is None:
            return False
        return (self.get_clock().now() - self.lane_t).nanoseconds * 1e-9 < self.lane_hold_s

    def steer_lane(self, lane):
        if self.steer_mode == 'pursuit_rear':
            # 차선 변경 중엔 목표 횡위치(lateral)가 옮겨 가므로 그 값으로 선 모델을 세움. 속도는 mission/cruise 이름표
            return self.pursuit.step(self.lateral(lane), lane.heading_rad, lane.curvature, lane.lookahead_m,
                                     max(self.cmd.speed_mps, self.min_speed), 0.033)
        if self.steer_mode != 'stanley':
            return self.pure_pursuit(lane)
        self.k_sig += self.curv_alpha * (lane.curvature - self.k_sig)
        return (self.k_head * lane.heading_rad + math.atan(self.k_lat * self.lateral_at_axle(lane, self.lateral(lane)))
                + self.k_ff * math.atan(self.wheelbase * self.k_sig))

    def lateral(self, lane):
        """따라갈 횡위치. 평소엔 흰선 그대로, 차선 변경 중엔 트랙 중앙 + 옮겨 가는 목표 위치."""
        d = self.lc_offset(self.get_clock().now())
        return lane.lateral_m if d is None else lane.centre_lateral_m + d

    def lateral_at_axle(self, lane, lateral):
        if not self.at_axle:
            return lateral
        # 원 위를 앞바퀴가 선 따라 돌 때 미리보기 지점의 선은 곡률 x d^2 / 2 만큼 안쪽에 보임 -> 그만큼 빼서 0을 맞춤.
        # 곡률은 평균값(k_sig) 사용. 10-19 1차 시도(접선까지 연장)는 방향 항이 커져 좌우로 흔들림 (전환 0.15 -> 0.96/s)
        d = lane.lookahead_m + self.axle_behind
        return lateral - 0.5 * self.k_sig * d * d

    def pure_pursuit(self, lane):
        lat = self.lateral(lane)
        ld = math.hypot(lane.lookahead_m, lat)
        alpha = math.atan2(lat, lane.lookahead_m)
        return self.steer_gain * math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)

    def tick(self):
        out = AckermannDriveStamped()
        if not self.use_mission:
            self.cmd = MissionCmd(speed_mps=self.cruise_speed)
        if self.cmd.stop:
            out.drive.speed = 0.0
            out.drive.jerk = -1.0                    # drive에 브레이크 요청 (표 실측 전엔 중립)
            self.pub.publish(out)
            return
        steer = 0.0
        lane_ok = self.lane_ok()
        if self.cmd.wall_follow and self.walls and self.walls.left_valid and self.walls.right_valid:
            steer = self.k_wall * (self.walls.left_m - self.walls.right_m)   # 중앙 유지
            if lane_ok:
                steer = 0.5 * steer + 0.5 * self.steer_lane(self.lane)
        elif lane_ok:
            steer = self.steer_lane(self.lane)
        else:
            out.drive.speed = 0.0                    # 차선도 벽도 lane_hold_s 넘게 없으면 정지 (보수적)
            self.pub.publish(out)
            return
        steer = max(-self.max_steer, min(self.max_steer, steer))
        speed = self.cmd.speed_mps
        # 코너 판정(in_corner)은 속도 방식과 상관없이 갱신: mission이 회피를 직선에서만 시작하는 데 씀 (10-20 합치기).
        # 차선 변경 중에는 곡률이 튀므로 판정을 쉰다 (869921e와 같음)
        k = self.smooth_curv() if lane_ok and self.lc is None else None
        if k is not None:
            self.corner(k)
        if self.lc is not None:
            speed = self.min_speed
        elif k is not None and self.speed_mode == 'curvature_linear':
            speed = self.curv_speed(k, speed)
        elif k is not None and self.in_corner:
            speed = self.min_speed
        self.corner_pub.publish(Bool(data=self.in_corner))
        out.drive.steering_angle = steer
        out.drive.speed = max(speed, self.min_speed) if speed > 0 else 0.0
        self.pub.publish(out)

    def curv_speed(self, k, speed):
        """곡률 평균 k에 따라 speed(명목)에서 min_speed까지 직선으로 낮춘다. speed가 min 이하이면 그대로."""
        if speed <= self.min_speed:
            return speed
        u = (k - self.speed_k_lo) / max(self.speed_k_hi - self.speed_k_lo, 1e-3)
        u = min(1.0, max(0.0, u))
        return speed + (self.min_speed - speed) * u

    def smooth_curv(self):
        k = abs(self.lane.curvature)
        if k == 0.0 and self.k_avg is not None:
            now = self.get_clock().now()
            self.zero_t = now if self.zero_t is None else self.zero_t
            if (now - self.zero_t).nanoseconds * 1e-9 < self.curv_zero_hold:
                return self.k_avg
        elif k != 0.0:
            self.zero_t = None
        self.k_avg = k if self.k_avg is None else self.k_avg + self.curv_alpha * (k - self.k_avg)
        return self.k_avg

    def corner(self, k):
        now = self.get_clock().now()
        if k > self.corner_enter:
            self.calm_t = None
            if self.sharp_t is None:
                self.sharp_t = now
            if (now - self.sharp_t).nanoseconds * 1e-9 >= self.corner_enter_hold:
                self.in_corner = True
            return self.in_corner
        self.sharp_t = None
        if k < self.corner_exit:
            if self.calm_t is None:
                self.calm_t = now
            elif (now - self.calm_t).nanoseconds * 1e-9 >= self.corner_exit_hold:
                self.in_corner = False
        else:
            self.calm_t = None
        return self.in_corner


def main():
    rclpy.init()
    rclpy.spin(Controller())
