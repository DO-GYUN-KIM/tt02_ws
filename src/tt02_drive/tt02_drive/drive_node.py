"""/drive (AckermannDriveStamped) -> 조향 µs, 스로틀 µs.

- 명령이 timeout 동안 없으면 중립
- 전진<->후진 전환 시 neutral_hold_s 동안 중립 경유
- 출발은 최저속(throttle_us[1])으로 바로, 그 위에서 올릴 때만 throttle_ramp_us_per_s로 제한 (감속은 즉시).
  정지·타임아웃·후진 요청은 즉시 중립. teleop_us의 µs 직접 지정은 제외
- 프로세스 하나만 출력하도록 파일 락 (중복 출력 프로세스 방지)
- speed_loop:=true 이면 속도 명령(0.5=저속, 1.0=고속 이름표)을 speed_hz 표로 엔코더 목표 Hz로 바꾸고, encoder/hz를 보면서
  PI+FF로 스로틀 µs를 낸다(전압과 상관없이 같은 속도). 엔코더 메시지가 없거나(노드 죽음) 킥을 해도 엣지가 안 보이면(신호 없음)
  이전처럼 throttle_us 표로 대체한다.
"""
import fcntl
import sys
import numpy as np
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float32MultiArray

from .hardware import JetsonSysfsPwm, Pca9685
from .speed_loop import FFTable, SpeedLoop

LOCK_PATH = '/tmp/tt02_drive.lock'


class DriveNode(Node):
    def __init__(self):
        super().__init__('drive')
        p = self.declare_parameter
        self.dry_run = p('dry_run', True).value
        # 조향: 각도(rad) -> µs 룩업. 기본값은 끝점만 넣은 임시값. 실측 후 교체.
        self.steer_angle = p('steer_angle_rad', [-0.38, 0.0, 0.38]).value   # TODO 실측
        self.steer_us = p('steer_us', [1345.0, 1600.0, 1840.0]).value      # 우, 중앙, 좌 (기록값)
        # 스로틀: 명목 속도(m/s) -> µs 룩업. 실측 전에는 중립만 확실함.
        self.speed_mps = p('speed_mps', [0.0, 0.5, 1.0]).value              # TODO 실측
        self.throttle_us = p('throttle_us', [1560.0, 1560.0, 1560.0]).value  # TODO 실측
        self.neutral_us = p('throttle_neutral_us', 1560.0).value
        self.brake_us = p('throttle_brake_us', 1560.0).value                # TODO 실측 전엔 중립
        self.throttle_max_us = p('throttle_max_us', 1600.0).value           # 안전 상한
        self.timeout_s = p('timeout_s', 0.3).value
        self.neutral_hold_s = p('neutral_hold_s', 0.5).value
        self.ramp_us_per_s = p('throttle_ramp_us_per_s', 0.0).value          # 0이면 제한 없음
        # 엔코더 속도 폐루프 (벤치 loopcar에서 검증한 값)
        self.speed_loop_on = bool(p('speed_loop', False).value)
        self.speed_hz = p('speed_hz', [0.0, 200.0, 350.0]).value            # speed_mps 이름표 -> 목표 Hz
        self.speed_hz_ramp = p('speed_hz_ramp', 100.0).value                # 가속 시 목표 Hz 상승 한도(Hz/s). 감속은 즉시. 0이면 제한 없음
        self.enc_timeout_s = p('encoder_timeout_s', 0.3).value              # 이 시간 엔코더 메시지가 없으면 대체
        self.loop = None
        if self.speed_loop_on:
            table = FFTable(p('ff0', 1806.6).value, p('ffs', 0.3687).value)
            n = table.load(p('ff_table_path', '~/loop_logs/ff_table.txt').value)
            self.loop = SpeedLoop(table, kp=p('speed_kp', 0.6).value, ki=p('speed_ki', 0.6).value,
                                  ilim=p('speed_ilim', 250.0).value, run_min=p('speed_run_min', 1570.0).value,
                                  umin=p('speed_start_us', 1860.0).value, umax=p('speed_umax', 2000.0).value,
                                  ramp=p('speed_slew_us_per_s', 200.0).value, grace=p('speed_kick_grace_s', 0.2).value,
                                  kick_rate=p('speed_kick_us_per_s', 600.0).value, giveup_s=p('speed_giveup_s', 1.5).value)
            self.get_logger().info(f'속도 폐루프 켜짐: FF 표 {n}개 점, speed_hz={list(self.speed_hz)}')
        self.enc_hz, self.enc_t = 0.0, None
        self.enc_moving = False
        self.tgt_prev = 0.0
        self.loop_fallback_logged = False

        self.steer = JetsonSysfsPwm(p('steer_pwm_path', '/sys/class/pwm/pwmchip2/pwm0').value,
                                    p('steer_pwm_hz', 500.0).value, self.dry_run)
        self.throttle = Pca9685(p('pca_bus', 7).value, p('pca_address', 0x40).value,
                                p('pca_channel', 0).value, p('pca_hz', 247.0).value,
                                dry_run=self.dry_run)
        # Pololu 믹서 SEL (물리 pin 32): 기본은 S(Jetson). M(수동)은 정지가 아니다.
        self.sel_manual_us = p('sel_manual_us', 1500.0).value
        self.sel_jetson_us = p('sel_jetson_us', 1900.0).value
        self.sel_mode = p('sel_mode', 'jetson').value                       # 'jetson' | 'manual'
        self.sel_exit_mode = p('sel_exit_mode', 'manual').value             # 종료 시 SEL
        self.sel = JetsonSysfsPwm(p('sel_pwm_path', '/sys/class/pwm/pwmchip3/pwm0').value,
                                  p('sel_pwm_hz', 50.0).value, self.dry_run)
        self.sel.start()
        self.sel.set_us(self._sel_us(self.sel_mode))
        self.steer.start()
        self.throttle.start()

        self.last_cmd = None
        self.last_t = self.get_clock().now()
        self.last_dir = 0
        self.dir_change_t = None
        self.thr_out = self.neutral_us
        self.last_tick = self.get_clock().now()
        self.sub = self.create_subscription(AckermannDriveStamped, 'drive', self.on_cmd, 10)
        self.dbg = self.create_publisher(Float32MultiArray, 'drive/output_us', 10)
        if self.speed_loop_on:
            self.create_subscription(Float32MultiArray, 'encoder/hz', self.on_enc, 10)
            self.loop_dbg = self.create_publisher(Float32MultiArray, 'drive/speed_loop', 10)   # [목표Hz, 측정Hz, 출력µs, ff_off, 적분, 모드(1=폐루프 0=대체)]
        self.timer = self.create_timer(0.02, self.tick)
        self.get_logger().info(f'drive up, dry_run={self.dry_run}')

    def _sel_us(self, mode):
        return self.sel_jetson_us if mode == 'jetson' else self.sel_manual_us

    def on_enc(self, msg):
        self.enc_hz = float(msg.data[0])
        self.enc_moving = len(msg.data) > 1 and float(msg.data[1]) < 0.3
        self.enc_t = self.get_clock().now()

    def enc_fresh(self, now):
        return self.enc_t is not None and (now - self.enc_t).nanoseconds * 1e-9 < self.enc_timeout_s

    def on_cmd(self, msg):
        self.last_cmd = msg.drive
        self.last_t = self.get_clock().now()

    def tick(self):
        now = self.get_clock().now()
        age = (now - self.last_t).nanoseconds * 1e-9
        dt = (now - self.last_tick).nanoseconds * 1e-9
        self.last_tick = now
        direct = False
        loop_used = False
        if self.last_cmd is None or age > self.timeout_s:
            steer_us, thr_us = self.steer_us[1], self.neutral_us
            self._loop_reset()
        else:
            steer_us = float(np.interp(self.last_cmd.steering_angle, self.steer_angle, self.steer_us))
            v = self.last_cmd.speed
            direction = int(np.sign(v))
            if direction != 0 and self.last_dir != 0 and direction != self.last_dir:
                self.dir_change_t = now          # 방향 전환: 중립 경유
            if direction != 0:
                self.last_dir = direction
            if self.dir_change_t is not None and \
                    (now - self.dir_change_t).nanoseconds * 1e-9 < self.neutral_hold_s:
                thr_us = self.neutral_us
                self._loop_reset()
            elif v == 0.0:
                thr_us = self.brake_us if self.last_cmd.jerk < 0 else self.neutral_us  # jerk<0 = 브레이크 요청
                self._loop_reset()
            elif v > 0 and self.last_cmd.acceleration >= self.neutral_us:
                # 스로틀 µs 직접 지정 (teleop_us 측정용): speed>0 이고 acceleration에 µs를 넣어 보낸다.
                # 상한(throttle_max_us), 타임아웃, 방향 전환 중립, mux 우선순위는 표를 쓸 때와 똑같이 적용된다
                thr_us = float(self.last_cmd.acceleration)
                direct = True
            elif v > 0 and self.loop is not None and self.enc_fresh(now) and not self.loop.giveup:
                # 엔코더 속도 폐루프: 속도 이름표 -> 목표 Hz (가속은 speed_hz_ramp로 제한, 출발은 최저속에서 바로, 감속은 즉시)
                tgt = float(np.interp(v, self.speed_mps, self.speed_hz))
                if self.tgt_prev <= 0:
                    self.tgt_prev = min(tgt, float(self.speed_hz[1]))
                if self.speed_hz_ramp > 0 and tgt > self.tgt_prev:
                    tgt = min(tgt, self.tgt_prev + self.speed_hz_ramp * dt)
                self.tgt_prev = tgt
                t_s = now.nanoseconds * 1e-9
                thr_us = self.loop.step(t_s, tgt, self.enc_hz, self.enc_moving)
                loop_used = True
                self.loop_fallback_logged = False
                self.loop_dbg.publish(Float32MultiArray(data=[tgt, self.enc_hz, thr_us, self.loop.ff_off, self.loop.integ, 1.0]))
            elif v > 0:
                if self.loop is not None and not self.loop_fallback_logged:
                    why = '킥을 해도 엔코더 엣지가 안 보임(신호 없음)' if self.loop.giveup else 'encoder/hz 메시지가 없음(encoder_node 확인)'
                    self.get_logger().warn(f'속도 폐루프 대신 throttle_us 표 사용: {why}')
                    self.loop_fallback_logged = True
                thr_us = float(np.interp(v, self.speed_mps, self.throttle_us))
            else:
                thr_us = self.neutral_us          # TODO 후진 표. 지금은 막아 둠
                self._loop_reset()
            thr_us = min(thr_us, self.throttle_max_us)
            if self.ramp_us_per_s > 0 and not direct and not loop_used and thr_us > self.neutral_us:
                base = max(self.thr_out, self.throttle_us[1])     # 출발은 최저속에서 시작
                thr_us = min(thr_us, base + self.ramp_us_per_s * dt)
        self.thr_out = thr_us
        self.steer.set_us(steer_us)
        self.throttle.set_us(thr_us)
        self.dbg.publish(Float32MultiArray(data=[steer_us, thr_us]))

    def _loop_reset(self):
        """속도 명령이 0이거나 끊기면 폐루프 상태를 초기화한다(다음 출발은 처음부터)."""
        if self.loop is not None:
            self.loop.reset()
        self.tgt_prev = 0.0

    def shutdown(self):
        self.throttle.set_us(self.neutral_us)
        self.steer.set_us(self.steer_us[1])
        self.sel.set_us(self._sel_us(self.sel_exit_mode))


def main():
    lock = open(LOCK_PATH, 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('다른 drive 프로세스가 이미 실행 중이다. 종료한다.', file=sys.stderr)
        sys.exit(1)
    rclpy.init()
    node = DriveNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
