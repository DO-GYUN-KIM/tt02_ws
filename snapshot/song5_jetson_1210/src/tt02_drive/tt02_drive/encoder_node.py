"""엔코더 한 상 -> 주파수 (Hz). 커널 GPIO uAPI v2를 직접 쓴다(libgpiod 불필요).

- 발행: encoder/hz (Float32MultiArray) = [hz, 마지막 엣지 이후 경과(s), 카운트(한 상: 상승 엣지 수, 쿼드러처: 4X 위치·부호 있음)]. 50 Hz
- 12-08 추가 발행: encoder/state (sensor_msgs/JointState). header.stamp = 이 노드가 카운트를 읽은 시각(ROS 시계),
  name ['drive_count'], position [누적 카운트], velocity [에지 Hz]. 받는 쪽은 받은 시각이 아니라 이 stamp 로 속도를 계산한다
  (Jetson 이 바쁘면 메시지가 몰려 들어와 받은 시각 기준 속도가 튐). encoder/hz 는 예전 그대로 둔다(drive_node, 녹화 호환).
- 핀: line = A상(기본 물리 31번 = line 106). line_b를 주면(예: 물리 7번 = line 144) 두 상 쿼드러처로 읽는다(방향, 4X, 잡음 엣지 거절)
  29번(line 105)은 선이 약해서 쓰지 않는다 (2026-11-19 오실로스코프 비교)
- GPIO를 못 열면(다른 프로세스가 점유 등) 에러를 남기고 종료한다. drive_node는 메시지가 없으면 열린 루프 표로 대체한다.
"""
import ctypes
import fcntl
import os
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray

from .speed_loop import FreqEstimator, QuadDecoder

# linux/gpio.h v2 (커널 6.8 / aarch64에서 sizeof 확인: request 592, config 272, event 48)
GPIO_V2_GET_LINE_IOCTL = 0xC250B407
FLAG_INPUT = 4
FLAG_EDGE_RISING = 16
FLAG_EDGE_FALLING = 32
GPIO_V2_LINE_GET_VALUES_IOCTL = 0xC010B40E
FLAG_BIAS_PULL_UP = 256
EVENT_RISING_EDGE = 1


class LineAttr(ctypes.Structure):
    _fields_ = [('id', ctypes.c_uint32), ('padding', ctypes.c_uint32), ('value', ctypes.c_uint64)]


class LineConfigAttr(ctypes.Structure):
    _fields_ = [('attr', LineAttr), ('mask', ctypes.c_uint64)]


class LineConfig(ctypes.Structure):
    _fields_ = [('flags', ctypes.c_uint64), ('num_attrs', ctypes.c_uint32), ('padding', ctypes.c_uint32 * 5),
                ('attrs', LineConfigAttr * 10)]


class LineRequest(ctypes.Structure):
    _fields_ = [('offsets', ctypes.c_uint32 * 64), ('consumer', ctypes.c_char * 32), ('config', LineConfig),
                ('num_lines', ctypes.c_uint32), ('event_buffer_size', ctypes.c_uint32),
                ('padding', ctypes.c_uint32 * 5), ('fd', ctypes.c_int32)]


class LineEvent(ctypes.Structure):
    _fields_ = [('timestamp_ns', ctypes.c_uint64), ('id', ctypes.c_uint32), ('offset', ctypes.c_uint32),
                ('seqno', ctypes.c_uint32), ('line_seqno', ctypes.c_uint32), ('padding', ctypes.c_uint32 * 6)]


class LineValues(ctypes.Structure):
    _fields_ = [('bits', ctypes.c_uint64), ('mask', ctypes.c_uint64)]


assert ctypes.sizeof(LineRequest) == 592 and ctypes.sizeof(LineEvent) == 48 and ctypes.sizeof(LineValues) == 16


class EncoderNode(Node):
    def __init__(self):
        super().__init__('encoder')
        p = self.declare_parameter
        self.chip = p('gpiochip', '/dev/gpiochip0').value
        self.line = int(p('line', 106).value)
        self.line_b = int(p('line_b', 144).value)           # 11-30 새 모터부터 2상 고정(물리 7번 = line 144). -1이면 한 상 모드
        self.direction = int(p('direction', 1).value)       # 쿼드러처에서 전진이 음수로 세지면 -1
        self.pullup = bool(p('pullup', False).value)
        self.quad = self.line_b >= 0
        self.est = FreqEstimator()
        self.qd = None
        self.lock = threading.Lock()
        self.edges = 0
        self.lost = 0
        self.fd = self._open_line()
        self.pub = self.create_publisher(Float32MultiArray, 'encoder/hz', 10)
        self.pub_state = self.create_publisher(JointState, 'encoder/state', 10)
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()
        self.timer = self.create_timer(0.02, self.tick)
        if self.quad:
            self.get_logger().info(f'encoder up (쿼드러처): A line {self.line}, B line {self.line_b}, 시작 상태 A={self.qd.a} B={self.qd.b}')
        else:
            self.get_logger().info(f'encoder up (한 상): {self.chip} line {self.line}')

    def _open_line(self):
        chip = os.open(self.chip, os.O_RDONLY)
        req = LineRequest()
        req.offsets[0] = self.line
        req.num_lines = 1
        if self.quad:
            req.offsets[1] = self.line_b
            req.num_lines = 2
        req.consumer = b'tt02_encoder'
        req.event_buffer_size = 1024
        req.config.flags = FLAG_INPUT | FLAG_EDGE_RISING | (FLAG_EDGE_FALLING if self.quad else 0) | \
            (FLAG_BIAS_PULL_UP if self.pullup else 0)
        try:
            fcntl.ioctl(chip, GPIO_V2_GET_LINE_IOCTL, req)
        finally:
            os.close(chip)
        if self.quad:                                       # 시작 상태(A, B 레벨)
            lv = LineValues(0, 3)
            fcntl.ioctl(req.fd, GPIO_V2_LINE_GET_VALUES_IOCTL, lv)
            self.qd = QuadDecoder(self.line, lv.bits & 1, (lv.bits >> 1) & 1, self.direction)
        return req.fd

    def _reader(self):
        size = ctypes.sizeof(LineEvent)
        last_seq = 0
        while rclpy.ok():
            try:
                buf = os.read(self.fd, size * 32)
            except OSError:
                break
            now = time.monotonic()
            for k in range(len(buf) // size):
                ev = LineEvent.from_buffer_copy(buf, k * size)
                with self.lock:
                    sq = ev.seqno if self.quad else ev.line_seqno
                    if last_seq and sq > last_seq + 1:
                        self.lost += sq - last_seq - 1
                    last_seq = sq
                    if self.quad:
                        self.qd.event(ev.offset, ev.id == EVENT_RISING_EDGE, ev.timestamp_ns, now)
                    elif ev.id == EVENT_RISING_EDGE:
                        self.est.rise(ev.timestamp_ns, now)
                        self.edges += 1

    def tick(self):
        if not self.thread.is_alive():           # 12-10: 읽기 스레드가 죽으면 멈춘 카운트를 새 시각으로 내지 않음 (받는 쪽이 끊김 -> 중립)
            self.get_logger().error('엔코더 읽기 스레드 종료: 발행 중단 (노드를 다시 켜야 함)', throttle_duration_sec=2.0)
            return
        with self.lock:
            stamp = self.get_clock().now()          # 카운트를 읽는 순간의 시각 (이 값과 카운트가 한 쌍)
            now = time.monotonic()
            src = self.qd if self.quad else self.est
            hz = src.freq(now)
            age = 99.0 if src.last_edge_s is None else now - src.last_edge_s
            edges = self.qd.count if self.quad else self.edges
        self.pub.publish(Float32MultiArray(data=[float(hz), float(age), float(edges)]))
        js = JointState()
        js.header.stamp = stamp.to_msg()
        js.header.frame_id = 'encoder'
        js.name = ['drive_count']
        js.position = [float(edges)]
        js.velocity = [float(hz)]
        self.pub_state.publish(js)


def main():
    rclpy.init()
    try:
        node = EncoderNode()
    except OSError as e:
        print(f'엔코더 GPIO를 열 수 없다: {e} (loopcar/enc/encscope가 켜져 있으면 끄세요). 종료한다.')
        rclpy.try_shutdown()
        return
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):    # Ctrl-C, launch 종료(SIGTERM)
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
