"""출발 준비 확인 + y 로 출발 (12-10 도균: "모든 준비 되어서 출발할 수 있는 상태에서 대기하다가 y 입력하면 출발, 거기서부터 시간을 셈").

  ros2 run tt02_mission_test ready_go          (s5race 계열이 launch 뒤에 이 터미널 앞에서 켬)

토픽마다 최근 2 s 동안 받은 개수로 Hz 를 재서 1초마다 한 줄로 보여 줌 (이름 Hz/기준 표시: 'ok' 기준 이상, '??' 기준 미만, '--' 없음).
  0 Hz 인 토픽이 하나라도 있으면 출발 불가. 모든 항목이 ready_s 동안 연속 OK 이면 "준비 완료: y 입력 시 출발".
  /mission/state 는 Hz 와 함께 미션 번호가 -1 (출발 대기) 인지도 봄.
  avoid 노드는 numba 미리 번역(warmup)을 __init__ 안에서 끝낸 뒤에 /avoid/state 발행자를 만들므로, /avoid/state 가 오면 warmup 끝.
y 를 누른 순간 다시 확인 -> 전부 OK 면 /mission/go true (RELIABLE + TRANSIENT_LOCAL) 를 내고 "출발".
12-10 도균 "출발 뒤에는 꺼야": go 를 보내면 Hz 구독을 바로 풀고, /mission/state 미션 번호가 -1 이 아니게 바뀌는 것
  (= mission_sm 이 go 를 받음) 을 확인한 뒤 종료 (종료 코드 0). mission_sm 은 go 를 한 번 받으면 끝까지 기억하므로 이 노드가 꺼져도 주행은 계속.
  confirm_s (3 s) 안에 확인이 안 되면 go 를 다시 보내고 크게 경고하며 계속 기다림 (안 끝남).
  y 아닌 입력은 무시. 출발 전 Ctrl-C = 출발 안 함 (종료 코드 130). s5race 는 종료 코드로 출발했는지 앎.
"""
import sys
import threading
import time
from collections import deque

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CompressedImage, LaserScan, PointCloud2
from std_msgs.msg import Bool, Float32MultiArray

# (토픽, 형, 짧은 이름, 기준 Hz 파라미터 이름, 기본 기준). 기준 = 12-10 09:56 정지 상태 실측(race dry run)의 약 절반
#   실측: cam 30, scan 10, enc 50, pts 30, lane 30, det 14~15, light 14~15, odom 10, avoid 20, stop_line 30, fork 10, mission 10, l2d 30
TOPICS = [
    ('/camera/image_raw/compressed', CompressedImage, 'cam', 'min_cam', 15.0),
    ('/scan', LaserScan, 'scan', 'min_scan', 5.0),
    ('/encoder/hz', Float32MultiArray, 'enc', 'min_enc', 25.0),
    ('/lane/points', PointCloud2, 'pts', 'min_points', 15.0),
    ('/lane_follow/debug', Float32MultiArray, 'lane', 'min_lane', 15.0),
    ('/det/boxes', Float32MultiArray, 'det', 'min_det', 7.0),
    ('/light/front', Float32MultiArray, 'light', 'min_light', 7.0),
    ('/odom', Odometry, 'odom', 'min_odom', 5.0),
    ('/avoid/state', Float32MultiArray, 'avoid', 'min_avoid', 10.0),
    ('/stop_line/state', Float32MultiArray, 'sline', 'min_stop_line', 15.0),
    ('/fork/state', Float32MultiArray, 'fork', 'min_fork', 5.0),
    ('/mission/state', Float32MultiArray, 'mis', 'min_mission', 5.0),
    ('/lane_to_drive/state', Float32MultiArray, 'l2d', 'min_l2d', 15.0),
]


class ReadyGo(Node):
    def __init__(self):
        super().__init__('ready_go')
        P = self.declare_parameter
        P('win_s', 2.0); P('ready_s', 3.0); P('print_s', 1.0); P('confirm_s', 3.0)
        for _, _, _, pn, v in TOPICS:
            P(pn, v)
        self.win = float(self.get_parameter('win_s').value)
        self.ts = {t: deque() for t, *_ in TOPICS}
        self.mis = None              # 마지막 /mission/state 미션 번호
        self.ok_since = None; self.went = False; self.shown_ready = False
        self.t_go = None; self.confirmed = False; self.subs = []
        self.lock = threading.Lock()
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)   # 신뢰·최선 발행자 둘 다 받음
        for topic, typ, *_ in TOPICS:
            if topic == '/mission/state':
                self.create_subscription(typ, topic, self.on_mis, be)
            else:   # 내용은 안 봄: 풀지 않고 개수만 (CPU 아낌). 출발하면 풂
                self.subs.append(self.create_subscription(typ, topic, lambda m, tp=topic: self.hit(tp), be, raw=True))
        self.pub_go = self.create_publisher(Bool, '/mission/go', QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(float(self.get_parameter('print_s').value), self.show)
        self.t_show = 0.0

    def now(self):
        return time.monotonic()

    def hit(self, topic):
        with self.lock:
            self.ts[topic].append(self.now())

    def on_mis(self, m):
        self.hit('/mission/state')
        if m.data:
            self.mis = int(round(m.data[0]))
            if self.went and self.mis != -1 and not self.confirmed:
                self.confirmed = True
                print(f'== mission_sm 출발 확인 (미션 {self.mis}, go 뒤 {self.now() - self.t_go:.1f} s). ready_go 끝: 주행은 계속', flush=True)

    def table(self):
        """-> (전부 OK, 0 Hz 있음, 한 줄 문자열)"""
        t = self.now(); parts = []; all_ok = True; dead = False
        with self.lock:
            for topic, _, short, pn, _ in TOPICS:
                q = self.ts[topic]
                while q and t - q[0] > self.win:
                    q.popleft()
                hz = len(q) / self.win
                need = float(self.get_parameter(pn).value)
                if hz <= 0.0:
                    st = '--'; dead = True; all_ok = False
                elif hz < need:
                    st = '??'; all_ok = False
                else:
                    st = 'ok'
                extra = ''
                if topic == '/mission/state':
                    extra = f'[{self.mis}]' if self.mis is not None else ''
                    if not self.went and self.mis is not None and self.mis != -1:
                        st = '!!'; all_ok = False     # 대기(-1)가 아님 = wait_go 꺼짐 또는 이미 출발
                parts.append(f'{short} {hz:4.1f}/{need:g}{extra} {st}')
        return all_ok, dead, ' | '.join(parts)

    def show(self):
        all_ok, dead, line = self.table()
        t = self.now()
        if all_ok:
            self.ok_since = self.ok_since or t
        else:
            self.ok_since = None
        ready = all_ok and t - self.ok_since >= float(self.get_parameter('ready_s').value)
        if self.went:                       # 출발 뒤: mission_sm 이 go 를 받았는지만 봄
            if not self.confirmed and t - self.t_go >= float(self.get_parameter('confirm_s').value):
                self.pub_go.publish(Bool(data=True)); self.t_go = t
                print('!' * 70 + '\n!! mission_sm 이 출발 신호를 아직 못 받음 (/mission/state 미션 -1 그대로 또는 안 옴)'
                      f' -> /mission/go 다시 보냄 (지금 미션 값 {self.mis})\n' + '!' * 70, flush=True)
            return
        print(line, flush=True)
        if ready and not self.shown_ready:
            print('== 준비 완료: y 입력 시 출발 (Enter)', flush=True)
        elif not ready and self.shown_ready:
            print('== 준비 풀림: ' + ('0 Hz 토픽 있음 -> 출발 불가' if dead else '기준 미만 토픽 있음'), flush=True)
        self.shown_ready = ready

    def try_go(self):
        all_ok, dead, line = self.table()
        t = self.now()
        ready = all_ok and self.ok_since is not None and t - self.ok_since >= float(self.get_parameter('ready_s').value)
        print(f'[y 확인] {line}', flush=True)
        if self.went:
            print('== 이미 출발함', flush=True); return
        if not ready:
            print('== 아직 준비 안 됨: 출발 안 함, 다시 대기 (' + ('0 Hz 토픽 있음' if dead else 'OK 가 연속으로 안 됨') + ')', flush=True)
            return
        self.pub_go.publish(Bool(data=True)); self.went = True; self.t_go = self.now()
        for sb in self.subs:                # Hz 재던 구독 풂 (/mission/state 만 남김)
            self.destroy_subscription(sb)
        self.subs = []
        self.get_logger().info('/mission/go true 보냄')
        print('== 출발 (mission_sm 이 받았는지 확인 중)', flush=True)


def main():
    rclpy.init()
    n = ReadyGo()
    want = threading.Event()

    def reader():
        for s in sys.stdin:
            if s.strip().lower() == 'y':
                want.set()
    threading.Thread(target=reader, daemon=True).start()
    print('== 출발 준비 확인 중 (Ctrl-C = 출발 안 하고 끔). 형식: 이름 Hz/기준 [미션] 상태', flush=True)
    code = 130
    try:
        while rclpy.ok() and not n.confirmed:
            rclpy.spin_once(n, timeout_sec=0.05)
            if want.is_set():
                want.clear(); n.try_go()
        if n.confirmed:
            code = 0
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if not n.went:
            print('\n== 출발 안 하고 끝', flush=True)
        elif not n.confirmed:
            print('\n== 출발 신호는 보냈지만 mission_sm 확인 전에 끔', flush=True)
        n.destroy_node(); rclpy.try_shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
