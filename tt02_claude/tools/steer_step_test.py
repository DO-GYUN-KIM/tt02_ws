"""조향 반응 시험 (12-06, sim-to-real): sim 차 모델에서 모르는 두 값을 실차로 잼.
  (1) 중간 조향(약 ±0.08~0.25 rad)에서 실제로 얼마나 도는지  (2) 빠른 좌우 명령에 바퀴가 얼마나 따라가는지.
/lane_follow/steer_rad, /lane_follow/speed_mps 로 명령 -> lane_to_drive -> drive (실제 주행과 같은 길).
명령과 단계 이름을 /steer_test/cmd (Float32), /steer_test/phase (String) 로도 내서 녹화에서 바로 맞출 수 있음.

사용: python3 steer_step_test.py lift|floor [항목=all] [v_mps=0.3] [최대거리 m=2.0]
  lift : 바퀴를 들고 속도 0. 항목을 전부 이어서 함 (안전·서보 확인. 바퀴 각도 센서가 없어 반응 숫자는 floor 에서 잼)
  floor: 바닥 저속. 항목 하나씩 하고 멈춤 -> 차를 다시 놓고 Enter. 각 항목 약 1~1.5 m.
항목: step08 step17 step25 (좌우 계단, rad) / sq1 sq2 sq4 (±0.12 rad 사각파 1·2·4 Hz) / all
안전: floor 는 엔코더가 0.5 s 끊기거나, 최대거리를 넘거나, 시간이 넘으면 속도 0. Ctrl+C 도 속도 0·조향 0.
+ 조향 = 왼쪽. 큰 값은 vehicle.yaml 끝값(우 0.328 / 좌 0.311) 안쪽만 씀."""
import sys, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray, String

mode = sys.argv[1] if len(sys.argv) > 1 else 'lift'
which = sys.argv[2] if len(sys.argv) > 2 else 'all'
v_arg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
dmax = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
if mode not in ('lift', 'floor'):
    print('사용: steer_step_test.py lift|floor [항목] [v] [최대거리]'); sys.exit(1)
v = 0.0 if mode == 'lift' else v_arg
if v > 0.4:
    print('!! 0.4 m/s 넘는 속도는 이 시험에서 막음'); sys.exit(1)


def step(a):   # 가운데 1 s -> +a 1.5 s -> 가운데 1 s -> -a 1.5 s -> 가운데 1 s
    return [(0.0, 1.0), (a, 1.5), (0.0, 1.0), (-a, 1.5), (0.0, 1.0)]


def square(f, a=0.12, dur=2.0):   # 가운데 1 s -> ±a 사각파 dur s -> 가운데 1 s
    half = 0.5 / f
    seq = [(0.0, 1.0)]
    for i in range(int(round(dur / half))):
        seq.append((a if i % 2 == 0 else -a, half))
    return seq + [(0.0, 1.0)]


ITEMS = {'step08': step(0.08), 'step17': step(0.17), 'step25': step(0.25),
         'sq1': square(1.0), 'sq2': square(2.0), 'sq4': square(4.0)}
names = list(ITEMS) if which == 'all' else [which]
if any(n not in ITEMS for n in names):
    print(f'!! 항목 이름: {", ".join(ITEMS)} 또는 all'); sys.exit(1)


class StepTest(Node):
    def __init__(self):
        super().__init__('steer_step_test')
        self.pd = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pv = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.pc = self.create_publisher(Float32, '/steer_test/cmd', 10)
        self.pp = self.create_publisher(String, '/steer_test/phase', 10)
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 20)
        self.c = None; self.t_enc = None
        from tt02_common.vehicle import load_yaml
        self.k0 = load_yaml().enc_m_per_count

    def on_enc(self, m):
        if len(m.data) >= 3:
            self.c = float(m.data[2]); self.t_enc = time.time()

    def send(self, steer, speed, phase):
        self.pd.publish(Float32(data=float(steer))); self.pv.publish(Float32(data=float(speed)))
        self.pc.publish(Float32(data=float(steer))); self.pp.publish(String(data=phase))

    def stop(self, n=10):
        for _ in range(n):
            self.send(0.0, 0.0, 'stop'); rclpy.spin_once(self, timeout_sec=0.0); time.sleep(0.02)

    def run_item(self, name):
        seq = ITEMS[name]
        total = sum(d for _, d in seq)
        c0 = self.c; t0 = time.time()
        self.get_logger().info(f'{name}: {len(seq)}단계 {total:.1f} s, 속도 {v} m/s')
        for steer, dur in seq:
            end = time.time() + dur
            while time.time() < end:
                rclpy.spin_once(self, timeout_sec=0.0)
                if mode == 'floor':
                    now = time.time()
                    if self.t_enc is None or now - self.t_enc > 0.5:
                        self.stop(); return '엔코더 끊김'
                    if c0 is not None and (self.c - c0) * self.k0 > dmax:
                        self.stop(); return f'{dmax} m 넘음'
                    if now - t0 > total + 3.0:
                        self.stop(); return '시간 초과'
                self.send(steer, v, f'{name}:{steer:+.3f}')
                time.sleep(0.02)                     # 50 Hz
        self.stop()
        moved = (self.c - c0) * self.k0 if (c0 is not None and self.c is not None) else 0.0
        return f'끝 ({moved:.2f} m)'


def main():
    rclpy.init(); n = StepTest()
    try:
        t = time.time()
        while time.time() - t < 1.0:                 # 엔코더 첫 값 받기
            rclpy.spin_once(n, timeout_sec=0.05)
        if mode == 'floor' and n.t_enc is None:
            print('!! 엔코더 값이 안 들어옴. 출발 안 함'); return
        for i, name in enumerate(names):
            if mode == 'floor' and i > 0:
                n.stop()
                input(f'== 다음: {name}. 차를 출발 자리에 다시 놓고 Enter (Ctrl+C = 끝) ')
            print(f'== {name}: {n.run_item(name)}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            n.stop(15)
        except Exception:
            pass
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
