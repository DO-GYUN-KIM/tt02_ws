"""직진 시험 (12-02): 조향 0 rad(+ lane_test.yaml steer_trim_rad, lane_to_drive가 더함)으로 dist_m만큼 v_mps로 가고 멈춤.
/lane_follow/steer_rad, /lane_follow/speed_mps 를 20 Hz로 냄 -> lane_to_drive -> drive. 엔코더 거리로 끝냄.
사용: python3 straight_test.py [dist_m=2.0] [v_mps=0.35] [enc_k0=vehicle.yaml 값]
안전: 엔코더가 0.5 s 끊기거나 시간이 dist/v*3+5 s 넘으면 속도 0으로 끝냄. Ctrl+C도 속도 0."""
import sys, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, Float32MultiArray

dist = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
v = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
if len(sys.argv) > 3 and sys.argv[3] not in ('', '-'):
    k0 = float(sys.argv[3])
else:
    from tt02_common.vehicle import load_yaml
    k0 = load_yaml().enc_m_per_count          # 12-04: vehicle.yaml 한 곳
steer = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0     # 12-03: 원 돌기 시험용 고정 조향 [rad] (+ 왼쪽)


class Straight(Node):
    def __init__(self):
        super().__init__('straight_test')
        self.pd = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pv = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 20)
        self.c0 = None; self.c = None; self.t_enc = None; self.t0 = time.time(); self.done = False
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f'직진/원 시험: {dist} m, {v} m/s, 조향 {steer:+.2f} rad (+trim)')

    def on_enc(self, m):
        if len(m.data) >= 3:
            self.c = float(m.data[2]); self.t_enc = time.time()
            if self.c0 is None:
                self.c0 = self.c

    def tick(self):
        if self.done:
            return
        now = time.time()
        moved = (self.c - self.c0) * k0 if self.c0 is not None else 0.0
        why = None
        if self.t_enc is None or now - self.t_enc > 0.5:
            why = '엔코더 끊김' if now - self.t0 > 1.0 else None
        if moved >= dist:
            why = f'{moved:.2f} m 도착'
        if now - self.t0 > dist / max(v, 0.05) * 3 + 5:
            why = '시간 초과'
        self.pd.publish(Float32(data=steer))
        if why:
            self.pv.publish(Float32(data=0.0)); self.done = True
            self.get_logger().info(f'끝: {why}. 3초 동안 정지 명령 후 종료')
            self.t_end = now
            self.create_timer(0.05, lambda: (self.pd.publish(Float32(data=0.0)), self.pv.publish(Float32(data=0.0))))
            return
        self.pv.publish(Float32(data=v if self.t_enc is not None else 0.0))


def main():
    rclpy.init(); n = Straight()
    try:
        while rclpy.ok() and not (n.done and time.time() - n.t_end > 3.0):
            rclpy.spin_once(n, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            for _ in range(5):
                n.pv.publish(Float32(data=0.0)); time.sleep(0.02)
        except Exception:
            pass
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
