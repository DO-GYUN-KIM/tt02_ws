"""lane_follow 출력 -> 기존 drive 입력(/drive_auto, AckermannDriveStamped) 연결 노드. 2026-11-25 실차 1차 시험용.

입력
  /lane_follow/steer_rad  std_msgs/Float32  조향각 [rad], + = 왼쪽
  /lane_follow/speed_mps  std_msgs/Float32  속도 명령. 0이면 정지, 0보다 크면 "달려라"
출력
  /drive_auto  ackermann_msgs/AckermannDriveStamped -> cmd_mux -> /drive -> drive_node(µs 변환)
  /lane_to_drive/state  std_msgs/Float32MultiArray [보낸 조향 rad, 보낸 스로틀 µs(0=정지), 입력 나이 s]

왜 이렇게 했나
  - 조향 rad -> µs 변환, 타임아웃 0.3 s 중립, 스로틀 상한, 방향 전환 중립은 기존 drive_node가 이미 한다 (1차 대회에서 사용).
    그래서 이 노드는 값을 옮겨 주기만 한다.
  - 오늘은 속도 맞추기(엔코더) 대신 스로틀 µs 하나로 고정한다 (한 번에 한 가지만 시험).
    drive_node의 "µs 직접 지정" 방식(speed>0, acceleration=µs)을 쓴다. 상한 throttle_max_us는 그대로 걸린다.
  - 입력이 timeout_s 넘게 끊기면 아무것도 보내지 않는다 -> drive_node 타임아웃으로 중립.

모든 숫자는 config/lane_test.yaml에 있다.
"""
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Float32, Float32MultiArray


class LaneToDrive(Node):
    def __init__(self):
        super().__init__("lane_to_drive")
        P = self.declare_parameter
        P("neutral_us", 1560.0)        # 스로틀 중립 (drive와 같은 값)
        P("run_throttle_us", 1560.0)   # 달릴 때 스로틀 µs. 중립 이하면 바퀴가 안 돈다
        P("steer_sign", 1.0)           # 조향 방향이 반대로 나오면 -1.0
        P("steer_trim_rad", 0.0)       # 직진인데 한쪽으로 쏠리면 보정 (+ = 왼쪽)
        P("timeout_s", 0.3)
        P("rate_hz", 20.0)
        self.d = None; self.v = 0.0; self.t_d = None
        self.create_subscription(Float32, "/lane_follow/steer_rad", self.on_d, 10)
        self.create_subscription(Float32, "/lane_follow/speed_mps", self.on_v, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, "drive_auto", 10)
        self.pub_state = self.create_publisher(Float32MultiArray, "/lane_to_drive/state", 10)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.tick)
        self.get_logger().info(f"lane_to_drive 시작: run_throttle_us={self.g('run_throttle_us')}")

    def g(self, n):
        return float(self.get_parameter(n).value)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_d(self, m):
        self.d = float(m.data); self.t_d = self.now()

    def on_v(self, m):
        self.v = float(m.data)

    def tick(self):
        if self.t_d is None:
            return
        age = self.now() - self.t_d
        if age > self.g("timeout_s"):
            self.pub_state.publish(Float32MultiArray(data=[0.0, 0.0, float(age)]))
            return                                   # 안 보냄 -> drive_node 타임아웃 -> 중립
        steer = self.g("steer_sign") * self.d + self.g("steer_trim_rad")
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.steering_angle = steer
        thr = 0.0
        if self.v > 0.0 and self.g("run_throttle_us") > self.g("neutral_us"):
            thr = self.g("run_throttle_us")
            msg.drive.speed = 0.5                    # 0보다 크기만 하면 됨 (µs 직접 지정 방식)
            msg.drive.acceleration = thr
        else:
            msg.drive.speed = 0.0                    # 중립
        self.pub.publish(msg)
        self.pub_state.publish(Float32MultiArray(data=[float(steer), float(thr), float(age)]))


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
