"""스로틀을 µs로 직접 올리고 내리는 키보드 텔레옵 (바닥에서 최저·최고 스로틀 찾기용).

w/s: +1/-1 µs (PCA9685 247 Hz에서 한 칸이 약 0.99 µs라 1 µs가 실제 최소 단위)
W/S: +10/-10 µs,  a/d: 조향,  space: 중립(정지)
drive_teleop으로 발행하므로 cmd_mux 우선순위와 drive의 타임아웃·상한(throttle_max_us)이 그대로 적용된다.
µs는 AckermannDrive.acceleration에 실어 보낸다 (drive_node가 speed>0 이고 acceleration>=중립이면 µs로 쓴다).
"""
import sys
import termios
import tty
import select
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped


class TeleopUs(Node):
    def __init__(self):
        super().__init__('teleop_us')
        p = self.declare_parameter
        self.neutral = p('throttle_neutral_us', 1560.0).value
        self.max_us = p('throttle_max_us', 1700.0).value     # drive 상한과 같게. drive도 한 번 더 자른다
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive_teleop', 10)
        self.us, self.steer = self.neutral, 0.0
        self.create_timer(0.05, self.tick)
        self.show()

    def show(self):
        print(f'\rthrottle {self.us:7.1f} us   steer {self.steer:+.2f} rad   ', end='', flush=True)

    def tick(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            k = sys.stdin.read(1)
            step = {'w': 1, 's': -1, 'W': 10, 'S': -10}.get(k)
            if step is not None:
                self.us = min(self.max_us, max(self.neutral, self.us + step))
            elif k == 'a': self.steer = min(self.steer + 0.05, 0.33)
            elif k == 'd': self.steer = max(self.steer - 0.05, -0.33)
            elif k == ' ': self.us, self.steer = self.neutral, 0.0
            self.show()
        msg = AckermannDriveStamped()
        moving = self.us > self.neutral
        msg.drive.speed = 0.1 if moving else 0.0
        msg.drive.acceleration = float(self.us) if moving else 0.0
        msg.drive.steering_angle = self.steer
        self.pub.publish(msg)


def main():
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    rclpy.init()
    node = TeleopUs()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        node.destroy_node()
        rclpy.try_shutdown()
        print()
