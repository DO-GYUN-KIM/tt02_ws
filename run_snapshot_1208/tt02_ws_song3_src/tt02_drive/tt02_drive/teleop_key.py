"""키보드 텔레옵 (w/s 속도, a/d 조향, space 정지). drive_teleop으로 발행."""
import sys
import termios
import tty
import select
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped


class TeleopKey(Node):
    def __init__(self):
        super().__init__('teleop_key')
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive_teleop', 10)
        self.speed, self.steer = 0.0, 0.0
        self.create_timer(0.05, self.tick)

    def tick(self):
        if select.select([sys.stdin], [], [], 0)[0]:
            k = sys.stdin.read(1)
            if k == 'w': self.speed = min(self.speed + 0.1, 1.0)
            elif k == 's': self.speed = max(self.speed - 0.1, 0.0)
            elif k == 'a': self.steer = min(self.steer + 0.05, 0.38)
            elif k == 'd': self.steer = max(self.steer - 0.05, -0.38)
            elif k == ' ': self.speed, self.steer = 0.0, 0.0
        msg = AckermannDriveStamped()
        msg.drive.speed, msg.drive.steering_angle = self.speed, self.steer
        self.pub.publish(msg)


def main():
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())
    rclpy.init()
    try:
        rclpy.spin(TeleopKey())
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
