"""우선순위 mux: estop > teleop > auto. 결과를 /drive로 내보낸다."""
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool


class CmdMux(Node):
    def __init__(self):
        super().__init__('cmd_mux')
        self.timeout_s = self.declare_parameter('timeout_s', 0.3).value
        self.src = {'teleop': None, 'auto': None}
        self.estop = False
        self.create_subscription(AckermannDriveStamped, 'drive_teleop', lambda m: self.on('teleop', m), 10)
        self.create_subscription(AckermannDriveStamped, 'drive_auto', lambda m: self.on('auto', m), 10)
        self.create_subscription(Bool, 'estop', self.on_estop, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive', 10)
        self.create_timer(0.02, self.tick)

    def on(self, name, msg):
        self.src[name] = (self.get_clock().now(), msg)

    def on_estop(self, msg):
        self.estop = msg.data

    def fresh(self, name):
        item = self.src[name]
        if item is None:
            return None
        t, msg = item
        return msg if (self.get_clock().now() - t).nanoseconds * 1e-9 < self.timeout_s else None

    def tick(self):
        if self.estop:
            out = AckermannDriveStamped()          # speed 0 -> drive가 중립
        else:
            out = self.fresh('teleop') or self.fresh('auto')
            if out is None:
                return                             # 아무것도 안 보내면 drive 타임아웃으로 중립
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(CmdMux())
