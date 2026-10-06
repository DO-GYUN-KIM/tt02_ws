"""우선순위 mux: estop > teleop > auto. 결과를 /drive로 내보낸다.

메시지가 들어올 때만 전달하고 재전송하지 않는다. 명령이 끊기면 drive의 타임아웃만으로 중립 복귀한다.
"""
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool

PRIORITY = {'teleop': 2, 'auto': 1}


class CmdMux(Node):
    def __init__(self):
        super().__init__('cmd_mux')
        self.timeout_s = self.declare_parameter('timeout_s', 0.3).value  # 상위 소스가 살아 있다고 보는 시간
        self.last_seen = {name: None for name in PRIORITY}
        self.estop = False
        self.create_subscription(AckermannDriveStamped, 'drive_teleop', lambda m: self.on('teleop', m), 10)
        self.create_subscription(AckermannDriveStamped, 'drive_auto', lambda m: self.on('auto', m), 10)
        self.create_subscription(Bool, 'estop', self.on_estop, 10)
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive', 10)
        self.create_timer(0.02, self.tick_estop)

    def alive(self, name):
        t = self.last_seen[name]
        return t is not None and (self.get_clock().now() - t).nanoseconds * 1e-9 < self.timeout_s

    def on(self, name, msg):
        self.last_seen[name] = self.get_clock().now()
        if self.estop:
            return
        higher = [n for n, p in PRIORITY.items() if p > PRIORITY[name] and self.alive(n)]
        if not higher:
            self.pub.publish(msg)

    def on_estop(self, msg):
        self.estop = msg.data

    def tick_estop(self):
        if self.estop:
            self.pub.publish(AckermannDriveStamped())  # speed 0 -> drive가 중립


def main():
    rclpy.init()
    node = CmdMux()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
