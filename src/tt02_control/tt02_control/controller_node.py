"""MissionCmd + LaneInfo (+ Walls) -> drive_auto (AckermannDriveStamped)."""
import math
import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from tt02_interfaces.msg import LaneInfo, MissionCmd, Walls


class Controller(Node):
    def __init__(self):
        super().__init__('controller')
        p = self.declare_parameter
        self.wheelbase = p('wheelbase_m', 0.257).value       # CAD 대략값
        self.max_steer = p('max_steer_rad', 0.38).value      # TODO 실측
        self.k_wall = p('wall_gain', 1.5).value
        self.curv_slow = p('curvature_slowdown', 0.5).value  # 곡률당 감속 비율
        self.min_speed = p('min_speed_mps', 0.5).value
        self.lane = None
        self.walls = None
        self.cmd = MissionCmd()
        self.create_subscription(LaneInfo, 'perception/lane', lambda m: setattr(self, 'lane', m), 10)
        self.create_subscription(Walls, 'lidar/walls', lambda m: setattr(self, 'walls', m), 10)
        self.create_subscription(MissionCmd, 'mission/cmd', lambda m: setattr(self, 'cmd', m), 10)
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive_auto', 10)
        self.create_timer(0.033, self.tick)

    def pure_pursuit(self, lane):
        ld = math.hypot(lane.lookahead_m, lane.lateral_m)
        alpha = math.atan2(lane.lateral_m, lane.lookahead_m)
        return math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)

    def tick(self):
        out = AckermannDriveStamped()
        if self.cmd.stop:
            out.drive.speed = 0.0
            out.drive.jerk = -1.0                    # drive에 브레이크 요청 (표 실측 전엔 중립)
            self.pub.publish(out)
            return
        steer = 0.0
        lane_ok = self.lane is not None and self.lane.valid
        if self.cmd.wall_follow and self.walls and self.walls.left_valid and self.walls.right_valid:
            steer = self.k_wall * (self.walls.left_m - self.walls.right_m)   # 중앙 유지
            if lane_ok:
                steer = 0.5 * steer + 0.5 * self.pure_pursuit(self.lane)
        elif lane_ok:
            steer = self.pure_pursuit(self.lane)
        else:
            out.drive.speed = 0.0                    # 차선도 벽도 없으면 정지 (보수적)
            self.pub.publish(out)
            return
        steer = max(-self.max_steer, min(self.max_steer, steer))
        speed = self.cmd.speed_mps
        if lane_ok:
            speed *= max(0.3, 1.0 - self.curv_slow * abs(self.lane.curvature))
        out.drive.steering_angle = steer
        out.drive.speed = max(speed, self.min_speed) if speed > 0 else 0.0
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(Controller())
