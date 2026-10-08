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
        self.max_steer = p('max_steer_rad', 0.33).value      # 최저속 회전 지름 1.5 m에서 역산 (추정)
        self.steer_gain = p('steer_gain', 1.0).value         # 트랙에서 튜닝: 늦게 꺾이면 키우고, 좌우로 흔들리면 줄인다
        self.lane_hold_s = p('lane_hold_s', 0.4).value       # 차선을 잠깐 놓쳐도 마지막 값으로 버티는 시간
        self.use_mission = p('use_mission', True).value      # false면 mission 없이 cruise_speed_mps로 차선만 따라감
        self.cruise_speed = p('cruise_speed_mps', 0.5).value
        self.k_wall = p('wall_gain', 1.5).value
        self.curv_slow = p('curvature_slowdown', 0.5).value  # 곡률당 감속 비율
        self.min_speed = p('min_speed_mps', 0.5).value
        self.lane = None
        self.lane_t = None
        self.walls = None
        self.cmd = MissionCmd()
        self.create_subscription(LaneInfo, 'perception/lane', self.on_lane, 10)
        self.create_subscription(Walls, 'lidar/walls', lambda m: setattr(self, 'walls', m), 10)
        self.create_subscription(MissionCmd, 'mission/cmd', lambda m: setattr(self, 'cmd', m), 10)
        self.pub = self.create_publisher(AckermannDriveStamped, 'drive_auto', 10)
        self.create_timer(0.033, self.tick)

    def on_lane(self, msg):
        if msg.valid:
            self.lane, self.lane_t = msg, self.get_clock().now()

    def lane_ok(self):
        if self.lane_t is None:
            return False
        return (self.get_clock().now() - self.lane_t).nanoseconds * 1e-9 < self.lane_hold_s

    def pure_pursuit(self, lane):
        ld = math.hypot(lane.lookahead_m, lane.lateral_m)
        alpha = math.atan2(lane.lateral_m, lane.lookahead_m)
        return self.steer_gain * math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)

    def tick(self):
        out = AckermannDriveStamped()
        if not self.use_mission:
            self.cmd = MissionCmd(speed_mps=self.cruise_speed)
        if self.cmd.stop:
            out.drive.speed = 0.0
            out.drive.jerk = -1.0                    # drive에 브레이크 요청 (표 실측 전엔 중립)
            self.pub.publish(out)
            return
        steer = 0.0
        lane_ok = self.lane_ok()
        if self.cmd.wall_follow and self.walls and self.walls.left_valid and self.walls.right_valid:
            steer = self.k_wall * (self.walls.left_m - self.walls.right_m)   # 중앙 유지
            if lane_ok:
                steer = 0.5 * steer + 0.5 * self.pure_pursuit(self.lane)
        elif lane_ok:
            steer = self.pure_pursuit(self.lane)
        else:
            out.drive.speed = 0.0                    # 차선도 벽도 lane_hold_s 넘게 없으면 정지 (보수적)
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
