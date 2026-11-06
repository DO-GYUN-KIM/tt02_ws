"""차로별(내 차로, 왼쪽/오른쪽 옆 차로) 장애물 검출. 판정은 obstacle_detect.py.
10-27: follow_lane이면 perception/lane의 내 흰선 모양을 따라 복도를 휜다. lane이 오래됐거나 선이 없으면 예전 직선 복도."""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tt02_interfaces.msg import LaneInfo, Obstacle

from .obstacle_detect import ObstacleDetector, lane_centre
from .scan_utils import scan_to_xy


class ObstacleNode(Node):
    def __init__(self):
        super().__init__('obstacle')
        p = self.declare_parameter
        self.yaw = p('lidar_yaw_offset_rad', 0.0).value      # TODO 장착 방향 확인 (상자를 정면 1 m에 두고 y_m ~ 0)
        self.detect = ObstacleDetector(
            corridor_half_m=p('corridor_half_width_m', 0.15).value,   # 복도 반폭: 차 반폭 10 cm + 여유 5 cm
            line_gap_m=p('line_gap_m', 0.30).value,                    # 옆 차로 복도 중심 (흰선 간격)
            max_range_m=p('max_range_m', 2.0).value,
            min_points=p('min_points', 4).value,
            cluster_gap_m=p('cluster_gap_m', 0.10).value,
            x_front_m=p('x_front_m', 0.0).value,
            x_back_m=p('x_back_m', -0.45).value,
            beside_front_m=p('beside_front_m', 0.30).value,
            body_x=tuple(p('body_x_m', [-0.40, 0.05]).value),
            body_half_w=p('body_half_width_m', 0.12).value,
            min_range_m=p('min_range_m', 0.20).value)
        self.follow_lane = p('follow_lane', True).value
        self.lane_timeout_s = p('lane_timeout_s', 0.3).value
        self.lane_x_offset = p('lane_x_offset_m', 0.05).value
        self.lane_max_x = p('lane_max_x_m', 0.8).value
        self.lane, self.lane_t = None, None
        self.create_subscription(LaneInfo, 'perception/lane', self.on_lane, 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Obstacle, 'lidar/obstacle', 10)

    def on_lane(self, msg):
        if msg.valid:
            self.lane, self.lane_t = msg, self.get_clock().now()

    def centre(self):
        if not self.follow_lane or self.lane_t is None:
            return None
        if (self.get_clock().now() - self.lane_t).nanoseconds * 1e-9 > self.lane_timeout_s:
            return None
        L = self.lane
        return lane_centre(L.lateral_m, L.heading_rad, L.curvature, L.lookahead_m, self.lane_x_offset, self.lane_max_x)

    def on_scan(self, scan):
        x, y = scan_to_xy(scan, self.yaw)
        c = self.detect(x, y, self.centre())
        out = Obstacle()
        out.header = scan.header
        own = c['own']
        out.detected = out.in_lane = own.x >= 0
        if out.detected:
            out.x_m, out.y_m, out.width_m = own.x, own.y, own.width
            out.bearing_rad = float(math.atan2(own.y, own.x))
        out.left_x_m, out.right_x_m = c['left'].x, c['right'].x
        out.left_beside, out.right_beside = c['left'].beside, c['right'].beside
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(ObstacleNode())
