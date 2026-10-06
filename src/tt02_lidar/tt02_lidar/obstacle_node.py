"""전방 복도(차로 폭) 안의 물체 검출. 측면 통과 판단용 bearing도 낸다."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tt02_interfaces.msg import Obstacle

from .scan_utils import scan_to_xy


class ObstacleNode(Node):
    def __init__(self):
        super().__init__('obstacle')
        p = self.declare_parameter
        self.yaw = p('lidar_yaw_offset_rad', 0.0).value      # TODO 장착 방향 확인
        self.corridor_half = p('corridor_half_width_m', 0.15).value
        self.max_x = p('max_range_m', 1.5).value
        self.min_pts = p('min_points', 5).value
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Obstacle, 'lidar/obstacle', 10)

    def on_scan(self, scan):
        x, y = scan_to_xy(scan, self.yaw)
        out = Obstacle()
        out.header = scan.header
        near = (np.hypot(x, y) < self.max_x)
        lane = near & (x > 0) & (np.abs(y) < self.corridor_half)
        if lane.sum() >= self.min_pts:
            out.detected = out.in_lane = True
            out.x_m, out.y_m = float(x[lane].min()), float(np.median(y[lane]))
            out.width_m = float(np.ptp(y[lane]))
            out.bearing_rad = float(np.arctan2(out.y_m, out.x_m))
        # TODO 클러스터링(가장 가까운 덩어리)과 측면 통과 추적
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(ObstacleNode())
