"""터널 벽 거리: 좌우 섹터의 최소 거리. 투명 아크릴이면 값이 비거나 튈 수 있다."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tt02_interfaces.msg import Walls

from .scan_utils import scan_to_xy


class WallNode(Node):
    def __init__(self):
        super().__init__('walls')
        p = self.declare_parameter
        self.yaw = p('lidar_yaw_offset_rad', 0.0).value
        self.sector = p('sector_deg', [30.0, 90.0]).value   # 좌우 각 섹터 범위 (전방 기준)
        self.max_r = p('max_range_m', 0.6).value
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.pub = self.create_publisher(Walls, 'lidar/walls', 10)

    def on_scan(self, scan):
        x, y = scan_to_xy(scan, self.yaw)
        ang = np.degrees(np.arctan2(y, x))
        r = np.hypot(x, y)
        lo, hi = self.sector
        out = Walls()
        out.header = scan.header
        left = (ang > lo) & (ang < hi) & (r < self.max_r)
        right = (ang < -lo) & (ang > -hi) & (r < self.max_r)
        if left.any():
            out.left_valid, out.left_m = True, float(np.abs(y[left]).min())
        if right.any():
            out.right_valid, out.right_m = True, float(np.abs(y[right]).min())
        self.pub.publish(out)


def main():
    rclpy.init()
    rclpy.spin(WallNode())
