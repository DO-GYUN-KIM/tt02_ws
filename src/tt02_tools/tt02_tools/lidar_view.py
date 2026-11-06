"""LiDAR 위에서 본 디버그 창: 방향(앞이 위)이 맞는지, 장애물이 차로별로 잡히는지 눈으로 확인한다.

사용 (PWM 노드 없이 LiDAR + obstacle_node + 이 창만):
  ros2 launch sllidar_ros2 sllidar_c1_launch.py
  ros2 run tt02_lidar obstacle_node --ros-args --params-file <tt02.yaml>
  ros2 run tt02_tools lidar_view
q/ESC 종료.

보는 법
- 초록 화살표 = 차 앞(+x). 상자를 차 정면 1 m에 두면 점이 화살표 위쪽 1 m(두 번째 원)에 나와야 한다.
  어긋나면 obstacle.lidar_yaw_offset_rad 를 고친다. 왼쪽 물건이 오른쪽에 나오면 좌우가 뒤집힌 것.
- 사각 띠 3개 = 내/왼/오른 복도. 장애물이 잡히면 띠가 빨강으로 바뀐다. 노랑 띠 = 옆 창(beside).
- 점 색: 흰색 = 스캔, 회색 = 차체로 지워지는 점, 빨강 = 잡힌 장애물 앞면.
"""
import math
import os

import cv2
import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tt02_interfaces.msg import Obstacle
from tt02_lidar.scan_utils import scan_to_xy

PPM = 200            # 화면 픽셀/m
W, H = 800, 760
OX, OY = W // 2, 560  # LiDAR 위치(픽셀). 앞 2.8 m, 뒤 1.0 m 보임


def px(x, y):
    return int(OX - y * PPM), int(OY - x * PPM)


class LidarView(Node):
    def __init__(self):
        super().__init__('lidar_view')
        cfg = os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'tt02.yaml')
        with open(cfg) as f:
            self.p = yaml.safe_load(f)['obstacle']['ros__parameters']
        self.scan = None
        self.obs = None
        self.t_scan = self.t_obs = 0.0
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Obstacle, 'lidar/obstacle', self.on_obs, 10)
        self.create_timer(0.05, self.show)

    def on_scan(self, m):
        self.scan, self.t_scan = m, self.get_clock().now().nanoseconds / 1e9

    def on_obs(self, m):
        self.obs, self.t_obs = m, self.get_clock().now().nanoseconds / 1e9

    def rect(self, img, x0, x1, yc, hw, color, thick=1):
        cv2.rectangle(img, px(x1, yc + hw), px(x0, yc - hw), color, thick)

    def show(self):
        p, o = self.p, self.obs
        now = self.get_clock().now().nanoseconds / 1e9
        img = np.zeros((H, W, 3), np.uint8)
        for r in (0.5, 1.0, 1.5, 2.0, 2.5):
            cv2.circle(img, (OX, OY), int(r * PPM), (60, 60, 60), 1)
            cv2.putText(img, f'{r:g}m', (OX + 4, OY - int(r * PPM) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1)
        cv2.line(img, (OX, 0), (OX, H), (60, 60, 60), 1)
        cv2.line(img, (0, OY), (W, OY), (60, 60, 60), 1)

        half, gap, rng = p['corridor_half_width_m'], p['line_gap_m'], p['max_range_m']
        fresh = o is not None and now - self.t_obs < 0.5
        hit = {'own': fresh and o.in_lane,
               'left': fresh and o.left_x_m >= 0, 'right': fresh and o.right_x_m >= 0}
        for name, yc in (('own', 0.0), ('left', gap), ('right', -gap)):
            self.rect(img, p['x_front_m'], rng, yc, half, (0, 0, 255) if hit[name] else (0, 140, 0), 2)
            besd = fresh and ((name == 'left' and o.left_beside) or (name == 'right' and o.right_beside))
            if name != 'own':
                self.rect(img, p['x_back_m'], p['beside_front_m'], yc, half, (0, 255, 255) if besd else (0, 90, 90), 2 if besd else 1)
        bx = p['body_x_m']
        self.rect(img, bx[0], bx[1], 0.0, p['body_half_width_m'], (150, 150, 150), 1)
        # 차 앞 화살표
        cv2.arrowedLine(img, (OX, OY), px(0.35, 0), (0, 255, 0), 3, tipLength=0.25)
        cv2.putText(img, 'FRONT', (OX + 8, OY - int(0.35 * PPM)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(img, 'LEFT', (10, OY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(img, 'RIGHT', (W - 60, OY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        n_pts = 0
        if self.scan is not None and now - self.t_scan < 1.0:
            x, y = scan_to_xy(self.scan, p['lidar_yaw_offset_rad'])
            n_pts = len(x)
            body = (x > bx[0]) & (x < bx[1]) & (np.abs(y) < p['body_half_width_m'])
            for xi, yi, b in zip(x, y, body):
                cv2.circle(img, px(xi, yi), 2, (110, 110, 110) if b else (255, 255, 255), -1)
        if fresh and o.detected:
            cv2.circle(img, px(o.x_m, o.y_m), 9, (0, 0, 255), 2)
            cv2.line(img, px(o.x_m, o.y_m - o.width_m / 2), px(o.x_m, o.y_m + o.width_m / 2), (0, 0, 255), 4)

        lines = [f'scan: {"OK" if n_pts else "NO DATA"}  points={n_pts}  yaw_offset={p["lidar_yaw_offset_rad"]:+.3f} rad']
        if not fresh:
            lines.append('/lidar/obstacle: NO DATA (is obstacle_node running?)')
        else:
            lines.append(f'own  : {"x=%.2f y=%+.2f w=%.2f m" % (o.x_m, o.y_m, o.width_m) if o.detected else "-"}')
            lines.append(f'left : {"x=%.2f m" % o.left_x_m if o.left_x_m >= 0 else "-"}   beside={o.left_beside}')
            lines.append(f'right: {"x=%.2f m" % o.right_x_m if o.right_x_m >= 0 else "-"}   beside={o.right_beside}')
            if o.detected:
                lines.append(f'bearing={math.degrees(o.bearing_rad):+.1f} deg (0=front, +left)')
        for i, t in enumerate(lines):
            cv2.putText(img, t, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.imshow('tt02 lidar view', img)
        if cv2.waitKey(1) in (27, ord('q')):
            rclpy.shutdown()


def main():
    rclpy.init()
    node = LidarView()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    cv2.destroyAllWindows()
