"""LiDAR 위치 노드 (12-03): 엔코더 + 조향 예측 -> ICP -> 벽 각도 방향 보정. 회피·주차(MissionNode)의 유일한 위치원.
차 모델(휠베이스, LiDAR 장착값, 엔코더 환산)은 tt02_bringup/config/vehicle.yaml (12-04 정리 C).

입력  /scan, /encoder/hz [hz, 마지막 에지 후 s, 누적 카운트], /lane_follow/steer_rad (예측용, 낸 조향)
출력  /odom (nav_msgs/Odometry, frame odom -> base_link = 뒷축)
      /lidar_odom/state Float32MultiArray [x, y, 방향, ICP 성공, 맞은 점, rms m, 처리 ms, 벽 사용, 벽 차이°, 키프레임 수]
모든 숫자는 config/lidar_odom.yaml.
"""
import math
import time
import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.encoder import EncoderDistance
from tt02_common.geom import scan_xy
from tt02_common.ros_vehicle import load_vehicle
from .lidar_odom_core import LidarOdom, DEFAULT_CFG


class LidarOdomNode(Node):
    def __init__(self):
        super().__init__('lidar_odom')
        for k, v in DEFAULT_CFG.items():
            self.declare_parameter(k, v)
        self.declare_parameter('pub_hz', 0.0)   # /odom 내보내는 최대 Hz (12-10). 0 = 제한 없음
        self.pub_hz = float(self.get_parameter('pub_hz').value)
        self.last_pub = None
        self.veh = load_vehicle(self)
        g = lambda n: self.get_parameter(n).value
        self.lo = LidarOdom({k: g(k) for k in DEFAULT_CFG}, self.veh)
        self.enc = EncoderDistance(self.veh.enc_m_per_count, max_step=0.2)
        self.steer = 0.0
        self.n_ok = 0; self.n_scan = 0; self.ms = []
        self.pub = self.create_publisher(Odometry, '/odom', 10)
        self.pub_st = self.create_publisher(Float32MultiArray, '/lidar_odom/state', 10)
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 50)
        self.create_subscription(Float32, '/lane_follow/steer_rad', lambda m: setattr(self, 'steer', float(m.data)), 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(10.0, self.report)
        self.get_logger().info('lidar_odom 시작: 엔코더+조향 예측 -> ICP -> 벽 각도')

    def g(self, n):
        return self.get_parameter(n).value

    def on_enc(self, m):
        if len(m.data) < 3:
            return
        ds = self.enc.step(float(m.data[2]))
        if ds > 0:
            self.lo.predict(ds, self.steer)
            self.publish(m)

    def on_scan(self, msg):
        t0 = time.perf_counter()
        P = scan_xy(msg, self.veh, float(self.g('max_range')))
        info = self.lo.on_scan(P)
        ms = (time.perf_counter() - t0) * 1e3
        self.n_scan += 1; self.n_ok += info['icp_ok']; self.ms.append(ms)
        x, y, th = self.lo.pose
        self.pub_st.publish(Float32MultiArray(data=[float(v) for v in (
            x, y, th, info['icp_ok'], info['nm'], info['rms'], ms, info['wall_used'], info['wall_dev'], info['kf'])]))
        self.publish(msg)

    def publish(self, msg):
        now = self.get_clock().now()
        if self.pub_hz > 0 and self.last_pub is not None and \
                (now - self.last_pub).nanoseconds * 1e-9 < 1.0 / self.pub_hz - 0.002:
            return   # 위치 계산은 계속, 내보내기만 건너뜀
        self.last_pub = now
        x, y, th = self.lo.pose
        o = Odometry(); o.header.stamp = now.to_msg(); o.header.frame_id = 'odom'; o.child_frame_id = 'base_link'
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        self.pub.publish(o)

    def report(self):
        if self.ms:
            a = np.array(self.ms[-100:])
            self.get_logger().info(f'ICP 성공 {self.n_ok}/{self.n_scan}, 처리 중앙 {np.median(a):.1f} / 최대 {a.max():.1f} ms, '
                                   f'위치 ({self.lo.pose[0]:.2f}, {self.lo.pose[1]:.2f}) 방향 {math.degrees(self.lo.pose[2]):.1f}°')


def main():
    rclpy.init()
    n = LidarOdomNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
