# 지연·처리시간 기록. 결과 CSV: 벽시계 t, 항목, 값(ms). 
#  lane_lat: 카메라 stamp -> /lane/points 도착 (카메라 대리가 stamp=발행 시각)
#  steer_gap: /lane/points 도착 -> 바로 다음 /lane_follow/steer_rad 도착
#  auto_gap: steer 도착 -> 다음 /drive_auto 도착,  drive_gap: /drive_auto -> 다음 /drive 도착
#  lane_ms, icp_ms, <model>_ms: 각 노드가 스스로 잰 처리 시간
import sys, time, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32, Float32MultiArray
from ackermann_msgs.msg import AckermannDriveStamped

class Probe(Node):
    def __init__(self, out):
        super().__init__('load_probe'); self.f = open(out, 'w'); self.f.write('t,key,ms\n')
        self.last = {}
        S = self.create_subscription
        S(PointCloud2, '/lane/points', self.on_pts, 1)
        S(Float32, '/lane_follow/steer_rad', lambda m: self.gap('steer', 'pts', 'steer_gap'), 10)
        S(AckermannDriveStamped, '/drive_auto', lambda m: self.gap('auto', 'steer', 'auto_gap'), 10)
        S(AckermannDriveStamped, '/drive', lambda m: self.gap('drive', 'auto', 'drive_gap'), 10)
        S(Float32, '/lane/proc_ms', lambda m: self.w('lane_ms', m.data), 10)
        S(Float32MultiArray, '/icp/ms', lambda m: self.w('icp_ms', m.data[0]), 10)
        for k in ('lane_seg', 'sign_det'):
            S(Float32MultiArray, f'/{k}/ms', lambda m, k=k: (self.w(f'{k}_pre', m.data[0]), self.w(f'{k}_gpu', m.data[1]),
                                                             self.w(f'{k}_post', m.data[2]), self.w(f'{k}_lat', m.data[3])), 10)
    def now(self): return self.get_clock().now().nanoseconds
    def w(self, k, v): self.f.write(f'{time.time():.3f},{k},{v:.3f}\n')
    def on_pts(self, m):
        self.w('lane_lat', (self.now() - (m.header.stamp.sec * 10**9 + m.header.stamp.nanosec)) * 1e-6); self.last['pts'] = self.now()
    def gap(self, me, prev, key):
        t = self.now()
        if prev in self.last: self.w(key, (t - self.last.pop(prev)) * 1e-6)
        self.last[me] = t

def main():
    rclpy.init(); n = Probe(sys.argv[1])
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
    finally: n.f.close()
if __name__ == '__main__': main()
