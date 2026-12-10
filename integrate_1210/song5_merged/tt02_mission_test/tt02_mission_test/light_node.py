"""신호등 앞면 색 노드 (도균 12-09).

/det/boxes 에 신호등 상자(light_go / light_stop, conf >= light_conf)가 있을 때만 마지막 카메라 이미지를 풀어
상자 안 가장 오른쪽 켜진 불(앞면) 색을 냄. 신호등이 안 보이면 이미지를 풀지 않음 (부하 거의 없음).
출력 /light/front Float32MultiArray [색 코드 (0 없음 1 빨강 2 노랑 3 초록), 덩어리 수, 상자 높이 px]
상태머신은 색 코드 3 을 'light_front_go' 한 프레임으로 셈 (mission.yaml 마지막 신호등 단계).
"""
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Float32MultiArray

from .light_core import CODE, default_cfg, front_color

LIGHT_IDS = (5, 6)      # det_v8c: 5 light_stop, 6 light_go


class LightNode(Node):
    def __init__(self):
        super().__init__('light')
        d = default_cfg()
        self.declare_parameter('image_topic', '/camera/image_raw/compressed')
        self.declare_parameter('light_conf', 0.3)
        for k in ('s_min', 'v_min', 'h_red_lo', 'h_red_hi', 'min_px'):
            self.declare_parameter(k, int(d[k]))
        for k in ('min_area_frac', 'pad_frac', 'col_tol'):
            self.declare_parameter(k, float(d[k]))
        self.declare_parameter('h_yel', list(d['h_yel']))
        self.declare_parameter('h_grn', list(d['h_grn']))
        self.declare_parameter('side', d['side'])
        self.declare_parameter('lit_v90', int(d['lit_v90']))   # 12-10 방법1: 덩어리 밝기 상위 10% 가 이 값 이상이어야 켜진 불 (0 = 끔)
        self.declare_parameter('pick', d['pick'])               # 12-10 방법1: right = 켜진 불 중 가장 오른쪽 / bright = 예전 (평균 밝기 최대)
        self.img = None
        self.create_subscription(CompressedImage, self.get_parameter('image_topic').value, self.on_img, qos_profile_sensor_data)
        self.create_subscription(Float32MultiArray, '/det/boxes', self.on_det, 10)
        self.pub = self.create_publisher(Float32MultiArray, '/light/front', 10)
        self.get_logger().info('신호등 앞면 색 노드: 신호등 상자 안 가장 오른쪽 켜진 불 색을 /light/front 로 냄')

    def cfg(self):
        g = lambda n: self.get_parameter(n).value
        c = {k: g(k) for k in ('s_min', 'v_min', 'h_red_lo', 'h_red_hi', 'min_px', 'min_area_frac', 'pad_frac', 'col_tol', 'side', 'lit_v90', 'pick')}
        c['h_yel'] = tuple(g('h_yel')); c['h_grn'] = tuple(g('h_grn'))
        return c

    def on_img(self, m):
        self.img = m.data          # 풀지 않고 들고만 있음

    def on_det(self, m):
        d = list(m.data)
        if len(d) < 2:
            return
        best = None
        for i in range(int(d[1])):
            c = d[2 + 8 * i: 10 + 8 * i]
            if len(c) == 8 and int(c[0]) in LIGHT_IDS and c[1] >= self.get_parameter('light_conf').value:
                if best is None or (c[7] - c[5]) > (best[7] - best[5]):
                    best = c       # 가장 큰(가까운) 신호등 하나
        if best is None or self.img is None:
            self.pub.publish(Float32MultiArray(data=[0.0, 0.0, 0.0])); return
        try:
            im = cv2.imdecode(np.frombuffer(bytes(self.img), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return
            col, bl = front_color(im, tuple(best[4:8]), self.cfg())
            self.pub.publish(Float32MultiArray(data=[float(CODE[col]), float(len(bl)), float(best[7] - best[5])]))
        except Exception as e:
            self.get_logger().error(f'light_node 처리 오류(무시하고 계속): {type(e).__name__}: {e}', throttle_duration_sec=2.0)


def main():
    rclpy.init()
    n = LightNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.try_shutdown()
