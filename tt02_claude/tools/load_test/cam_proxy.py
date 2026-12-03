# 카메라 대리. usb_cam 대신 bag의 JPEG를 미리 풀어 두고(시작 때 한 번) rgb8 원본 /camera/image_raw를 30 Hz로 냄.
# usb_cam처럼 녹화용 /camera/image_raw/compressed(JPEG 압축)도 매 프레임 만들어 냄 (usb_cam의 압축 부하 흉내).
# header.stamp = 지금 시각 -> 뒤 노드에서 지연 계산 가능. camera_info는 bag 것을 그대로.
import sys, time, numpy as np, cv2, rclpy, rosbag2_py
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image, CompressedImage, CameraInfo

def load(bag, n=300):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    r.set_filter(rosbag2_py.StorageFilter(topics=['/camera/image_raw/compressed', '/camera/camera_info']))
    F, info = [], None
    while r.has_next() and len(F) < n:
        t, d, _ = r.read_next()
        if t.endswith('compressed'):
            m = deserialize_message(d, CompressedImage); F.append(cv2.cvtColor(cv2.imdecode(np.frombuffer(m.data, np.uint8), 1), cv2.COLOR_BGR2RGB))
        elif info is None: info = deserialize_message(d, CameraInfo)
    return F, info

class Cam(Node):
    def __init__(self, bag, hz):
        super().__init__('camera_proxy')
        self.F, self.info = load(bag); self.i = 0
        self.p = self.create_publisher(Image, '/camera/image_raw', qos_profile_sensor_data)
        self.pc = self.create_publisher(CompressedImage, '/camera/image_raw/compressed', qos_profile_sensor_data)
        self.pi = self.create_publisher(CameraInfo, '/camera/camera_info', 10)
        self.create_timer(1.0 / hz, self.tick)
        self.get_logger().info(f'{len(self.F)} frames {self.F[0].shape}, {hz} Hz')
    def tick(self):
        f = self.F[self.i % len(self.F)]; self.i += 1
        st = self.get_clock().now().to_msg()
        m = Image(); m.header.stamp = st; m.header.frame_id = 'camera'; m.height, m.width = f.shape[:2]
        m.encoding = 'rgb8'; m.step = f.shape[1] * 3; m.data = f.tobytes(); self.p.publish(m)
        c = CompressedImage(); c.header = m.header; c.format = 'rgb8; jpeg compressed bgr8'
        c.data = cv2.imencode('.jpg', cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(); self.pc.publish(c)
        self.info.header = m.header; self.pi.publish(self.info)

def main():
    rclpy.init(); n = Cam(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 30.0)
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
