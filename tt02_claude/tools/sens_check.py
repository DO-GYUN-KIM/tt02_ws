"""센서 확인 한 번에 (12-03): 카메라·LiDAR·엔코더·압축 영상을 노드 하나로 2.5초 동안 세어 Hz 판정.
예전 방식(ros2 topic hz 3개 + topic list 여러 번)은 10~25초 걸려서 바꿈. 종료 코드 0 = 필수 센서가 다 나옴(Hz 가 낮으면 경고만, 12-03 도균). 1 = 하나라도 아예 안 나옴.
사용: python3 sens_check.py [초=2.5]"""
import sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CompressedImage, LaserScan
from std_msgs.msg import Float32MultiArray

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 2.5
NEED = [('/camera/image_raw', Image, '카메라', 20.0), ('/scan', LaserScan, 'LiDAR', 7.0), ('/encoder/hz', Float32MultiArray, '엔코더', 30.0)]
rclpy.init(); n = rclpy.create_node('t2_sens_check')
ts = {t: [] for t, *_ in NEED}; ts['/camera/image_raw/compressed'] = []
for t, typ, *_ in NEED:
    n.create_subscription(typ, t, lambda m, t=t: ts[t].append(time.time()), qos_profile_sensor_data)
n.create_subscription(CompressedImage, '/camera/image_raw/compressed', lambda m: ts['/camera/image_raw/compressed'].append(time.time()), qos_profile_sensor_data)
end = time.time() + dur + 0.7          # 처음 0.7초는 연결 시간
while time.time() < end:
    rclpy.spin_once(n, timeout_sec=0.05)
bad = 0
def hz(v):
    v = [x for x in v if x > end - dur]
    return (len(v) - 1) / (v[-1] - v[0]) if len(v) > 2 else 0.0
for t, _, name, mn in NEED:
    h = hz(ts[t])
    if h <= 0.5:                           # 아예 안 나옴(안 켜짐) = 막음 (12-02 센서 빠진 녹화 사고)
        print(f'!! {name}: 안 나옴 -> 출발 안 함 (t2sens 확인)'); bad = 1
    elif h < mn:                           # 12-03 도균: 모자라도 경고만 하고 진행
        print(f'?? {name}: {h:.1f} Hz (보통 {mn:.0f} 이상, 경고만 하고 진행)')
    else:
        print(f'   {name}: {h:.1f} Hz')
hc = hz(ts['/camera/image_raw/compressed'])
print(f'   압축 영상: {hc:.1f} Hz' if hc > 5 else '!! 압축 영상 안 나옴 (녹화에 카메라 영상이 빠질 수 있음, 주행은 가능)')
n.destroy_node(); rclpy.try_shutdown()
sys.exit(bad)
