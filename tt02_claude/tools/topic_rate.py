"""토픽 Hz 재기 (ros2 topic hz 대신, 출력이 확실히 나오게). 사용: python3 topic_rate.py /lane/points 30"""
import sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message

topic = sys.argv[1]; dur = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
rclpy.init(); n = rclpy.create_node('topic_rate')
t_end = time.time() + 5
typ = None
while time.time() < t_end and typ is None:
    for name, types in n.get_topic_names_and_types():
        if name == topic:
            typ = types[0]
    rclpy.spin_once(n, timeout_sec=0.2)
if typ is None:
    print(f'{topic}: 토픽 없음'); sys.exit(1)
ts = []
n.create_subscription(get_message(typ), topic, lambda m: ts.append(time.time()), qos_profile_sensor_data)
t_end = time.time() + dur
while time.time() < t_end:
    rclpy.spin_once(n, timeout_sec=0.1)
if len(ts) < 2:
    print(f'{topic}: {len(ts)}개 (안 나옴)')
else:
    import numpy as np
    d = np.diff(ts)
    print(f'{topic}: 평균 {(len(ts) - 1) / (ts[-1] - ts[0]):.1f} Hz, 느린 5% 간격 {np.percentile(d, 95) * 1e3:.0f} ms ({1 / np.percentile(d, 95):.1f} Hz), {len(ts)}개/{dur:.0f}s')
