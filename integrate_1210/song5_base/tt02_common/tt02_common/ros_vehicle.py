"""ROS 노드에서 vehicle.yaml 값 읽기. launch 가 tt02_bringup/config/vehicle.yaml 을 parameters 에 넣어 줘야 함.

기본값 없이 선언한다: yaml 을 안 넣고 켜면 어떤 값이 빠졌는지 말하고 노드가 멈춤 (옛 기본값으로 조용히 도는 것 방지).
"""
from rclpy.parameter import Parameter

from .vehicle import FIELDS, from_dict

_TYPES = {'steer_angle_rad': Parameter.Type.DOUBLE_ARRAY, 'steer_us': Parameter.Type.DOUBLE_ARRAY}


def load_vehicle(node):
    d = {}
    for k in FIELDS:
        name = 'vehicle.' + k
        if not node.has_parameter(name):
            node.declare_parameter(name, _TYPES.get(k, Parameter.Type.DOUBLE))
        p = node.get_parameter(name)
        d[k] = None if p.type_ == Parameter.Type.NOT_SET else p.value
    try:
        v = from_dict(d)
    except ValueError as e:
        node.get_logger().fatal(f"{e}  (launch 에 tt02_bringup/config/vehicle.yaml 을 넣었는지 확인)")
        raise
    node.get_logger().info(f"차 모델: 좌 최대 {v.max_left:.3f} rad(반경 {v.r_min_left():.2f} m), "
                           f"우 {v.max_right:.3f} rad({v.r_min_right():.2f} m), 중앙 {v.center_us:.0f} µs")
    return v
