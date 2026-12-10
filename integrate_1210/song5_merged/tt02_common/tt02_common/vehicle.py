"""차 모델 한 곳 (12-04 정리 C). 모든 노드가 tt02_bringup/config/vehicle.yaml 의 같은 값을 씀.

전에는 같은 값이 노드마다 따로 있었음: 최대 조향 lane_follow atan(0.257/0.72), drive 표 ±0.33 rad,
주차 r_min 0.74, 회피 좌 0.84 / 우 0.79 m. 이 파일과 vehicle.yaml 이 그것을 대신한다.

규칙
  - 조향각 delta [rad], + = 왼쪽. 제어기·계획기는 각도(또는 곡률)만 쓰고 µs 는 drive 출력단(to_us) 한 곳에서만.
  - 조향 표 steer_angle_rad 는 "그 µs 를 줬을 때 실제 바퀴 각" (원 돌기 실측 반경 R -> atan(wb/R)). 오름차순.
  - 최대각은 표의 양 끝: 왼쪽 = 마지막 값, 오른쪽 = -(첫 값). 따로 적지 않음 (두 곳에 적으면 또 어긋남).
ROS 없이 import 된다 (시뮬·테스트에서 같은 코드).
"""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Vehicle:
    wb: float                              # 휠베이스 [m]
    steer_angle_rad: list                  # 실제 바퀴 각 [rad], 오름차순 (오른쪽 끝 ... 0 ... 왼쪽 끝)
    steer_us: list                         # 같은 길이 µs
    enc_m_per_count: float                 # 엔코더 1 카운트 = 이만큼 [m] (쿼드러처)
    lidar_x: float                         # 뒷축 -> LiDAR, 앞 + [m]
    lidar_y: float
    lidar_yaw: float                       # LiDAR 0° 방향이 차 앞에서 돈 각 [rad]
    lidar_self_r: float                    # LiDAR 에서 이 거리 안 점은 차 자기 몸 [m]
    cam_x: float                           # 뒷축 -> 카메라 렌즈 [m]
    cam_y: float
    cam_h: float                           # 렌즈 높이 [m]
    cam_pitch_deg: float                   # 아래로 숙인 각 [deg]
    cam_yaw_deg: float
    body_center_ahead: float               # 뒷축 -> 차체 가운데 [m]
    _a: np.ndarray = field(init=False, repr=False)
    _u: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        a = np.asarray(self.steer_angle_rad, float); u = np.asarray(self.steer_us, float)
        if len(a) != len(u) or len(a) < 3:
            raise ValueError(f"vehicle.steer_angle_rad({len(a)})·steer_us({len(u)}) 길이가 같고 3 이상이어야 함")
        if np.any(np.diff(a) <= 0):
            raise ValueError("vehicle.steer_angle_rad 는 오름차순이어야 함 (오른쪽 끝 음수 ... 왼쪽 끝 양수)")
        if not (a[0] < 0 < a[-1]) or not np.any(np.isclose(a, 0.0)):
            raise ValueError("vehicle.steer_angle_rad 에 음수 끝·0·양수 끝이 있어야 함")
        if self.wb <= 0 or self.enc_m_per_count <= 0:
            raise ValueError("vehicle.wb, enc_m_per_count 는 양수")
        self._a, self._u = a, u

    # ---- 조향 한계 (표 끝에서 계산) ----
    @property
    def max_left(self):
        return float(self._a[-1])

    @property
    def max_right(self):
        return float(-self._a[0])

    @property
    def center_us(self):
        return float(np.interp(0.0, self._a, self._u))

    def clip(self, delta):
        """조향각을 실제 낼 수 있는 범위로 (좌우 따로)"""
        return max(-self.max_right, min(self.max_left, float(delta)))

    def to_us(self, delta):
        """조향각 [rad] -> 서보 µs. 표 사이는 직선 보간, 밖은 끝값 (drive_node 만 부름)"""
        return float(np.interp(self.clip(delta), self._a, self._u))

    # ---- 곡률·반경 ----
    def r_min_left(self):
        return self.wb / math.tan(self.max_left)

    def r_min_right(self):
        return self.wb / math.tan(self.max_right)

    def kappa_max(self, side):
        """side +1 왼쪽 / -1 오른쪽 최대 곡률 [1/m] (뒷축)"""
        return math.tan(self.max_left if side > 0 else self.max_right) / self.wb

    def steer_from_kappa(self, k):
        return self.clip(math.atan(self.wb * k))

    def yaw_rate_step(self, ds, delta):
        """자전거 모델: ds 만큼 갈 때 방향 변화 [rad]"""
        return ds / self.wb * math.tan(delta)


FIELDS = [f for f in Vehicle.__dataclass_fields__ if not f.startswith('_')]


def from_dict(d):
    """{'wb': .., 'steer_angle_rad': [..], ...} -> Vehicle. 빠진 값이 있으면 이름을 알려 주고 멈춤 (숨은 기본값 없음)."""
    miss = [k for k in FIELDS if k not in d or d[k] is None]
    if miss:
        raise ValueError(f"vehicle.yaml 에 값이 없음: {', '.join('vehicle.' + k for k in miss)}")
    return Vehicle(**{k: (list(d[k]) if k in ('steer_angle_rad', 'steer_us') else float(d[k])) for k in FIELDS})


def load_yaml(path=None):
    """ROS 없이 vehicle.yaml 읽기 (시뮬·녹화 분석 도구용). path 없으면 설치된 tt02_bringup -> 저장소 순서로 찾음."""
    import os
    import yaml
    if path is None:
        cands = []
        try:
            from ament_index_python.packages import get_package_share_directory
            cands.append(os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'vehicle.yaml'))
        except Exception:
            pass
        here = os.path.dirname(os.path.abspath(__file__))
        cands.append(os.path.join(here, '..', '..', 'tt02_bringup', 'config', 'vehicle.yaml'))
        path = next((c for c in cands if os.path.exists(c)), None)
        if path is None:
            raise FileNotFoundError('vehicle.yaml 을 못 찾음: ' + ', '.join(cands))
    with open(path) as f:
        y = yaml.safe_load(f)
    return from_dict(y['/**']['ros__parameters']['vehicle'])
