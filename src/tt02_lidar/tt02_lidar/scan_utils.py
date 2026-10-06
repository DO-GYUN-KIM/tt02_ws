import numpy as np


def scan_to_xy(scan, yaw_offset=0.0, x_offset=0.0):
    """LaserScan -> 차체 좌표 (x 전방, y 좌측). yaw_offset은 C1 장착 방향 보정."""
    r = np.asarray(scan.ranges, dtype=np.float32)
    a = scan.angle_min + np.arange(len(r)) * scan.angle_increment + yaw_offset
    ok = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max)
    r, a = r[ok], a[ok]
    return r * np.cos(a) + x_offset, r * np.sin(a)
