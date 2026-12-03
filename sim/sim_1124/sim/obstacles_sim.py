"""장애물·라바콘·라이다 흉내 [시뮬레이션]. 상자 = 축 정렬 직사각형, 콘 = 원."""
import math, json, pathlib
import numpy as np

W = pathlib.Path(__file__).resolve().parents[1]


class Obstacles:
    """boxes: (cx, cy, sx, sy) [m], cones: (cx, cy), cone_r: 라이다 높이(약 10 cm) 콘 단면 반경 [가정]"""

    def __init__(self, boxes=(), cones=(), cone_r=0.04):
        self.B = np.array(boxes, float).reshape(-1, 4); self.C = np.array(cones, float).reshape(-1, 2); self.r = cone_r

    def ray(self, o, ang, rmax=12.0):
        dx, dy = np.cos(ang), np.sin(ang); best = np.full(len(ang), rmax)
        for cx, cy, sx, sy in self.B:
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (cx - sx / 2 - o[0]) / dx; t2 = (cx + sx / 2 - o[0]) / dx
                t3 = (cy - sy / 2 - o[1]) / dy; t4 = (cy + sy / 2 - o[1]) / dy
                tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4)); tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
            hit = (tmax >= tmin) & (tmin > 0)
            best = np.where(hit & (tmin < best), tmin, best)
        for cx, cy in self.C:
            fx, fy = o[0] - cx, o[1] - cy
            b = fx * dx + fy * dy; c = fx * fx + fy * fy - self.r ** 2; disc = b * b - c
            t = -b - np.sqrt(np.maximum(disc, 0))
            hit = (disc >= 0) & (t > 0)
            best = np.where(hit & (t < best), t, best)
        return best

    def lidar(self, pose, rng, x_lidar=0.283, sigma=0.01):
        """RPLIDAR C1 흉내: 720점(0.5°), 뒷축 앞 x_lidar [CAD 0.281~0.285]. 반환: 뒷축 기준 점 (장애물에 맞은 것만; 벽·사람 없음)"""
        x, y, th = pose
        o = np.array([x + x_lidar * math.cos(th), y + x_lidar * math.sin(th)])
        a_loc = np.linspace(-math.pi, math.pi, 720, endpoint=False)
        r = self.ray(o, a_loc + th)
        ok = r < 11.9
        r = r[ok] + rng.normal(0, sigma, ok.sum())
        return np.c_[x_lidar + r * np.cos(a_loc[ok]), r * np.sin(a_loc[ok])]

    def occluded(self, cam_xy, P):
        """카메라 -> 점 P(세계) 선분이 상자를 지나면 가려짐 (상자가 시선보다 높다고 가정)"""
        m = np.zeros(len(P), bool)
        if len(self.B) == 0 or len(P) == 0:
            return m
        D = P - cam_xy
        for cx, cy, sx, sy in self.B:
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (cx - sx / 2 - cam_xy[0]) / D[:, 0]; t2 = (cx + sx / 2 - cam_xy[0]) / D[:, 0]
                t3 = (cy - sy / 2 - cam_xy[1]) / D[:, 1]; t4 = (cy + sy / 2 - cam_xy[1]) / D[:, 1]
                tmin = np.maximum(np.minimum(t1, t2), np.minimum(t3, t4)); tmax = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))
            m |= (tmax >= tmin) & (tmin > 0) & (tmin < 1)
        return m

    def clearance(self, pose, body=((-0.06, 0.37), (-0.10, 0.10))):
        """차체 직사각형(뒷축 기준, [가정])과 장애물 사이 최소 거리 (음수 = 닿음)"""
        x, y, th = pose; cs, sn = math.cos(th), math.sin(th)
        u = np.linspace(body[0][0], body[0][1], 9); v = np.linspace(body[1][0], body[1][1], 5)
        U, V = np.meshgrid(u, v); edge = (U == u[0]) | (U == u[-1]) | (V == v[0]) | (V == v[-1])
        lx, ly = U[edge], V[edge]
        Pw = np.c_[x + lx * cs - ly * sn, y + lx * sn + ly * cs]
        best = 9.0
        for cx, cy, sx, sy in self.B:
            ax_, ay_ = np.abs(Pw[:, 0] - cx) - sx / 2, np.abs(Pw[:, 1] - cy) - sy / 2
            dd = np.hypot(np.maximum(ax_, 0), np.maximum(ay_, 0))
            dd = np.where((ax_ < 0) & (ay_ < 0), -0.01, dd)
            # 상자 꼭짓점이 차체 안에 들어온 경우
            for qx, qy in ((cx - sx / 2, cy - sy / 2), (cx + sx / 2, cy - sy / 2), (cx - sx / 2, cy + sy / 2), (cx + sx / 2, cy + sy / 2)):
                lq = ((qx - x) * cs + (qy - y) * sn, -(qx - x) * sn + (qy - y) * cs)
                if body[0][0] < lq[0] < body[0][1] and body[1][0] < lq[1] < body[1][1]:
                    best = min(best, -0.01)
            best = min(best, float(dd.min()))
        for cx, cy in self.C:
            q = (cx - x, cy - y); lxq = q[0] * cs + q[1] * sn; lyq = -q[0] * sn + q[1] * cs
            ddx = max(body[0][0] - lxq, 0, lxq - body[0][1]); ddy = max(body[1][0] - lyq, 0, lyq - body[1][1])
            best = min(best, math.hypot(ddx, ddy) - self.r)
        return best


def load_layout(name, box_size=(0.30, 0.30), cones=False, snap=True, lanes_y=(0.4225, 0.9425, 1.4625)):
    """11-24 bag에서 뽑은 배치. name: hi_2 / hi_3 / lo_3 / none. 상자 크기는 파라미터 (실측 전 0.30 m [추정])"""
    boxes = []
    if name and name != "none":
        J = json.load(open(W / "out" / "obstacles" / "objects.json", encoding="utf-8"))
        for o in J["objects"]:
            if o["n_scans"] >= 20 and 4.5 < o["cx"] < 8.5 and o["cy"] < 1.9 and o["run"][4:8] == name:
                cy = min(lanes_y, key=lambda ly: abs(ly - o["cy"])) if snap else o["cy"]   # 라이다 위치 오차 ±0.3 m라 가까운 차로 가운데로 붙임 [가정]
                boxes.append((o["cx"], cy, box_size[0], box_size[1]))
    cs = json.load(open(W / "out" / "obstacles" / "cones_merged.json", encoding="utf-8"))["cones"] if cones else []
    return Obstacles(boxes, cs)
