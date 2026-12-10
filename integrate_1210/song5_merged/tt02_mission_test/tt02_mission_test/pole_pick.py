"""12-10 도균 아이디어: YOLO 갈림길 표지판(fork_a/b) 방향 + LiDAR 얇은 덩어리 = 섬 표지판 기둥.

ROS 없이 시험할 수 있게 계산만 둔다 (avoid_node 가 부름).
- 표지판 상자 가로 가운데 -> 카메라 방위 (camera_info K, D 로 왜곡 보정. cv2 없으면 바늘구멍 근사)
- 표지판 거리 = fork_h_k / 상자 높이 (거리 창만 거르는 데 씀)
- 가장 가까운 LiDAR 스캔(차 기준 점)에서 4 cm 격자로 덩어리를 묶고
  방위 차 <= tol_deg (카메라 방위에 cam_off_deg 보정), 폭 <= max_w, 거리 창 안, YOLO 상자(box) 방위 ±box_excl_deg 밖
- 후보가 여럿이면 pick: near = 표지판 방위에 가장 가까운 것 / far = 가장 먼 것
  (12-10 녹화 5개: 섬 위에 표지판이 두 개(앞 = 우리가 보는 파란 표지판, 뒤 = 반대쪽 표지판).
   앞 기둥이 섬 앞 끝에서 0.09~0.20 m 뒤라 near 가 맞음. far 는 뒤 표지판을 잡을 수 있음)
- 확정: 최근 n_conf 개 후보가 gate 안에 모이면 그 중앙값 (회피 좌표계)
"""
import math
import numpy as np
try:                       # 12-11: 맨 위에서 미리 불러옴. 함수 안에서 처음 부르면 회피 중 첫 표지판 때 import 로 노드가 멈춘 것으로 추정 (12-10 저녁 녹화 7판 0.5~1 s)
    import cv2
except Exception:
    cv2 = None

DEFAULT_CFG = dict(tol_deg=4.0, cam_off_deg=-2.2, max_w=0.08, min_pts=2, box_excl_deg=3.0,
                   dist_lo=0.5, dist_hi=1.6, dist_pad=0.3, pick='near', n_conf=3, gate=0.10, keep=15,
                   sign_cls=(3, 4), sign_conf=0.35, sign_min_h=14.0, box_cls=11, box_conf=0.4, fork_h_k=44.0,
                   x_min=0.3, x_max=4.0, y_max=1.2, cell=0.04)


def clusters(P, cell=0.04):
    """차 기준 점 (N,2) -> 덩어리 목록 (8-이웃 격자 묶음)."""
    P = np.asarray(P, float).reshape(-1, 2)
    if not len(P):
        return []
    k = np.floor(P / cell).astype(int)
    key = {}
    for i, kk in enumerate(map(tuple, k)):
        key.setdefault(kk, []).append(i)
    lab = {}
    out = []
    for start in key:
        if start in lab:
            continue
        stack = [start]; lab[start] = len(out); idx = []
        while stack:
            c = stack.pop(); idx += key[c]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in key and nb not in lab:
                        lab[nb] = lab[start]; stack.append(nb)
        out.append(P[idx])
    return out


def bearing_deg(u, v, K, D=None):
    """영상 점 -> 카메라 광축 기준 왼쪽 + 방위 [deg]."""
    K = np.asarray(K, float).reshape(3, 3)
    x = None
    if cv2 is not None and D is not None and len(D):
        try:
            p = cv2.undistortPoints(np.array([[[u, v]]], np.float32), K, np.asarray(D, float)).reshape(2)
            x = float(p[0])
        except Exception:
            x = None
    if x is None:
        x = (u - K[0, 2]) / K[0, 0]
    return math.degrees(math.atan2(-x, 1.0))


def pick(P, D, K, Dist, cam, cfg):
    """P: 차 기준 LiDAR 점, D: /det/boxes 행 (cls, conf, X, Y, u1, v1, u2, v2), cam: (cam_x, cam_y, cam_yaw_deg).
    돌려줌: (x, y) 차 기준 기둥 또는 None, 정보 dict."""
    c = cfg
    signs = [r for r in D if int(round(r[0])) in c['sign_cls'] and r[1] >= c['sign_conf'] and r[7] - r[5] >= c['sign_min_h']
             and r[4] >= 8.0 and r[6] <= 632.0]
    if not signs:
        return None, dict(why='표지판 없음')
    q = max(signs, key=lambda r: r[1])
    cx, cy, cyaw = cam
    b_sign = bearing_deg((q[4] + q[6]) / 2.0, q[7], K, Dist) + cyaw - c['cam_off_deg']
    dist = c['fork_h_k'] / max(1.0, float(q[7] - q[5]))
    b_box = [bearing_deg((r[4] + r[6]) / 2.0, r[7], K, Dist) + cyaw - c['cam_off_deg']
             for r in D if int(round(r[0])) == c['box_cls'] and r[1] >= c['box_conf']]
    P = np.asarray(P, float).reshape(-1, 2)
    P = P[(P[:, 0] > c['x_min']) & (P[:, 0] < c['x_max']) & (np.abs(P[:, 1]) < c['y_max'])]
    lo = c['dist_lo'] * dist - c['dist_pad']; hi = c['dist_hi'] * dist + c['dist_pad']
    cand = []
    for C in clusters(P, c['cell']):
        if len(C) < c['min_pts']:
            continue
        w = float(max(np.ptp(C[:, 0]), np.ptp(C[:, 1])))
        m = C.mean(0)
        bl = math.degrees(math.atan2(m[1] - cy, m[0] - cx)); rng = math.hypot(m[0] - cx, m[1] - cy)
        if w > c['max_w'] or abs(bl - b_sign) > c['tol_deg'] or not (lo < rng < hi):
            continue
        if any(abs(bl - bb) < c['box_excl_deg'] for bb in b_box):
            continue
        cand.append((abs(bl - b_sign), rng, float(m[0]), float(m[1])))
    if not cand:
        return None, dict(why='후보 없음', b_sign=b_sign, dist=dist)
    best = max(cand, key=lambda z: z[1]) if c['pick'] == 'far' else min(cand, key=lambda z: z[0])
    return (best[2], best[3]), dict(why='', b_sign=b_sign, dist=dist, n=len(cand))


class PoleTrack:
    """회피 좌표계 후보 모음 -> 확정 기둥 s, d."""
    def __init__(self, cfg):
        self.c = cfg; self.reset()

    def reset(self):
        self.pts = []; self.conf = None

    def add(self, s, d):
        c = self.c
        self.pts = (self.pts + [(float(s), float(d))])[-int(c['keep']):]
        A = np.array(self.pts)
        n = int(c['n_conf'])
        if self.conf is None:
            if len(A) < n:
                return None
            W = A[-n:]; m = np.median(W, 0)
            if np.max(np.hypot(W[:, 0] - m[0], W[:, 1] - m[1])) > c['gate']:
                return None
            self.conf = (float(m[0]), float(m[1]))
            return self.conf
        ok = np.hypot(A[:, 0] - self.conf[0], A[:, 1] - self.conf[1]) < 1.5 * c['gate']
        if ok.any():
            m = np.median(A[ok], 0); self.conf = (float(m[0]), float(m[1]))
        return self.conf
