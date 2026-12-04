"""LiDAR 위치 계산 코어 (12-03): 엔코더+조향 예측 -> ICP(키프레임에 점-선 맞춤) -> 벽 각도로 방향 보정. ROS 없음.

11-30 도균 결정: odom = 엔코더 + 조향 + ICP, ICP 는 엔코더 예측에서 시작(prior). 12-02 도균: 벽 각도로 방향.
ICP 본체는 tools/icp_timing.py (11-24 icp_odom.py) 와 같은 점-선 가우스-뉴턴 + Huber.
좌표: odom = 노드를 켠 순간 뒷축 위치·방향이 원점. 점은 뒷축 기준(x 앞, y 왼쪽).
"""
import math
import numpy as np
from scipy.spatial import cKDTree

DEFAULT_CFG = dict(                        # 휠베이스는 vehicle.yaml (Vehicle) 에서 받음 (12-04 정리 C)
    icp_iters=30, icp_maxd=0.5, icp_min_match=30, icp_rms_max=0.03,
    icp_max_dxy=0.15, icp_max_dyaw=0.15,   # 엔코더 예측과 이만큼 넘게 다르면 ICP 결과를 안 믿음 [가정]
    icp_gain_xy=0.3, icp_gain_yaw=1.0,     # ICP 결과를 얼마나 믿을지: 거리는 엔코더가 정확(-2 % 보정 후)해서 위치는 조금만, 방향은 전부 [12-03 직진 녹화로 정함]
    kf_dist=0.25, kf_yaw=0.15,             # 키프레임 바꾸는 이동·회전 [tools/icp_timing.py 값]
    min_range=0.30, max_range=8.0,
    wall=True, wall_min_range=0.5, wall_inliers=40, wall_tol=0.02, wall_gate_deg=5.0, wall_gain=0.3,
)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def T(x):
    c, s = math.cos(x[2]), math.sin(x[2])
    return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1.0]])


def v(M):
    return np.array([M[0, 2], M[1, 2], math.atan2(M[1, 0], M[0, 0])])


def normals(P, tree, k=6):
    """점마다 법선과 '직선 위 점인가' (12-04: 점이 k 개보다 적으면 이웃 질의가 범위 밖을 가리켜 노드가 죽었음 -> 쓸 점 없음으로 반환)"""
    if len(P) < k:
        return np.zeros((len(P), 2)), np.zeros(len(P), bool)
    d, idx = tree.query(P, k=k)
    Q = P[idx] - P[idx].mean(1, keepdims=True)                     # (N,k,2)
    C = np.einsum('nki,nkj->nij', Q, Q)
    w, V = np.linalg.eigh(C)                                       # 오름차순
    N = V[:, :, 0]
    good = (w[:, 0] < 0.15 * w[:, 1]) & (d[:, -1] < 0.5)
    return N, good


def icp(src, ref, tree, N, good, x0, it=30, maxd=0.5, min_match=30):
    x = np.array(x0, float); m = None; e = np.zeros(1)
    for _ in range(it):
        c, s = math.cos(x[2]), math.sin(x[2]); R = np.array([[c, -s], [s, c]])
        S = src @ R.T + x[:2]; d, j = tree.query(S); m = (d < maxd) & good[j]
        if m.sum() < min_match:
            return x, int(m.sum()), np.inf
        n = N[j[m]]; e = np.sum((S[m] - ref[j[m]]) * n, 1)
        h = 0.05; w = np.where(np.abs(e) < h, 1.0, h / np.maximum(np.abs(e), 1e-9))
        dS = src[m] @ np.array([[-s, -c], [c, -s]]).T
        J = np.c_[n, np.sum(dS * n, 1)]
        H = (J * w[:, None]).T @ J + 1e-6 * np.eye(3); g = (J * w[:, None]).T @ e
        dx = -np.linalg.solve(H, g); x = x + dx
        if np.abs(dx).max() < 1e-5:
            break
        maxd = max(0.15, maxd * 0.8)
    return x, int(m.sum()), float(np.sqrt(np.mean(e ** 2)))


def wall_angle(P, min_range=0.5, inliers=40, tol=0.02, tries=60, rng=np.random.default_rng(0)):
    """가장 긴 직선(벽)의 방향 [rad, 0~pi/2 로 접음] 과 점 수. 없으면 (None, 0)"""
    Q = P[np.hypot(P[:, 0], P[:, 1]) > min_range]
    if len(Q) < inliers:
        return None, 0
    best = None; bn = 0
    for _ in range(tries):
        i, j = rng.choice(len(Q), 2, replace=False)
        d = Q[j] - Q[i]; L = math.hypot(*d)
        if L < 0.3:
            continue
        nrm = np.array([-d[1], d[0]]) / L
        inl = np.abs((Q - Q[i]) @ nrm) < tol
        k = int(inl.sum())
        if k > bn:
            bn, best = k, inl
    if best is None or bn < inliers:
        return None, bn
    R = Q[best]; c = R.mean(0); _, _, vt = np.linalg.svd(R - c)
    ang = math.atan2(vt[0][1], vt[0][0]) % (math.pi / 2)
    return ang, bn


class LidarOdom:
    def __init__(self, cfg, veh):
        self.veh = veh                     # tt02_common.vehicle.Vehicle
        self.c = dict(DEFAULT_CFG)
        if cfg:
            self.c.update(cfg)
        self.pose = np.zeros(3)            # odom 위치 (x, y, 방향)
        self.pred = np.zeros(3)            # 마지막 스캔 이후 엔코더 예측 이동 (차 기준)
        self.kf = None; self.kf_pose = None; self.tree = None; self.N = None; self.good = None
        self.last_pose_at_scan = np.zeros(3)
        self.wall0 = None                  # 처음 벽 각도 (차 기준) + 그때 방향
        self.info = dict(icp_ok=0, nm=0, rms=float('nan'), wall_used=0, wall_dev=float('nan'), kf=0, scan_ok=0)
        self.n_bad = 0                     # 점이 모자라 버린 스캔 수 (12-04)

    def predict(self, ds, steer):
        """엔코더 거리 ds [m] + 조향 [rad] 로 위치를 미리 옮김 (스캔 사이)"""
        dyaw = self.veh.yaw_rate_step(ds, steer)
        th = self.pose[2] + dyaw / 2
        self.pose = self.pose + np.array([ds * math.cos(th), ds * math.sin(th), dyaw])
        self.pose[2] = wrap(self.pose[2])

    def on_scan(self, P):
        """P = 뒷축 기준 점 (N,2). 반환 info"""
        c = self.c
        r = np.hypot(P[:, 0], P[:, 1]); P = P[(r > c['min_range']) & (r < c['max_range'])]
        info = dict(icp_ok=0, nm=0, rms=float('nan'), wall_used=0, wall_dev=float('nan'), kf=self.info['kf'],
                    scan_ok=int(len(P) >= c['icp_min_match']))
        if not info['scan_ok']:
            # 12-04: 쓸 점이 ICP 최소 매칭 수보다 적은 스캔(빈 스캔, 1~5점)은 버림. 기준 스캔(키프레임)은 그대로 두고
            # 위치는 엔코더 예측만으로 이어 감. 멈추는 판단은 미션 노드(mission_base)가 '마지막 정상 스캔 시각'으로 함
            self.n_bad += 1
            self.info = info; return info
        if self.kf is None:
            self._set_kf(P)
            self.info = info; return info
        # 엔코더 예측 = 지금 pose (predict 가 이미 옮김). 키프레임 기준 상대 위치로 바꿔 ICP 시작점으로
        guess = v(np.linalg.inv(T(self.kf_pose)) @ T(self.pose))
        x, nm, rms = icp(P, self.kf, self.tree, self.N, self.good, guess, c['icp_iters'], c['icp_maxd'], c['icp_min_match'])
        info['nm'] = nm; info['rms'] = rms
        ok = nm >= c['icp_min_match'] and rms < c['icp_rms_max'] and \
            math.hypot(x[0] - guess[0], x[1] - guess[1]) < c['icp_max_dxy'] and abs(wrap(x[2] - guess[2])) < c['icp_max_dyaw']
        if ok:
            xf = np.array([guess[0] + c['icp_gain_xy'] * (x[0] - guess[0]), guess[1] + c['icp_gain_xy'] * (x[1] - guess[1]),
                           guess[2] + c['icp_gain_yaw'] * wrap(x[2] - guess[2])])
            self.pose = v(T(self.kf_pose) @ T(xf)); info['icp_ok'] = 1
        # 벽 각도로 방향 보정: 처음 본 벽 방향(차 기준)이 지금 얼마나 돌았나 (90° 단위로 접음)
        if c['wall']:
            a, n = wall_angle(P, c['wall_min_range'], c['wall_inliers'], c['wall_tol'])
            if a is not None:
                if self.wall0 is None:
                    self.wall0 = (a, self.pose[2])
                else:
                    meas = self.wall0[1] - (a - self.wall0[0])          # 벽이 차 기준으로 -d 돌면 차는 +d 돈 것
                    dev = wrap(meas - self.pose[2]); dev = (dev + math.pi / 4) % (math.pi / 2) - math.pi / 4
                    info['wall_dev'] = math.degrees(dev)
                    if abs(dev) < math.radians(c['wall_gate_deg']):
                        self.pose[2] = wrap(self.pose[2] + c['wall_gain'] * dev); info['wall_used'] = 1
        d = v(np.linalg.inv(T(self.kf_pose)) @ T(self.pose))
        if math.hypot(d[0], d[1]) > c['kf_dist'] or abs(d[2]) > c['kf_yaw'] or not ok:
            # ICP 실패 때도 새 기준으로 바꾸는 건 그대로 (안 바꾸면 예측이 기준에서 멀어져 계속 실패).
            # 단 새 스캔에 직선 위 점이 최소 매칭 수보다 적으면 기준으로 못 쓰니 옛 기준 유지 (12-04)
            if self._set_kf(P):
                info['kf'] = self.info['kf'] + 1
        self.info = info
        return info

    def _set_kf(self, P):
        """P 를 기준 스캔으로. 직선 위 점이 icp_min_match 보다 적으면 바꾸지 않고 False"""
        tree = cKDTree(P); N, good = normals(P, tree)
        if int(good.sum()) < self.c['icp_min_match']:
            return False
        self.kf = P; self.kf_pose = self.pose.copy(); self.tree = tree; self.N, self.good = N, good
        return True
