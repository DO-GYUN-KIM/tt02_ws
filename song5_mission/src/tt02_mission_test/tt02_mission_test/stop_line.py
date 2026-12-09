"""정지선까지 남은 거리: 카메라로 본 흰 가로선을 odom 좌표에 고정하고, 선이 화면에서 사라진 뒤에는 odom 으로 셈 (12-06).

도균 12-06 "세 가지 적용해" (근거: 학교컴 mission_sm_1204/odom_line_check.md, bag 22개·91패스, LiDAR ICP만):
  1) 선 위치는 차 앞 anchor_max_x(0.8 m) 안쪽에서 본 값으로만 고정하고, 선이 화면에서 사라질 때까지 계속 갱신.
     1.25 m 에서 고정하면 앞바퀴 5 cm 안 30 %, 0.8 m 이면 79 % [측정 외삽]. 먼 곳일수록 카메라 pitch 오차가 커짐
     (pitch 1° = 1.25 m 에서 약 7 cm, 0.55 m 에서 약 0.9 cm [계산]).
  2) 회전 속도 |yaw rate| >= max_yaw_rate_deg(10°/s) 인 장면은 고정에 쓰지 않음 (회전 중 고정 시 +6~9 cm 튐 [측정]).
  3) 그날 카메라 pitch 확인: fit_pitch() — 직선에서 흰 가로선 하나를 지나가는 녹화로, 카메라 거리 변화가
     odom 이동량과 맞는 pitch 를 찾음 (줄자 불필요). 날짜별 21.0 / 21.1 / 23.0° 로 달랐음 [계산].
odom 축척 오차는 1 m 당 약 0.5 cm [측정 14회] 라서 선이 사라진 뒤 남은 약 0.26 m 는 odom 으로 충분.
엔코더 거리만으로 세지 않음 (도균 금지). 여기 odom = lidar_odom 노드의 /odom.

ROS 없음 (녹화 재생·시험과 차 노드가 같은 코드). 좌표: 차 = 뒷축 가운데, X 앞, Y 왼쪽. odom 자세 (x, y, yaw).
"""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class AnchorCfg:
    anchor_max_x: float = 0.8          # 이보다 먼 관측은 고정에 안 씀 [측정 12-06, 위 1)]
    anchor_min_x: float = 0.0          # 카메라 바닥 시야 시작(약 0.52 m) 보다 작게 두면 끔
    max_yaw_rate_deg: float = 10.0     # 이 이상 돌고 있으면 고정에 안 씀 [측정 12-06, 위 2)]
    keep_n: int = 5                    # 최근 이만큼의 관측 중앙값을 고정값으로 (계속 갱신)
    max_jump: float = 0.10             # 고정된 선과 이만큼 넘게 다른 관측은 다른 선으로 보고 버림 [가정]
    wheel_ahead: float = 0.257         # 뒷축 -> 앞바퀴 중심 (= 휠베이스). 노드가 vehicle.yaml wb 로 채움


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass
class LineAnchor:
    """흰 가로선 하나를 odom 좌표에 고정. observe() 로 카메라 관측을 넣고, remaining() 으로 앞바퀴 -> 선 거리."""
    cfg: AnchorCfg = field(default_factory=AnchorCfg)
    pts: list = field(default_factory=list)     # [(px, py, nx, ny)] odom 좌표 선 위 점과 선의 법선(차 진행 방향 쪽)
    n_far: int = 0
    n_turn: int = 0
    turn_pts: list = field(default_factory=list)  # 회전 중 관측 (직선 관측이 하나도 없을 때만 대신 씀, 도균 12-06 카드)
    n_jump: int = 0

    def reset(self):
        self.pts.clear(); self.turn_pts.clear(); self.n_far = self.n_turn = self.n_jump = 0

    @property
    def fixed(self):
        return len(self.pts) > 0 or len(self.turn_pts) > 0

    @property
    def from_turn(self):
        """True 면 지금 고정값이 회전 중 관측에서 나옴 (직선 관측 없음). 녹화 재생 7/96 패스가 이 경우 [측정 12-06]."""
        return not self.pts and len(self.turn_pts) > 0

    def anchor(self):
        """(점 x, y, 법선 nx, ny) — 최근 keep_n 개 중앙값. 없으면 None."""
        src = self.pts if self.pts else self.turn_pts
        if not src:
            return None
        A = np.array(src[-self.cfg.keep_n:])
        p = np.median(A[:, :2], axis=0); n = np.median(A[:, 2:], axis=0); n = n / max(1e-9, np.linalg.norm(n))
        return float(p[0]), float(p[1]), float(n[0]), float(n[1])

    def observe(self, pose, yaw_rate, x_line, slope=0.0):
        """pose: 영상 시각의 차 자세 (x, y, yaw) [odom], yaw_rate [rad/s].
        x_line: 차 가운데(Y=0)에서 선 가까운 쪽 끝까지 앞 거리 [m] (뒷축 기준). slope: 선 X = x_line + slope * Y.
        반환: 'used' | 'far' | 'turn' | 'jump'."""
        c = self.cfg
        if x_line > c.anchor_max_x or x_line < c.anchor_min_x:
            self.n_far += 1; return 'far'
        turning = abs(math.degrees(yaw_rate)) >= c.max_yaw_rate_deg
        R = _rot(pose[2])
        p = np.array(pose[:2]) + R @ np.array([x_line, 0.0])
        n = R @ (np.array([1.0, -slope]) / math.hypot(1.0, slope))   # 선 X - slope*Y = c 의 법선 (앞쪽)
        if turning:
            # 직선 관측이 이미 있으면 버림. 없으면 회전 관측끼리 모아 둠 (anchor 가 대신 씀)
            self.n_turn += 1
            if not self.pts:
                self.turn_pts.append((float(p[0]), float(p[1]), float(n[0]), float(n[1])))
            return 'turn'
        a = self.anchor() if self.pts else None
        if a is not None and abs((p[0] - a[0]) * a[2] + (p[1] - a[1]) * a[3]) > c.max_jump:
            self.n_jump += 1; return 'jump'
        self.pts.append((float(p[0]), float(p[1]), float(n[0]), float(n[1])))
        return 'used'

    def remaining(self, pose):
        """앞바퀴 중심 -> 선 가까운 쪽 끝 거리 [m] (선 법선 방향). + = 아직 선 앞, - = 넘음. 고정 전이면 None."""
        a = self.anchor()
        if a is None:
            return None
        w = np.array(pose[:2]) + _rot(pose[2]) @ np.array([self.cfg.wheel_ahead, 0.0])
        return float((a[0] - w[0]) * a[2] + (a[1] - w[1]) * a[3])


# ---------------- 카메라 pitch 확인 (위 3)) ----------------

def x_of_row(v, pitch_deg, fy, cy, cam_h, cam_x):
    """왜곡 보정된 영상 행 v (화면 가운데 열) -> 바닥 앞 거리 X [m] (뒷축 기준). park_vision.ground_xy 와 같은 식 (Y=0)."""
    a = math.radians(pitch_deg) + np.arctan((np.asarray(v, float) - cy) / fy)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(a > 1e-3, cam_x + cam_h / np.tan(a), np.nan)


def row_of_x(x, pitch_deg, fy, cy, cam_h, cam_x):
    """x_of_row 의 반대: 바닥 앞 거리 -> 영상 행. 차가 쓴 pitch 로 투영된 거리를 원래 행으로 되돌릴 때 씀."""
    a = np.arctan(cam_h / (np.asarray(x, float) - cam_x))
    return cy + fy * np.tan(a - math.radians(pitch_deg))


def fit_pitch(passes, fy, cy, cam_h, cam_x, lo=15.0, hi=30.0, step=0.01, x_max=1.3):
    """passes: [(rows, travel), ...] 한 패스 = 같은 선 하나를 다가가며 본 장면들.
    rows: 그 선의 영상 행 v (왜곡 보정), travel: 첫 장면부터 odom 이동 거리 [m] (차 진행 방향).
    맞는 pitch 면 '카메라 거리 + 이동 거리' 가 패스 안에서 일정 (선은 바닥에 고정). 패스별 분산 합이 가장 작은 pitch.
    반환 dict(pitch, rms_cm, n, per_pass) — per_pass 는 패스마다 따로 맞춘 pitch (흩어짐 확인용)."""
    def cost(p, R, S):
        X = x_of_row(R, p, fy, cy, cam_h, cam_x)
        m = np.isfinite(X) & (X < x_max)
        if m.sum() < 3:
            return np.nan, 0
        z = X[m] + S[m]
        return float(((z - z.mean()) ** 2).sum()), int(m.sum())

    grid = np.arange(lo, hi + step / 2, step)
    P = [(np.asarray(r, float), np.asarray(s, float)) for r, s in passes if len(r) >= 3]
    if not P:
        return None
    tot = np.zeros(len(grid)); cnt = np.zeros(len(grid)); per = []
    for R, S in P:
        cs = np.array([cost(p, R, S) for p in grid])
        c = np.nan_to_num(cs[:, 0], nan=np.inf)
        tot += c; cnt = np.maximum(cnt, cs[:, 1])
        per.append(float(grid[int(np.argmin(c))]) if np.isfinite(c).any() else float('nan'))
    i = int(np.argmin(tot))
    n = sum(cost(grid[i], R, S)[1] for R, S in P)
    return dict(pitch=float(grid[i]), rms_cm=float(math.sqrt(tot[i] / max(1, n)) * 100), n=int(n), passes=len(P),
                per_pass=per)


def cross_line(P, x_lo=0.45, x_hi=1.3, half=0.20, min_cover=0.8, bin_w=0.01, tol=0.015, max_slope=0.35):
    """바닥 흰 점 P (N x 2, 뒷축 기준) 에서 차 앞을 가로지르는 가장 가까운 흰 선 X = c + slope * Y 를 찾음.
    차 가운데 ±half 폭의 min_cover 이상을 덮어야 선으로 인정 (글자·마름모는 폭을 다 못 덮음, 녹화 확인 12-04).
    반환 dict(x=가까운 끝 X (Y=0), slope, cover) 또는 None. 오프라인 pitch 확인용 (차에서는 lane_points 상자를 씀)."""
    if P is None or len(P) == 0:
        return None
    m = (P[:, 0] >= x_lo) & (P[:, 0] <= x_hi) & (np.abs(P[:, 1]) <= half)
    Q = P[m]
    if len(Q) < 10:
        return None
    nb = int(round(2 * half / bin_w))
    for x0 in np.arange(x_lo, x_hi, 0.005):                 # 가까운 쪽부터: 처음 폭을 덮는 위치 ≈ 선 가까운 끝 (±tol)
        best = None
        for s in np.linspace(-max_slope, max_slope, 15):
            r = Q[:, 0] - (x0 + s * Q[:, 1])
            inl = np.abs(r) < tol
            if inl.sum() < 10:
                continue
            cov = len(np.unique(np.floor((Q[inl, 1] + half) / bin_w).astype(int))) / nb
            if cov >= min_cover and (best is None or cov > best[1]):
                best = (s, cov)
        if best is not None:
            return dict(x=float(x0), slope=float(best[0]), cover=float(best[1]))
    return None


def split_passes(t, x, yaw_rate, travel, max_yaw_rate_deg=10.0, min_n=5, max_gap_s=0.3, min_drop=0.15):
    """장면별 (시각, 보인 선 X, 회전 속도, 누적 이동) -> 한 선을 다가간 패스들 [(idx 배열), ...].
    회전 중 장면은 뺌. X 가 다시 커지거나(다음 선) 시간이 끊기면 새 패스."""
    out, cur = [], []
    for i in range(len(t)):
        ok = np.isfinite(x[i]) and abs(math.degrees(yaw_rate[i])) < max_yaw_rate_deg
        if not ok:
            continue
        if cur and (t[i] - t[cur[-1]] > max_gap_s or x[i] > x[cur[-1]] + 0.10):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return [np.array(c) for c in out if len(c) >= min_n and x[c[0]] - x[c[-1]] >= min_drop]
