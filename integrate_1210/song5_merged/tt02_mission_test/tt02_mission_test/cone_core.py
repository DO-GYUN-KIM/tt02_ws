"""콘 구간(미션 8) LiDAR 주행 계산 (12-09, ROS 없음). 도균 12-09 "AutoRace 꺼 많이 참고해".

출처: 국민대 AutoRace(LIMO) 11-14 cone_follow.py (ConeFollower) 와 11-15 cone_lane2.py (진입·끝·차선 복귀) 를
TT-02 에 맞게 옮김. 바뀐 것: 차 값(휠베이스 0.257, LiDAR 뒷축 앞 0.283, 조향 한계 좌 0.311 / 우 0.328 rad)은 vehicle.yaml,
LiDAR 점은 이미 차 기준(뒷축, x 앞, y 왼쪽)으로 바꿔 받음, 숫자는 전부 mission.yaml cone 노드 값.

1) LiDAR 점을 odom 좌표로 바꿔 mem_s 초 기억 (짧은 거리 dead reckoning 만 씀).
2) 이웃 점 간격 < clus_gap 인 덩어리 중 폭 <= cone_max_w 만 콘 (벽·큰 물체 제외).
3) 콘을 직전 중앙선 왼쪽/오른쪽으로 나누고, 앞뒤 가까운 좌우 짝의 중점 = 중앙선 점. 한쪽만 보이면 콘에서 반폭 떨어진 점.
4) 중앙선을 앞 lookahead 지점에서 지연 예측 pure pursuit.
5) 짝을 못 만들거나 지금 원호가 콘에 닿으면 Follow-the-Gap (버블 밖 가장 넓은 틈 가운데).
TODO TT-02 콘 간격·길 폭은 녹화로 확인 (width0, pair_w_min/max).
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ConeCfg:
    lidar_x: float = 0.283
    mem_s: float = 1.5
    clus_gap: float = 0.07
    cone_max_w: float = 0.20
    roi_back: float = -0.30
    roi_front: float = 1.40
    roi_side: float = 0.90
    pair_dx: float = 0.35
    pair_w_min: float = 0.25
    pair_w_max: float = 0.95
    width0: float = 0.50
    lookahead: float = 0.45
    delay: float = 0.18          # 조향 지연 [측정 12-04 약 180 ms]
    wheelbase: float = 0.257
    steer_left: float = 0.311
    steer_right: float = 0.328
    v: float = 0.30
    v_slow: float = 0.20
    bubble: float = 0.17         # 차 반폭 약 0.10 + 여유 TODO CAD 폭 확인
    min_conf_pts: int = 2
    max_range: float = 2.0
    mem_centroid: bool = False   # True = 스캔마다 콘 덩어리 가운데 1점 + 점 수만 기억 (계산 약 1/10)


class ConeFollower:
    def __init__(self, c=None):
        self.p = c or ConeCfg()
        self.mem = []
        self.pose = (0.0, 0.0, 0.0)
        self.center = None
        self.width = self.p.width0
        self.last_steer = 0.0
        self.mode = 'none'
        self.cones = np.zeros((0, 2))

    def reset(self):
        self.__init__(self.p)

    def update_pose(self, x, y, yaw):
        self.pose = (x, y, yaw)

    def add_points(self, P, t):
        """P = 차 기준 LiDAR 점 (N x 2, 뒷축, 각도 순서). 콘 덩어리만 odom 좌표로 기억."""
        p = self.p
        if P is None or len(P) == 0:
            self.mem = [m for m in self.mem if t - m[0] <= p.mem_s]
            return
        d = np.hypot(P[:, 0] - p.lidar_x, P[:, 1])
        P = P[(d > 0.05) & (d < p.max_range)]
        keep = self._cone_points(P)
        C = P[keep]
        W = np.ones(len(C))
        if p.mem_centroid and keep.any():
            C, W = self._centroids(P, keep)
        Q = self._to_odom(C) if len(C) else np.zeros((0, 2))
        self.mem.append((t, Q[:, 0], Q[:, 1], W))
        self.mem = [m for m in self.mem if t - m[0] <= p.mem_s]

    def _centroids(self, P, keep):
        """콘으로 남은 점(keep)을 덩어리별 (평균 1점, 점 수)로"""
        cut = np.flatnonzero(np.hypot(*np.diff(P, axis=0).T) > self.p.clus_gap) + 1
        G = [i for i in np.split(np.arange(len(P)), cut) if keep[i[0]]]
        return np.array([P[i].mean(0) for i in G]), np.array([len(i) for i in G], float)

    def _cone_points(self, P):
        keep = np.zeros(len(P), bool)
        i0 = 0
        for i in range(1, len(P) + 1):
            if i == len(P) or math.hypot(*(P[i] - P[i - 1])) > self.p.clus_gap:
                if math.hypot(*(P[i - 1] - P[i0])) <= self.p.cone_max_w:
                    keep[i0:i] = True
                i0 = i
        return keep

    def cones_odom(self):
        if not self.mem:
            return np.zeros((0, 2))
        pts = np.stack([np.concatenate([m[1] for m in self.mem]), np.concatenate([m[2] for m in self.mem])], 1)
        wts = np.concatenate([m[3] for m in self.mem])
        cones, cnt = [], []
        for q, w in zip(pts, wts):
            for k, c in enumerate(cones):
                if (c[0] - q[0]) ** 2 + (c[1] - q[1]) ** 2 < 0.06 ** 2:
                    n = cnt[k]; cones[k] = (c * n + q * w) / (n + w); cnt[k] = n + w
                    break
            else:
                cones.append(q.copy()); cnt.append(w)
        cones = [c for c, n in zip(cones, cnt) if n >= self.p.min_conf_pts]
        return np.array(cones) if cones else np.zeros((0, 2))

    def to_car(self, pts):
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        d = pts - np.array([x, y])
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)

    def _to_odom(self, pts):
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        return np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], 1)

    def _ref_y(self, xq):
        if self.center is None or len(self.center) < 1:
            return np.zeros_like(xq)
        cc = self.to_car(np.array(self.center)); cc = cc[np.argsort(cc[:, 0])]
        return np.interp(xq, cc[:, 0], cc[:, 1])

    def plan(self):
        p = self.p
        cones = self.cones_odom(); self.cones = cones
        if len(cones) == 0:
            self.mode = 'none'; return None
        cc = self.to_car(cones)
        cc = cc[(cc[:, 0] > p.roi_back) & (cc[:, 0] < p.roi_front) & (np.abs(cc[:, 1]) < p.roi_side)]
        if len(cc) == 0:
            self.mode = 'none'; return None
        ref = self._ref_y(cc[:, 0])
        L = cc[cc[:, 1] > ref]; R = cc[cc[:, 1] <= ref]
        mids, ws, usedR = [], [], set()
        for l in L:
            if len(R) == 0:
                break
            d = np.abs(R[:, 0] - l[0]); k = int(np.argmin(d))
            if d[k] < p.pair_dx and p.pair_w_min < l[1] - R[k, 1] < p.pair_w_max:
                mids.append(((l[0] + R[k, 0]) / 2, (l[1] + R[k, 1]) / 2)); ws.append(l[1] - R[k, 1]); usedR.add(k)
        if ws:
            self.width = 0.7 * self.width + 0.3 * float(np.median(ws))
        hw = self.width / 2
        for l in L:
            if not any(abs(l[0] - mx) < p.pair_dx and abs(l[1] - hw - my) < 0.2 for mx, my in mids):
                mids.append((l[0], l[1] - hw))
        for k, r in enumerate(R):
            if k not in usedR:
                mids.append((r[0], r[1] + hw))
        out = []
        for q in sorted(mids):
            if out and q[0] - out[-1][0] < 0.08:
                out[-1] = ((out[-1][0] + q[0]) / 2, (out[-1][1] + q[1]) / 2)
            else:
                out.append(tuple(q))
        path = np.array(out)
        self.mode = 'pair' if ws else 'single'
        self.center = [tuple(v) for v in self._to_odom(path)]
        return path

    def _gap_dir(self, cc):
        angs = np.linspace(-1.2, 1.2, 97)
        free = np.ones_like(angs, bool)
        for c in cc:
            dist = math.hypot(*c)
            if dist > 1.2 or c[0] < 0:
                continue
            half = math.asin(min(1.0, self.p.bubble / max(dist, 1e-3)))
            free &= np.abs(angs - math.atan2(c[1], c[0])) > half
        best, cur = (0, -1), None
        for i, f in enumerate(np.append(free, False)):
            if f and cur is None:
                cur = i
            if not f and cur is not None:
                if i - cur > best[1] - best[0] + 1:
                    best = (cur, i - 1)
                cur = None
        return None if best[1] < best[0] else float(angs[(best[0] + best[1]) // 2])

    def clamp(self, st):
        return max(-self.p.steer_right, min(self.p.steer_left, st))

    def command(self):
        """반환 (속도 m/s, 조향 rad, + 왼쪽)"""
        p = self.p
        path = self.plan()
        d = p.v * p.delay
        k = math.tan(self.last_steer) / p.wheelbase; dyaw = k * d
        px = d * (math.sin(dyaw) / dyaw if abs(dyaw) > 1e-6 else 1.0)
        py = d * ((1 - math.cos(dyaw)) / dyaw if abs(dyaw) > 1e-6 else 0.0)
        if path is None or len(path) == 0:
            self.mode = 'none'; steer = 0.0; v = p.v_slow
        else:
            pts = path[path[:, 0] > 0.05]
            if len(pts) == 0:
                pts = path[-1:]
            xq = px + p.lookahead
            if xq <= pts[-1, 0]:
                tx, ty = xq, float(np.interp(xq, pts[:, 0], pts[:, 1]))
            else:
                tx, ty = pts[-1]
            dx, dy = tx - px, ty - py
            c, s = math.cos(-dyaw), math.sin(-dyaw)
            lx, ly = c * dx - s * dy, s * dx + c * dy
            steer = math.atan(2 * p.wheelbase * ly / max(lx * lx + ly * ly, 0.04))
            v = p.v_slow if self.mode == 'single' else p.v
        if len(self.cones):
            cc = self.to_car(self.cones)
            hit = False
            for c in cc[(cc[:, 0] > 0.0) & (cc[:, 0] < 0.6)]:
                yarc = 0.5 * math.tan(steer) / p.wheelbase * c[0] ** 2
                if abs(c[1] - yarc) < p.bubble - 0.02 and c[0] < 0.45:
                    hit = True
            if hit or self.mode == 'none':
                gd = self._gap_dir(cc)
                if gd is not None:
                    steer = math.atan(2 * p.wheelbase * math.sin(gd) / 0.5); v = p.v_slow; self.mode = 'gap'
        steer = self.clamp(steer)
        self.last_steer = steer
        return v, steer


class ConeStage:
    """미션 노드가 콘 모드를 켠 뒤의 진행 (AutoRace cone_lane2 와 같은 순서).
    wait   : 차선 명령 그대로 (v_wait 상한). 좌·우 콘이 각각 1개 이상 앞 entry_x·옆 entry_y 안 -> cone
    cone   : ConeFollower. 앞·옆에 콘이 exit_hold_s 동안 없고 콘 구간 0.3 m 넘게 왔으면 -> rejoin
    rejoin : 차선 명령 조향을 v_rejoin 으로 따름. 조향이 rejoin_stable_s 동안 안정 or rejoin_max_m 넘으면 -> done
    done   : 끝 (미션 노드가 차선으로 돌림)
    wait 에서 wait_max_m 넘게 가도 콘 짝이 안 생기면 한쪽만 보여도 cone 으로 (TODO 녹화 확인)."""

    def __init__(self, f, entry_x=1.2, entry_y=0.6, exit_hold_s=0.6, v_wait=0.30, v_rejoin=0.20,
                 rejoin_stable_s=0.5, rejoin_dsteer=0.08, rejoin_steer_max=0.25, rejoin_max_m=0.5, wait_max_m=1.5,
                 cone_max_m=6.0, yolo_exit=False, yolo_exit_n=3, yolo_exit_s=0.5, yolo_seen_n=4, yolo_front_x=1.0):
        self.f = f
        self.c = dict(entry_x=entry_x, entry_y=entry_y, exit_hold_s=exit_hold_s, v_wait=v_wait, v_rejoin=v_rejoin,
                      rejoin_stable_s=rejoin_stable_s, rejoin_dsteer=rejoin_dsteer, rejoin_steer_max=rejoin_steer_max,
                      rejoin_max_m=rejoin_max_m, wait_max_m=wait_max_m, cone_max_m=cone_max_m,
                      yolo_exit=yolo_exit, yolo_exit_n=yolo_exit_n, yolo_exit_s=yolo_exit_s, yolo_seen_n=yolo_seen_n, yolo_front_x=yolo_front_x)
        self.reset()

    def reset(self):
        self.state = 'wait'; self.t_empty = None; self.s0 = None; self.lane_hist = []; self.nl = self.nr = 0
        self.y_max = 0; self.y_low = None; self.y_n = None
        self.f.reset()

    def set_yolo(self, t, n, n_front=0):
        """YOLO 한 프레임의 콘 개수 n, 그중 바닥 투영 앞 거리 <= yolo_front_x 인 개수 n_front.
        도균 12-10: 콘 주행 중 4개 이상 본 뒤 3개 이하가 0.5 s 이어지면 차선 복귀.
        12-10 녹화 14개 재생: 앞 1.0 m 안 콘 0개를 더해야 마지막 콘 쌍 전 조기 발동이 없음 (yolo_front_x 0 = 안 씀)"""
        self.y_n = n
        if self.state != 'cone':
            return
        self.y_max = max(self.y_max, n)
        if self.y_max >= self.c['yolo_seen_n'] and n <= self.c['yolo_exit_n'] and (self.c['yolo_front_x'] <= 0 or n_front == 0):
            self.y_low = self.y_low if self.y_low is not None else t
        else:
            self.y_low = None

    def yolo_exit_now(self, t):
        c = self.c
        return bool(c['yolo_exit'] and self.y_low is not None and t - self.y_low >= c['yolo_exit_s'])

    def near(self, x_lo=0.0):
        c = self.c
        cones = self.f.cones_odom()
        cc = self.f.to_car(cones) if len(cones) else np.zeros((0, 2))
        return cc[(cc[:, 0] > x_lo) & (cc[:, 0] < c['entry_x']) & (np.abs(cc[:, 1]) < c['entry_y'])] if len(cc) else cc

    def step(self, t, travel, lane_cmd):
        """lane_cmd = (v, steer) 차선 명령 또는 None. 반환 (v, steer) 또는 None(낼 것 없음)"""
        c = self.c
        if self.s0 is None:
            self.s0 = travel
        if lane_cmd is not None:
            self.lane_hist.append((t, lane_cmd[1]))
            self.lane_hist = [h for h in self.lane_hist if t - h[0] <= c['rejoin_stable_s']]
        if self.state == 'wait':
            a = self.near(); self.nl = int((a[:, 1] > 0).sum()) if len(a) else 0; self.nr = int((a[:, 1] < 0).sum()) if len(a) else 0
            if (self.nl >= 1 and self.nr >= 1) or (travel - self.s0 > c['wait_max_m'] and self.nl + self.nr >= 1):
                self.state = 'cone'; self.s0 = travel
            elif lane_cmd is None:
                return None
            else:
                return min(lane_cmd[0], c['v_wait']), lane_cmd[1]
        if self.state == 'cone' and self.yolo_exit_now(t):
            self.state = 'rejoin'; self.s0 = travel
        if self.state == 'cone':
            if len(self.near(-0.2)) == 0 and travel - self.s0 > 0.3:
                self.t_empty = self.t_empty if self.t_empty is not None else t
                if t - self.t_empty > c['exit_hold_s']:
                    self.state = 'rejoin'; self.s0 = travel
            else:
                self.t_empty = None
            if self.state == 'cone':
                if travel - self.s0 > c['cone_max_m']:
                    self.state = 'rejoin'; self.s0 = travel
                else:
                    return self.f.command()
        if self.state == 'rejoin':
            h = self.lane_hist
            stable = (lane_cmd is not None and len(h) >= 3 and h[-1][0] - h[0][0] >= 0.8 * c['rejoin_stable_s']
                      and max(x[1] for x in h) - min(x[1] for x in h) < c['rejoin_dsteer']
                      and max(abs(x[1]) for x in h) < c['rejoin_steer_max'])
            if stable or travel - self.s0 > c['rejoin_max_m']:
                self.state = 'done'
            elif lane_cmd is None:
                return 0.0, 0.0
            else:
                return min(lane_cmd[0], c['v_rejoin']), lane_cmd[1]
        return lane_cmd   # done: 차선 그대로 (미션 노드가 곧 차선 모드로 바꿈)
