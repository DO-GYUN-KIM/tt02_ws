"""갈림길(미션 7) 판단 코어 (12-08). ROS 없이 numpy 만. fork_node.py 와 bag 재생이 같이 씀.

규칙 (도균 12-08)
  - 표지판 A = 왼쪽 길, B = 오른쪽 길. 차는 갈림길 직전 3차선 구간(상자 구간)의 가운데 차선으로 들어오고,
    섬(가운데 육각형) 앞에서 왼쪽 차선(A) 또는 오른쪽 차선(B)으로 옮겨야 한다.
  - 다수결로 정하되 마지막(가까운) frame 에 큰 가중치. 멀리서는 A/B 가 뒤집혀 잡히는 일이 있음 (det_v8c).

투표 (ForkVote)
  - 한 frame 의 fork_a / fork_b 검출 중 점수 가장 높은 것 하나만 (같은 표지판에 두 class 가 겹쳐 나오는 일이 있음).
  - 표 무게 w = conf * (h / h_ref) ** size_pow   (h = 상자 높이 px. 가까울수록 상자가 커서 무게가 커짐)
  - 누적 점수 S <- S * exp(-dt / tau) + w   (오래된 표는 tau 초 시간상수로 줄어듦 = 마지막 frame 가중)
  - 결정 = 점수 큰 쪽. 점수 합 >= s_min 이고 큰 쪽 비율 >= r_min 일 때만 '정함'.
  - 확정(lock): 표지판 상자 높이 >= h_lock 인 frame 이 n_lock 장 나오면, 또는 큰 표지판(h >= h_seen)을 n_seen 장 본 뒤
    lost_s 초 동안 안 보이면 (= 표지판 옆을 지나감). 확정 뒤에는 바뀌지 않음.
  - 무장(arm): arm() 을 부른 뒤의 표만 셈 (회피 시작 = 상자 구간 진입). 무장 전 pre_s 초 표도 넣음
    (표지판이 첫 상자보다 먼저 보일 수 있어서). 갈림길 밖(위쪽 직선, 출발점 등)의 오검출을 막는 장치.
바닥 글자 (road_a / road_b)
  - 두 길 바닥에 늘 둘 다 그려져 있어 '어느 길로 가라'는 정보는 없음. 어느 길이 A 쪽인지만 알려줌.
  - 그래서 투표에는 안 쓰고 확인용: 확정 뒤 고른 길 글자가 차 앞(|Y| 작음)에 보이면 check_ok.
"""
import math

FORK_A, FORK_B, ROAD_A, ROAD_B = 3, 4, 9, 10       # det_v8c 클래스 번호
NONE, A, B = 0, 1, 2

DEFAULT = dict(
    conf_min=0.25,      # box_det_node conf 와 같게
    h_min=12.0,         # 이보다 작은 표지판 상자는 버림 [px] (멀리 4 m 넘는 것, 벽 그림)
    u_margin=8.0,       # 화면 좌우 끝 이 안에 붙은 상자는 버림 [px] (잘린 표지판)
    h_ref=20.0,         # 무게 기준 높이 [px] (약 2.2 m)
    size_pow=2.0,       # 무게 = (h/h_ref)^2 -> 1.1 m(h 약 40) 표 1장 = 2.2 m 표 4장
    tau=1.5,            # 표 시간상수 [s]
    s_min=1.5,          # 결정에 필요한 점수 합
    r_min=0.7,          # 큰 쪽 비율
    h_lock=24.0,        # 확정 높이 [px] (표지판 약 1.8 m 앞). 녹화 재생: 24~40 모두 틀림 0, 24 가 가장 일찍 (차선 옮길 거리 확보)
    n_lock=3,           # 확정 높이 상자 장 수
    h_seen=28.0,        # 이만큼 큰 표지판을 n_seen 장 본 뒤 lost_s 동안 안 보이면 확정
    n_seen=3,           # (12-01 녹화: 차가 멈춘 사이 표지판을 바꾸는 손이 한 장 크게 잡혀 멀리서 확정된 일 -> 3장)
    lost_s=0.6,
    pre_s=3.0,          # 무장 전 이만큼 지난 표도 넣음 [s]
    default=B,          # 표가 모자란 채 확정해야 할 때 (force_lock) 고를 길
)


class ForkVote:
    def __init__(self, cfg=None):
        self.c = dict(DEFAULT)
        if cfg:
            self.c.update(cfg)
        self.reset()

    def reset(self):
        self.S = [0.0, 0.0, 0.0]          # index A, B
        self.t = None
        self.armed = False
        self.locked = False
        self.choice = NONE
        self.n_big = 0
        self.t_big = None                 # 큰 표지판 마지막으로 본 시각
        self.n_seen = 0
        self.hist = []                    # 무장 전 표 (t, cls, w)
        self.t_lock = None
        self.why = ''
        self.n_votes = [0, 0, 0]
        self.check = None                 # 확정 뒤 바닥 글자 확인 결과 (True/False/None)

    # ---- 시간 ----
    def _decay(self, t):
        if self.t is not None and t > self.t:
            f = math.exp(-(t - self.t) / self.c['tau'])
            self.S[A] *= f; self.S[B] *= f
        self.t = t if self.t is None else max(self.t, t)

    def arm(self, t):
        if self.armed:
            return
        self.armed = True
        # 무장 전 오검출 카운터는 절대 넘기지 않음 (회피 시작하자마자 passed/near 조기 확정 방지)
        self.n_big = 0; self.n_seen = 0; self.t_big = None
        for (tv, k, w) in self.hist:      # 무장 전 pre_s 초 표
            if t - tv <= self.c['pre_s']:
                self._decay(tv); self.S[k] += w; self.n_votes[k] += 1
        self.hist = []

    def decision(self):
        s = self.S[A] + self.S[B]
        if s < self.c['s_min']:
            return NONE, s, 0.0
        k = A if self.S[A] >= self.S[B] else B
        r = self.S[k] / s
        return (k if r >= self.c['r_min'] else NONE), s, r

    def force_lock(self, t, why='force'):
        """갈림길 직전인데 아직 확정 못 함 -> 지금 점수로, 없으면 default"""
        if self.locked:
            return self.choice
        k, s, r = self.decision()
        if k == NONE:
            k = A if (self.S[A] > self.S[B]) else (B if self.S[B] > self.S[A] else self.c['default'])
        self._lock(t, k, why)
        return k

    def _lock(self, t, k, why):
        self.locked = True; self.choice = k; self.t_lock = t; self.why = why

    # ---- frame 하나 ----
    def update(self, t, dets, img_w=640):
        """dets = [(cls, conf, X, Y, u1, v1, u2, v2), ...] (box_det_node /det/boxes 와 같은 순서)
        반환 (choice, locked). choice 는 확정 전에도 현재 결정 (NONE 가능)."""
        c = self.c
        best = None
        road = []
        for d in dets:
            cl, cf, X, Y, u1, v1, u2, v2 = d[:8]
            cl = int(round(cl))
            if cl in (ROAD_A, ROAD_B) and cf >= c['conf_min']:
                road.append((cl, cf, X, Y))
            if cl not in (FORK_A, FORK_B) or cf < c['conf_min']:
                continue
            h = v2 - v1
            if h < c['h_min'] or u1 < c['u_margin'] or u2 > img_w - c['u_margin']:
                continue
            if best is None or cf > best[1]:
                best = (cl, cf, h)
        if not self.locked and best is not None:
            k = A if best[0] == FORK_A else B
            w = best[1] * (best[2] / c['h_ref']) ** c['size_pow']
            if self.armed:
                self._decay(t); self.S[k] += w; self.n_votes[k] += 1
                if best[2] >= c['h_seen']:
                    self.n_seen += 1
                    if self.n_seen >= c['n_seen']:
                        self.t_big = t
                if best[2] >= c['h_lock']:
                    self.n_big += 1
            else:
                self.hist.append((t, k, w)); self.hist = [x for x in self.hist if t - x[0] <= c['pre_s']]
        elif self.armed:
            self._decay(t)
        if self.armed and not self.locked:
            k, s, r = self.decision()
            if self.n_big >= c['n_lock'] and k != NONE:
                self._lock(t, k, 'near')
            elif self.t_big is not None and best is None and t - self.t_big >= c['lost_s']:
                self.force_lock(t, 'passed')
        if self.locked and self.check is None and road:
            want = ROAD_A if self.choice == A else ROAD_B
            near = [r for r in road if abs(r[3]) < 0.15 and r[2] < 1.2]   # 차 바로 앞 글자 (바닥 투영은 0.2 m 쯤 멀게 나옴)
            if near:
                self.check = any(r[0] == want for r in near)
        k, _, _ = self.decision()
        return (self.choice if self.locked else k), self.locked

    def state(self):
        k, s, r = self.decision()
        return dict(armed=self.armed, locked=self.locked, choice=self.choice if self.locked else k,
                    SA=self.S[A], SB=self.S[B], ratio=r, nA=self.n_votes[A], nB=self.n_votes[B], why=self.why, check=self.check)
