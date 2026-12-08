"""엔코더 주파수(Hz) 폐루프 속도 제어. ROS 없이 시험할 수 있게 순수 파이썬으로 둔다.

~/bin/src/motorloop.c(벤치에서 검증한 코드)를 옮긴 것이다.
- FreqEstimator: 상승 엣지 시각 -> 주파수. 최근 100 ms 엣지 전체에 직선을 최소제곱으로 맞춘다 (엣지 시각이 1 ms 단위로 끊겨 들어와서)
- FFTable: 목표 Hz별로 학습한 정상상태 출력(µs) 표. 점이 없으면 기본 직선을 쓴다
- QuadDecoder: 두 상(A, B)을 받으면 4X 위치·방향과 잡음에 강한 속도
- SpeedLoop: u = FF + P + 적분. 시작 오버슛 억제, 정지마찰 킥, 오프셋 학습, 과속 후 적분 방전
"""
import math
import os
from collections import deque

NEUTRAL_US = 1560.0


class FreqEstimator:
    NTS = 32                    # 보관 엣지 수
    WIN_NS = 100_000_000        # 최근 100 ms
    MIN_EDGE_NS = 1_000_000     # 1 kHz 초과 간격은 노이즈
    STALE_S = 0.3               # 이 시간 엣지가 없으면 0 Hz

    def __init__(self):
        self.ts = deque(maxlen=self.NTS)     # 엣지 시각(ns), 오래된 것 -> 최근
        self.f_est = 0.0
        self.last_edge_s = None

    def rise(self, t_ns, now_s):
        if self.ts:
            d = t_ns - self.ts[-1]
            if d < self.MIN_EDGE_NS:
                return
            if self.f_est > 0 and d < 0.4 * 1e9 / self.f_est:     # 평균 주기의 40% 미만이면 글리치
                return
        self.ts.append(t_ns)
        self.last_edge_s = now_s
        arr = list(self.ts)
        newest = arr[-1]
        n = 1
        while n < len(arr) and (n < 3 or newest - arr[-1 - n] <= self.WIN_NS):
            n += 1
        if n < 3:
            return
        edges = arr[-n:]                                      # 오래된 것부터
        oldest = edges[0]
        tm = (newest - oldest) / (n - 1)                      # 끝점 기반 평균 주기: 엣지 누락 판정 기준
        x = 0.0
        sx = sy = sxx = sxy = 0.0
        for i, t in enumerate(edges):
            if i > 0:
                d = t - edges[i - 1]
                x += math.floor(d / tm + 0.5) if d > 1.5 * tm else 1
            y = float(t - oldest)
            sx += x
            sy += y
            sxx += x * x
            sxy += x * y
        den = n * sxx - sx * sx
        if den <= 0:
            return
        period = (n * sxy - sx * sy) / den
        if period > 0:
            self.f_est = 1e9 / period

    def freq(self, now_s):
        if len(self.ts) < 3 or self.last_edge_s is None or now_s - self.last_edge_s > self.STALE_S:
            return 0.0
        return self.f_est

    def moving(self, now_s):
        """엣지가 두 개 이상 보이고 최근에도 들어오고 있으면 True (주파수가 계산되기 전에도 움직임을 알아본다)."""
        return len(self.ts) >= 2 and self.last_edge_s is not None and now_s - self.last_edge_s < self.STALE_S


class QuadDecoder:
    """두 상(A, B) 쿼드러처 디코더 (4X). ~/bin/src/motorloop.c의 quad_event와 같은 방식.
    - 상태기계: 정상 전환은 ±1, 두 비트가 한꺼번에 바뀌거나 같은 상태로 오면 오류로 버린다
    - 속도: 엣지 종류별(A↑, A↓, B↑, B↓) 추정기 4개로 따로 구해 평균 (1 ms 끊김 때문에 서로 다른 종류 엣지 간격은 못 믿음)
    - 잡음 엣지 거절: 위치가 최고(전진)·최저(후진) 기록을 새로 넘을 때만 속도 추정에 넣는다. 한 선의 짧은 잡음 펄스는 -1 뒤 +1로
      제자리로 돌아올 뿐이라 버려진다 (합성 시험: 400 Hz 잡음 펄스 10%에서 한 상 422±18 Hz -> 쿼드 399.9±0.2 Hz)
    """
    QT = [0, 1, -1, 0, -1, 0, 0, 1, 1, 0, 0, -1, 0, -1, 1, 0]   # [이전<<2 | 현재], 상태 = A<<1 | B, 전진 순서 00→01→11→10

    def __init__(self, line_a, a0=0, b0=0, direction=1):
        self.line_a = line_a
        self.a, self.b = int(a0), int(b0)
        self.dir = 1 if direction >= 0 else -1
        self.ests = [FreqEstimator() for _ in range(4)]
        self.pos, self.hi, self.lo, self.err = 0, 0, -1, 0

    def event(self, line, rising, t_ns, now_s):
        prev = (self.a << 1) | self.b
        if line == self.line_a:
            self.a = 1 if rising else 0
        else:
            self.b = 1 if rising else 0
        cur = (self.a << 1) | self.b
        d = 0 if cur == prev else self.QT[(prev << 2) | cur]
        if not d:
            self.err += 1
            return
        self.pos += d
        k = (0 if line == self.line_a else 2) + (0 if rising else 1)
        if self.pos > self.hi:
            self.hi, self.lo = self.pos, self.pos - 1
            self.ests[k].rise(t_ns, now_s)
        elif self.pos < self.lo:
            self.lo, self.hi = self.pos, self.pos + 1
            self.ests[k].rise(t_ns, now_s)

    def freq(self, now_s):
        """한 상 펄스 기준 Hz (한 상 모드와 같은 단위)."""
        fs = [e.freq(now_s) for e in self.ests]
        fs = [f for f in fs if f > 0]
        return sum(fs) / len(fs) if fs else 0.0

    def moving(self, now_s):
        return any(e.moving(now_s) for e in self.ests)

    @property
    def last_edge_s(self):
        ts = [e.last_edge_s for e in self.ests if e.last_edge_s is not None]
        return max(ts) if ts else None

    @property
    def count(self):
        return self.dir * self.pos


class FFTable:
    """목표 Hz -> 필요했던 출력 µs. 점이 하나면 기본 기울기 직선, 둘 이상이면 보간, 범위 밖은 기본 기울기로 외삽."""

    def __init__(self, ff0=1806.6, slope=0.3687):
        self.ff0, self.slope = ff0, slope
        self.pts = []

    def load(self, path):
        pts = []
        try:
            with open(os.path.expanduser(path)) as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        pts.append((float(parts[0]), float(parts[1])))
        except (OSError, ValueError):
            pts = []
        self.pts = sorted(pts)
        return len(self.pts)

    def base(self, h):
        p = self.pts
        if not p:
            return self.ff0 + self.slope * h
        if len(p) == 1:
            return p[0][1] + self.slope * (h - p[0][0])
        if h < p[0][0]:
            return p[0][1] + self.slope * (h - p[0][0])
        if h > p[-1][0]:
            return p[-1][1] + self.slope * (h - p[-1][0])
        i = 0
        while i < len(p) - 2 and h > p[i + 1][0]:
            i += 1
        (h0, u0), (h1, u1) = p[i], p[i + 1]
        return u0 + (u1 - u0) / (h1 - h0) * (h - h0)


class SpeedLoop:
    def __init__(self, table, kp=0.6, ki=0.6, ilim=250.0, igate=30.0, pmax=0.0, adapt=0.5,
                 run_min=1570.0, umin=1860.0, umax=2000.0, ramp=200.0, grace=0.2, kick_rate=600.0,
                 giveup_s=1.5, acq_boost=4.0):
        self.table = table
        self.kp, self.ki, self.ilim, self.igate, self.pmax, self.adapt = kp, ki, ilim, igate, pmax, adapt
        self.run_min, self.umin, self.umax, self.ramp = run_min, umin, umax, ramp
        self.grace, self.kick_rate, self.giveup_s = grace, kick_rate, giveup_s
        self.acq_boost = acq_boost                # FF가 틀렸다고 확인된(킥이 켜진) 상태에서 목표에 닿기 전까지 적분 이득 배수
        self.reset()

    def reset(self):
        """속도 명령이 0이 되면 호출. 오프셋 학습값(ff_off)은 남긴다(같은 배터리 상태가 이어지므로)."""
        self.integ = 0.0
        self.reached = False
        self.moved_once = False
        self.kick_on = False
        self.giveup = False
        self.u_kick = 0.0
        self.start_t = None
        self.fs = 0.0
        self.u = NEUTRAL_US
        self.last_t = None
        if not hasattr(self, 'ff_off'):
            self.ff_off = 0.0

    def step(self, now_s, target, f, moving):
        """한 제어 주기. target(Hz)>0 이어야 한다. 새 출력 µs를 돌려준다.
        giveup이 True가 되면(킥을 해도 엣지가 안 보임 = 엔코더 신호 없음) 호출자가 열린 루프 표로 대체해야 한다."""
        dt = 0.02 if self.last_t is None else min(max(now_s - self.last_t, 1e-3), 0.1)
        self.last_t = now_s
        if self.start_t is None:
            self.start_t = now_s
        self.fs = f if self.fs == 0 else 0.5 * self.fs + 0.5 * f      # 가벼운 평활
        fs = self.fs
        e = target - fs
        uff = self.table.base(target) + self.ff_off
        if fs >= 0.9 * target:
            self.reached = True
        if moving:
            self.moved_once = True
        if not self.moved_once and now_s - self.start_t > self.grace:
            # FF 출력으로 grace초 안에 첫 엣지가 안 보이면 출력을 빠르게 올려 정지마찰을 넘긴다
            if not self.kick_on:
                self.kick_on = True
                self.u_kick = self.u
            self.u_kick += self.kick_rate * dt
            if now_s - self.start_t > self.grace + self.giveup_s:
                self.giveup = True
        startup = (not self.reached) and (not self.kick_on) and not (now_s - self.start_t > 1.0)
        ki = self.ki * (self.acq_boost if (self.kick_on and not self.reached) else 1.0)
        pterm = self.kp * e
        if startup and pterm > self.pmax:
            pterm = self.pmax
        cand = uff + pterm + ki * (self.integ + e * dt)
        if fs > 1.0 and (not startup or abs(e) < self.igate) and self.run_min < cand < self.umax:
            self.integ += e * dt
        if ki > 0 and abs(ki * self.integ) > self.ilim:
            self.integ = math.copysign(self.ilim / ki, self.integ)
        u_cmd = uff + pterm + ki * self.integ
        if self.kick_on and not self.moved_once and self.u_kick > u_cmd:
            u_cmd = self.u_kick
        u_cmd = min(u_cmd, self.umax)
        u_cmd = max(u_cmd, self.run_min)
        # 목표를 3% 넘게 초과했는데 적분이 양수면 매 주기 15%씩 줄인다 (외란 뒤 쌓인 보정 방전)
        if not startup and fs > 1.03 * target and self.integ > 0:
            self.integ *= 0.85
        # 오프셋 학습: 오차가 목표의 5% 이내일 때만 적분의 보정량을 FF 오프셋으로 넘긴다
        if not startup and self.reached and self.adapt > 0 and abs(e) < 0.05 * target:
            tr = self.adapt * dt
            self.ff_off += self.ki * self.integ * tr
            self.integ -= self.integ * tr
            self.ff_off = max(-150.0, min(150.0, self.ff_off))
        # 슬루: 올릴 때만 제한, 내릴 때는 즉시. 출발은 FF가 umin보다 낮으면 그 값으로, 아니면 umin으로 바로
        rmp = self.kick_rate if (self.kick_on and not self.moved_once) else self.ramp
        du = u_cmd - self.u
        if du > rmp * dt:
            du = rmp * dt
        if u_cmd > self.u and self.u < self.umin and not self.reached:
            self.u = min(u_cmd, self.umin)
        else:
            self.u += du
        return self.u
