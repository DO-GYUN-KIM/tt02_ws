"""speed_loop 시험: 모터 모델(1차 지연 + 정지마찰 문턱 + 배터리별 이득/오프셋)과 1 ms로 끊긴 엔코더 엣지를 시뮬레이션한다.
실행: python3 -m pytest test/test_speed_loop.py -q   (또는 python3 test/test_speed_loop.py)
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from tt02_drive.speed_loop import FFTable, FreqEstimator, SpeedLoop  # noqa: E402

DT = 0.02


class Plant:
    """f = G*(u-u0) 로 가는 1차 지연(τ 0.11 s). 멈춰 있을 때는 u >= u_break 이어야 출발한다. encoder_ok=False면 엣지가 안 나온다."""

    def __init__(self, G=2.0, u0=1653.0, u_break=1780.0, encoder_ok=True):
        self.G, self.u0, self.u_break, self.encoder_ok = G, u0, u_break, encoder_ok
        self.f = 0.0
        self.phase = 0.0
        self.t = 100.0
        self.a = math.exp(-DT / 0.11)

    def step(self, u, est):
        spinning = self.f > 5
        ok = u >= (self.u0 + 5 if spinning else self.u_break)
        fd = max(self.G * (u - self.u0), 0.0) if ok and u > 1700 else 0.0
        self.f = self.a * self.f + (1 - self.a) * fd
        n = 10
        for k in range(n):                              # 이 주기 안의 엣지를 1 ms 격자로 끊어서 넣는다
            self.phase += self.f * DT / n
            if self.phase >= 1.0:
                self.phase -= 1.0
                if self.encoder_ok:
                    tn = (self.t + DT * (k + 1) / n)
                    t_ns = int(tn * 1000) * 1_000_000 + 400_000
                    est.rise(t_ns, tn)
        self.t += DT


def run(plant, loop, targets, T=6.0):
    est = FreqEstimator()
    log = []
    u = 1560.0
    n = int(T / DT)
    for k in range(n):
        tgt = targets(k * DT)
        f = est.freq(plant.t)
        u = loop.step(plant.t, tgt, f, est.moving(plant.t))
        plant.step(u, est)
        log.append((k * DT, plant.f, u, tgt, loop.giveup))
    return log


def table():
    t = FFTable()
    t.pts = [(200.0, 1753.0), (300.0, 1802.7), (350.0, 1822.6), (400.0, 1880.0)]   # 충전 직후 기준 (2026-11-23 벤치)
    return t


def stats(log, T, t0=3.0):
    pk = max(f for _, f, _, _, _ in log)
    ss = [f for t, f, _, _, _ in log if t > t0]
    t90 = next((t for t, f, _, _, _ in log if f >= 0.9 * T), None)
    return pk, sum(ss) / len(ss), t90


def test_estimator_quantized():
    est = FreqEstimator()
    t = 100.0
    f = 350.0
    for i in range(400):
        t += 1 / f
        est.rise(int(t * 1000) * 1_000_000 + 400_000, t)
    assert abs(est.freq(t) - f) < 2.0


def test_full_battery_reaches_target_fast():
    loop = SpeedLoop(table())
    log = run(Plant(), loop, lambda t: 300.0)
    pk, mean, t90 = stats(log, 300.0)
    assert t90 is not None and t90 < 0.8
    assert abs(mean - 300.0) < 4.0
    assert pk < 300.0 * 1.2


def test_weak_battery_still_reaches_target():
    # 같은 출력에서 속도가 훨씬 낮은 배터리 (300 Hz에 약 1960 µs 필요, 출발 문턱 1890 µs). 표는 충전 직후 값 그대로 (어긋난 상태)
    loop = SpeedLoop(table())
    log = run(Plant(u0=1810.0, u_break=1890.0), loop, lambda t: 300.0, T=8.0)
    pk, mean, t90 = stats(log, 300.0, t0=5.0)
    assert t90 is not None and t90 < 1.5, t90
    assert abs(mean - 300.0) < 8.0, mean


def test_weak_battery_starts_within_half_second():
    loop = SpeedLoop(table())
    plant = Plant(u0=1810.0, u_break=1890.0)
    log = run(plant, loop, lambda t: 300.0, T=1.0)
    first = next((t for t, f, _, _, _ in log if f > 5), None)
    assert first is not None and first < 0.6, first


def test_encoder_dead_gives_up():
    loop = SpeedLoop(table())
    log = run(Plant(encoder_ok=False), loop, lambda t: 300.0, T=3.0)
    assert any(g for *_, g in log), 'giveup이 안 켜짐'
    t_give = next(t for t, _, _, _, g in log if g)
    assert 1.4 < t_give < 2.2, t_give


def test_target_steps():
    loop = SpeedLoop(table())
    log = run(Plant(), loop, lambda t: 200.0 if t < 3.0 else 350.0, T=7.0)
    f_end = [f for t, f, *_ in log if t > 5.5]
    assert abs(sum(f_end) / len(f_end) - 350.0) < 6.0




def _quad_events(hz, cycles, dirn, glitch=0.0, seed=3):
    """A(line 144)/B(line 106) 90° 구형파 이벤트. 시각은 1 ms 격자로 끊는다. glitch: A가 high인 가운데에 짧은 0 펄스"""
    import random
    rnd = random.Random(seed)
    T = 1e9 / hz
    off = T / 4
    ev = []
    base = 100e9
    for c in range(cycles):
        base += T
        a_up, a_dn, b_up, b_dn = base, base + T / 2, base + off, base + off + T / 2
        if dirn > 0:
            a_up, b_up, a_dn, b_dn = b_up, a_up, b_dn, a_dn
        ev += [(a_up, 144, True), (a_dn, 144, False), (b_up, 106, True), (b_dn, 106, False)]
        if glitch and rnd.random() < glitch:
            g = a_up + T / 4
            ev += [(g, 144, False), (g + 2e5, 144, True)]
    ev.sort()
    return [(int(t // 1e6 * 1e6 + 4e5), line, r) for t, line, r in ev]


def test_quad_direction_and_count():
    from tt02_drive.speed_loop import QuadDecoder
    for dirn in (1, -1):
        q = QuadDecoder(144)
        for t, line, r in _quad_events(200, 600, dirn):
            q.event(line, r, t, t / 1e9)
        assert q.count == dirn * 4 * 600 and q.err == 0


def test_quad_rejects_glitches():
    from tt02_drive.speed_loop import QuadDecoder
    q = QuadDecoder(144)
    single = FreqEstimator()
    fq, f1 = [], []
    for i, (t, line, r) in enumerate(_quad_events(400, 1200, 1, glitch=0.10)):
        q.event(line, r, t, t / 1e9)
        if line == 144 and r:
            single.rise(t, t / 1e9)
        if i > 400 and i % 20 == 0:
            fq.append(q.freq(t / 1e9))
            f1.append(single.freq(t / 1e9))
    assert q.count == 4 * 1200
    mean = sum(fq) / len(fq)
    assert abs(mean - 400) < 2.0 and max(abs(f - 400) for f in fq) < 6.0
    assert max(abs(f - 400) for f in f1) > 10.0           # 한 상은 잡음에 튄다 (비교)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('통과:', name)
