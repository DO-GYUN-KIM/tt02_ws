"""엔코더 환산 한 곳 (12-04 정리 C). /encoder/hz = [hz(카운트/s), 마지막 에지 후 s, 누적 카운트].

전에는 lane_follow·lane_to_drive(SpeedFromCount), 회피·주차·lidar_odom(EncDist)에 따로 있었음.
1 카운트 = vehicle.enc_m_per_count [m] (12-02 0.887 mm 측정). 예전 한 상 모터의 속도 의존 항(k1)은 없앰.
"""


class EncoderSpeed:
    """누적 카운트 -> 속도 [m/s] (win 초 창의 카운트 차분) + 에지 속도 [카운트/s]"""

    def __init__(self, m_per_count, win=0.1):
        self.k, self.win = float(m_per_count), float(win)
        self.c_prev = None; self.t_prev = None
        self.v = 0.0; self.hz = 0.0

    def update(self, count, t):
        if self.c_prev is None or count < self.c_prev:      # 처음 또는 encoder_node 다시 켜짐
            self.c_prev, self.t_prev = count, t
            return self.v
        dt = t - self.t_prev
        if dt >= self.win:
            dc = count - self.c_prev
            self.hz = dc / dt
            self.v = self.k * dc / dt
            self.c_prev, self.t_prev = count, t
        return self.v


class EncoderDistance:
    """누적 카운트 -> 지난번 이후 간 거리 [m]. 처음·카운트 되돌아감(노드 재시작)이면 0.
    max_step 이상 한 번에 튀면 버림 (예전 EncDist 와 같음, 0 이면 안 거름)."""

    def __init__(self, m_per_count, max_step=0.0):
        self.k = float(m_per_count); self.max_step = float(max_step)
        self.c_prev = None

    def step(self, count):
        if self.c_prev is None or count < self.c_prev:
            self.c_prev = count
            return 0.0
        ds = (count - self.c_prev) * self.k
        self.c_prev = count
        if self.max_step > 0 and ds >= self.max_step:
            return 0.0
        return ds
