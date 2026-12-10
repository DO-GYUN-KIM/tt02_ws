"""엔코더 환산 한 곳 (12-04 정리 C). /encoder/hz = [hz(카운트/s), 마지막 에지 후 s, 누적 카운트].

12-08: /encoder/state (sensor_msgs/JointState) 추가. header.stamp = encoder_node 가 카운트를 읽은 시각,
position[0] = 누적 카운트, velocity[0] = 에지 Hz. 속도는 이 stamp 로 계산해야 한다.
'받은 시각'으로 계산하면 Jetson 이 바쁠 때 메시지가 0.1 s 끊겼다 한꺼번에 들어와서
(예: 0.1 s 동안 센 카운트가 0.05 s 에 들어온 것처럼 보여) 속도가 2배로 튄다 (12-08 143411_fast fault 4, 12-07 174030 fault 5).

전에는 lane_follow·lane_to_drive(SpeedFromCount), 회피·주차·lidar_odom(EncDist)에 따로 있었음.
1 카운트 = vehicle.enc_m_per_count [m] (12-02 0.887 mm 측정). 예전 한 상 모터의 속도 의존 항(k1)은 없앰.
"""


class EncoderSpeed:
    """누적 카운트 -> 속도 [m/s] (win 초 창의 카운트 차분) + 에지 속도 [카운트/s]"""

    def __init__(self, m_per_count, win=0.1):
        self.k, self.win = float(m_per_count), float(win)
        self.c_prev = None; self.t_prev = None
        self.v = 0.0; self.hz = 0.0; self.fresh = False

    def update(self, count, t):
        """count 와 t 는 같은 순간의 값이어야 한다 (t = 카운트를 읽은 시각. 받은 시각 아님).
        새 창이 끝나 값이 바뀌면 self.fresh = True."""
        self.fresh = False
        if self.c_prev is None or count < self.c_prev or t < self.t_prev:   # 처음 / encoder_node 다시 켜짐 / 시각 되돌아감
            self.c_prev, self.t_prev = count, t
            return self.v
        dt = t - self.t_prev
        if dt >= self.win:
            dc = count - self.c_prev
            self.hz = dc / dt
            self.v = self.k * dc / dt
            self.c_prev, self.t_prev = count, t
            self.fresh = True
        return self.v


class Sustained:
    """값이 한도를 '창 하나 길이 이상' 계속 넘을 때만 True.
    속도 창(win)은 서로 겹치지 않으므로, 넘은 창이 연달아 두 번 나와야(= 넘은 상태가 win 초 이상) 참이 된다.
    시각은 엔코더 stamp 를 쓴다. hold_s 0 이면 한 번만 넘어도 참(예전 방식)."""

    def __init__(self, hold_s):
        self.hold = float(hold_s); self.t0 = None

    def update(self, over, t):
        if not over:
            self.t0 = None
            return False
        if self.t0 is None:
            self.t0 = t
        return t - self.t0 >= self.hold - 1e-9


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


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
