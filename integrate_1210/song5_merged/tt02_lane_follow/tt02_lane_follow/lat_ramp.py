"""12-10 출발 램프 (도균 선택): 첫 출발 뒤 ramp_m [m] 동안 lat_offset 비율을 0 -> 1 로 서서히.

정지 중에는 lookahead 가 짧아(약 0.44 m) lat_offset -0.04 m 가 큰 오른쪽 조향이 되어
첫 출발 1 m 에서 차가 오른쪽으로 약 10° 돌아감 (12-10 첫 출발 13번, 학교컴 start_turn_1210).
노드 시작 후 한 번만 셈: 횡단보도·신호 재출발에는 영향 없음. ramp_m <= 0 이면 늘 1 (끔).
"""


class LatRamp:
    DT_MAX = 0.2   # 엔코더 메시지가 끊겼다 오면 한 번에 이 시간 [s] 까지만 적분

    def __init__(self):
        self.dist = 0.0
        self.t = None
        self.done_logged = False

    def update(self, v, t, ramp_m):
        """엔코더 속도 v [m/s], 시각 t [s]. 이번에 램프가 끝났으면 True (로그용)."""
        if ramp_m <= 0.0 or self.dist >= ramp_m:
            self.t = t
            return False
        if self.t is not None:
            self.dist += abs(v) * min(max(t - self.t, 0.0), self.DT_MAX)
        self.t = t
        return self.dist >= ramp_m

    def ratio(self, ramp_m):
        return 1.0 if ramp_m <= 0.0 else min(1.0, self.dist / ramp_m)
