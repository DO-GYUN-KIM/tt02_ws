"""직선 구간 상자 회피(차선 변경) 상태머신. ROS 없이 쓸 수 있게 시간과 입력을 인자로 받는다.

트랙: 노랑 -20- 흰 -30- 흰 -20- 노랑. 차는 흰선 하나 위를 달리고, 차선 변경 = 옆 흰선으로 옮겨 타기.
조향은 따로 하지 않는다: lane이 따라가는 선을 바꾸면(target_line) controller의 stanley가 그대로 옮겨 간다.
최저속 최대 조향(회전 지름 1.5 m 실측)으로 옆 25 cm를 비키는 데 약 0.56 m 전진이 필요(계산, 10-19)해서
trigger_x_m은 그보다 넉넉히, min_start_x_m은 그보다 조금 크게 잡는다.

LANE         직선(controller 코너 판정 꺼짐) + 차선 보임 + 내 복도 장애물이 trigger_x 안에 trigger_hold_s 동안
             -> 너무 가까우면(min_start_x 안) 또는 옮겨 갈 차로 앞이 막혔으면 STOP, 아니면 CHANGE
CHANGE       target_line = 옮겨 갈 흰선. 새 선 횡오차가 done_lat_m 안으로 done_hold_s 유지 -> PASS
PASS         원래 차로 옆 창에 상자가 보였다가 pass_clear_s 동안 사라지면 통과. 상자를 한 번도 못 봤으면
             (차체에 가려짐 등) pass_timeout_s 뒤 통과로 본다 -> return_to_line이면 RETURN, 아니면 LANE
RETURN       원래 흰선으로 다시 옮겨 탐. 완료 판정은 CHANGE와 같음 -> LANE
STOP         정지. 내 복도가 release_s 동안 비면 LANE (상자를 치운 경우)
CHANGE/PASS 중 다시 보기 (10-21 사용자: 직선에 상자 2개가 번갈아 놓임): 처음 상자가 내 복도에서 빠진 뒤(rearm_clear_s)
             내 복도 정면에 새 장애물이 retrigger_x_m 안에 trigger_hold_s 동안 보이면 반대쪽 흰선으로 다시 옮겨 탐.
             10-21 avoid_1419 bag: 첫 상자를 비킨 뒤 옮겨 간 선 위 두 번째 상자를 0.79->0.25 m로 보고도 무시해서 충돌.
LANE에서 시작할 때 차선 heading이 max_start_heading_rad보다 크면 시작 안 함 (코너 출구에서 차가 아직 틀어져 있으면
             '정면 복도'가 트랙 밖을 향함. 같은 bag 24.8 s: heading -0.63 rad에서 트랙 밖 물체로 가짜 회피 -> 충돌).
CHANGE/RETURN이 change_timeout_s 안에 안 끝나면 STOP (선을 못 찾는 상태로 계속 달리지 않게).
allow_stop=False (10-20 사용자 시험용): STOP을 아예 안 쓴다. 가까워도, 옆 차로가 막혀도 무조건 CHANGE,
CHANGE/RETURN 시간 초과는 LANE(지금 보이는 선을 계속 탐)으로.
require_straight=False (10-27, obstacle follow_lane 휜 복도와 같이 씀): 시작·다시 보기에서 '직선(코너 판정 꺼짐)' 조건을 뺌.
             1521 bag 65.7~68.8 s: 곡선 뒤 상자를 휜 복도로 0.87 m부터 봤으나 코너 판정이 내내 켜져 0.20 m까지 못 시작.
"""
from dataclasses import dataclass

LEFT, RIGHT = 1, -1


@dataclass
class AvoidParams:
    trigger_x_m: float = 1.4         # 이 안에 장애물이 들어오면 회피 시작 (LiDAR 기준)
    trigger_hold_s: float = 0.2      # 연속으로 보여야 하는 시간 (10 Hz 스캔 2~3장)
    min_start_x_m: float = 0.7       # 회피를 시작하기엔 너무 가까운 거리 -> 정지
    neighbour_clear_m: float = 1.0   # 옮겨 갈 차로 앞 이 거리 안에 장애물이 있으면 막힘
    done_lat_m: float = 0.10         # 새 선 횡오차가 이 안이면 옮겨 탄 것
    done_hold_s: float = 0.3
    change_timeout_s: float = 3.0
    pass_clear_s: float = 0.3
    pass_timeout_s: float = 4.0
    return_to_line: bool = False     # 지나간 뒤 원래 흰선으로 돌아갈지 (규칙 미확인)
    release_s: float = 1.0
    default_dir: int = LEFT          # 지금 어느 흰선인지 모를 때 먼저 볼 방향
    allow_stop: bool = True          # False면 정지 없이 무조건 회피 (10-20 사용자 시험용)
    max_start_heading_rad: float = 0.3   # 차선 heading이 이보다 크면 회피 시작 안 함 (코너 출구 가짜 감지). 10-21 bag: 진짜 상자 0.03~0.16, 가짜 0.63
    retrigger: bool = True           # CHANGE/PASS 중 새 장애물을 보면 반대쪽으로 다시 옮겨 탐
    retrigger_x_m: float = 1.0       # 다시 옮겨 탈 장애물 거리 (LiDAR 기준)
    rearm_clear_s: float = 0.15      # 처음 상자가 내 복도에서 이만큼 안 보여야 다시 보기 시작 (같은 상자로 다시 꺾지 않게)
    require_straight: bool = True    # False면 코너 판정 중에도 시작·다시 보기 (휜 복도일 때, 10-27)


@dataclass
class AvoidInput:
    straight: bool = False           # controller in_corner == False (신선한 값일 때만 True)
    lane_ok: bool = False
    lateral_m: float = 0.0
    lane_side: int = 0               # 지금 따라가는 흰선 +1 왼쪽, -1 오른쪽, 0 모름
    heading_rad: float = 0.0         # 차선 heading (LaneInfo.heading_rad)
    own_x: float = -1.0              # 내 복도 앞쪽 장애물 거리, 없으면 -1 (obstacle 메시지가 오래됐으면 -1)
    left_x: float = -1.0
    right_x: float = -1.0
    left_beside: bool = False
    right_beside: bool = False


@dataclass
class AvoidOutput:
    state: str = 'LANE'
    target_line: int = 0             # 0 지금 선 유지, +1 왼쪽 흰선, -1 오른쪽 흰선
    slow: bool = False               # 회피 중 (mission이 avoid.speed로 달림)
    stop: bool = False


class Avoid:
    def __init__(self, params=None, log=print):
        self.p = params or AvoidParams()
        self.log = log
        self.state = 'LANE'
        self.t_state = 0.0
        self.to = 0                  # 옮겨 갈 흰선
        self.came_from = 0           # 원래 흰선
        self.seen_t = None           # 내 복도 장애물이 trigger 안에 처음 보인 시각
        self.ok_t = None             # 완료 조건(횡오차 작음)이 시작된 시각
        self.pass_seen = False
        self.clear_t = None
        self.armed = False           # CHANGE/PASS 중 다시 보기 준비됨 (처음 상자가 복도에서 빠짐)
        self.rearm_t = None
        self.re_t = None

    def go(self, state, now, why=''):
        self.log(f'avoid {self.state} -> {state} {why}'.rstrip())
        keep_arm = self.state == 'CHANGE' and state == 'PASS'   # 같은 회피의 다음 단계: 다시 보기 준비 유지 (11-02)
        self.state, self.t_state = state, now
        self.ok_t = self.clear_t = None
        if not keep_arm:
            # 11-02 1327 bag 20.3 s: CHANGE->PASS에서 초기화하니 이미 보이던 세 번째 상자 때문에 다시 준비가 안 돼 0.22 m에서 충돌
            self.armed, self.rearm_t, self.re_t = False, None, None

    def step(self, now, i):
        p = self.p
        s = self.state
        if s in ('CHANGE', 'PASS') and self._retrigger(now, i):
            return self.output()
        if s == 'LANE':
            near = ((i.straight or not p.require_straight) and i.lane_ok and 0 <= i.own_x < p.trigger_x_m
                    and abs(i.heading_rad) < p.max_start_heading_rad)
            if not near:
                self.seen_t = None
            else:
                if self.seen_t is None:
                    self.seen_t = now
                if now - self.seen_t >= p.trigger_hold_s:
                    self.seen_t = None
                    self._start(now, i)
        elif s in ('CHANGE', 'RETURN'):
            target = self.to if s == 'CHANGE' else self.came_from
            if i.lane_ok and i.lane_side == target and abs(i.lateral_m) < p.done_lat_m:
                if self.ok_t is None:
                    self.ok_t = now
                if now - self.ok_t >= p.done_hold_s:
                    if s == 'CHANGE':
                        self.pass_seen = False
                        self.go('PASS', now)
                    else:
                        self.go('LANE', now, '(복귀 완료)')
            else:
                self.ok_t = None
                if now - self.t_state > p.change_timeout_s:
                    why = f'({s} {p.change_timeout_s:.1f} s 안에 새 선에 못 붙음)'
                    self.go('STOP' if p.allow_stop else 'LANE', now, why)
        elif s == 'PASS':
            # 원래 차로는 옮겨 온 방향의 반대쪽에 있다
            beside = i.right_beside if self.to == LEFT else i.left_beside
            if beside:
                self.pass_seen = True
                self.clear_t = None
            elif self.pass_seen:
                if self.clear_t is None:
                    self.clear_t = now
                if now - self.clear_t >= p.pass_clear_s:
                    self._passed(now, '(상자 뒤로 지나감)')
            if self.state == 'PASS' and now - self.t_state > p.pass_timeout_s:
                self._passed(now, '(통과 판정 시간 초과)')
        elif s == 'STOP':
            if i.own_x < 0 or i.own_x > p.trigger_x_m:
                if self.clear_t is None:
                    self.clear_t = now
                if now - self.clear_t >= p.release_s:
                    self.go('LANE', now, '(앞이 비었음)')
            else:
                self.clear_t = None
        return self.output()

    def _retrigger(self, now, i):
        """CHANGE/PASS 중 옮겨 간 선 위의 새 장애물 -> 반대쪽으로 다시 옮겨 탐. 옮겼으면 True."""
        p = self.p
        if not p.retrigger:
            return False
        if not self.armed:
            if 0 <= i.own_x < p.trigger_x_m:
                self.rearm_t = None
            else:
                if self.rearm_t is None:
                    self.rearm_t = now
                if now - self.rearm_t >= p.rearm_clear_s:
                    self.armed = True
            return False
        if not ((i.straight or not p.require_straight) and i.lane_ok and 0 <= i.own_x < p.retrigger_x_m):
            self.re_t = None
            return False
        if self.re_t is None:
            self.re_t = now
        if now - self.re_t < p.trigger_hold_s:
            return False
        to = -self.to
        if p.allow_stop and not self._clear(to, i):
            self.go('STOP', now, '(다시 옮겨 갈 차로 앞이 막힘)')
            return True
        self.came_from, self.to = self.to, to
        self.go('CHANGE', now, f'(옮긴 선에 장애물 {i.own_x:.2f} m, 다시 {"왼쪽" if to == LEFT else "오른쪽"} 흰선으로)')
        return True

    def _start(self, now, i):
        p = self.p
        if p.allow_stop and i.own_x < p.min_start_x_m:
            self.go('STOP', now, f'(장애물 {i.own_x:.2f} m, 회피하기엔 가까움)')
            return
        side = i.lane_side
        if side == 0:
            # 지금 어느 선인지 모르면 비어 있는 쪽, 둘 다 비면 default_dir
            cands = [p.default_dir, -p.default_dir]
            dirs = [d for d in cands if self._clear(d, i)] or cands
            to = dirs[0]
        else:
            to = -side
        if p.allow_stop and not self._clear(to, i):
            self.go('STOP', now, '(옮겨 갈 차로 앞이 막힘)')
            return
        self.came_from, self.to = (side if side else -to), to
        self.go('CHANGE', now, f'(장애물 {i.own_x:.2f} m, {"왼쪽" if to == LEFT else "오른쪽"} 흰선으로)')

    def _clear(self, d, i):
        x = i.left_x if d == LEFT else i.right_x
        return x < 0 or x > self.p.neighbour_clear_m

    def _passed(self, now, why):
        if self.p.return_to_line:
            self.go('RETURN', now, why)
        else:
            self.go('LANE', now, why)

    def output(self):
        s = self.state
        o = AvoidOutput(state='LANE' if s == 'LANE' else 'AVOID_' + s)
        if s in ('CHANGE', 'PASS'):
            o.target_line, o.slow = self.to, True
        elif s == 'RETURN':
            o.target_line, o.slow = self.came_from, True
        elif s == 'STOP':
            o.stop = True
        return o
