"""목표 속도가 내려갈 때 스로틀 중립으로 빨리 줄이기 (12-10 도균 결정). ROS 없음, lane_to_drive_node 가 씀.

왜: lane_to_drive 의 PI 는 기준 µs(base, 약 1764) + 비례 + 적분이라, 목표가 0.5 -> 0.3 m/s 로 내려가도
    스로틀이 base 아래로 거의 안 내려감 (적분 상한 60 µs). 12-10 녹화 감속구간·지그재그: 서행 속도까지
    가운데 1.77 s, 0.76 m 더 감 (mission_issue_1210 항목 1). 중립에서 굴러가며 줄어드는 감속도는 약 0.69 m/s^2.
무엇이 '내려갔나' (note_target 에 넣는 값)
  노드 coast_source: cap    = 미션 속도 상한 (/mission/state[3], 없음 = v_max_cmd). 서행·정지선 다가가기 때만 켜짐 (기본)
                     target = lane_to_drive 가 받은 목표 속도. 차선 코너 감속·회피·콘·주차 속도 변화에도 켜짐
규칙
  켜짐  : 최근 drop_win_s 안에 그 값이 drop_dv 넘게 내려갔고, 실측(엔코더)이 목표보다 on_dv 넘게 빠를 때
  꺼짐  : 실측 <= 목표 + off_dv  (목표 근처 도착) -> PI 로 돌아감. 적분은 0 에서 다시 시작
          또는 max_s 넘게 계속되면 (엔코더 이상 대비) -> PI 로 돌아감
  목표 0(정지)은 원래대로 노드가 바로 중립 (여기 안 탐).
"""
from collections import deque


class CoastGate:
    def __init__(self, enable=True, on_dv=0.05, off_dv=0.02, drop_dv=0.05, drop_win_s=1.0, max_s=2.0):
        self.enable = enable
        self.on_dv, self.off_dv, self.drop_dv, self.drop_win_s, self.max_s = on_dv, off_dv, drop_dv, drop_win_s, max_s
        self.hist = deque()          # (t, 상한 또는 목표)
        self.cur = None              # 마지막으로 넣은 값
        self.active = False
        self.t_on = None
        self.just_off = False        # 이번 주기에 꺼졌는지 (노드가 µs 를 PI 값으로 바로 이어 붙이게)

    def note_target(self, t, v_tgt):
        self.hist.append((t, v_tgt)); self.cur = v_tgt
        while self.hist and t - self.hist[0][0] > self.drop_win_s:
            self.hist.popleft()

    def update(self, t, v_tgt, v_enc):
        """True = 이번 주기 중립. v_tgt <= 0 은 부르지 말 것 (노드가 원래대로 처리)."""
        self.just_off = False
        if not self.enable:
            self.active = False
            return False
        if self.active:
            if v_enc <= v_tgt + self.off_dv or t - self.t_on > self.max_s:
                self.active = False; self.just_off = True
                self.hist.clear()        # 같은 내려감으로 다시 켜지지 않게
            return self.active
        cur = v_tgt if self.cur is None else self.cur
        recent = max((v for _, v in self.hist), default=cur)
        if recent - cur > self.drop_dv and v_enc - v_tgt > self.on_dv:
            self.active = True; self.t_on = t
        return self.active

    def reset(self):
        self.active = False; self.t_on = None; self.just_off = False; self.hist.clear()   # cur 는 둠 (마지막 상한)
