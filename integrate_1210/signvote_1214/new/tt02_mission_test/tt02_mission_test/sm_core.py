"""미션 상태머신 계산 (12-09, ROS 없음). 노드(mission_sm_node)와 녹화 재생·시험이 같은 코드를 씀.

도균 12-09 정한 것
  - 미션 전환 = 정해진 순서 + YOLO 표지판·바닥 글자 + 흰 가로선 + LiDAR 위치(도면 좌표) 확인
  - 놓쳤을 때 = 뒤 미션 시작 신호가 보이면 건너뛰기 + 위치가 미션 구간을 지나면 강제 진행 (도미노 방지)
  - 이상 = 센서(카메라·LiDAR)가 끊길 때만 정지. 미션 판단이 꼬이면 그 미션만 포기하고 차선 따라 계속
  - 지시 = 이 계산이 '지금 미션·모드·속도 상한'을 내고, 차선·회피·콘·주차 노드는 그걸 따름
도균 12-09 12:18 흐름 (mission.yaml 의 순서가 이것):
  서행 표지판 -> 흰 가로선 밟으면 서행 -> 다음 흰 가로선 밟으면 복귀 / 지그재그도 같음
  횡단보도 -> 정지선 앞에 정지 -> 3.5 s 뒤 출발 / 회피(+갈림길 A/B) -> 바닥 A/B 지나면 차선
  콘 -> 콘 사이 LiDAR 주행 -> 앞에 콘이 없으면 차선 / 바닥 서행 -> 서행 -> 정지선 정지 -> 초록불 5프레임 -> 출발
  주차 표지판 -> 주차 모드
숫자(속도, 거리, 프레임 수, 도면 구간)는 전부 mission.yaml. 여기 기본값은 시험용.

좌표: 도면 = 트랙 도면(map.pdf) 왼쪽 아래 원점, x 오른쪽, y 위 [m]. 차 자세 = 뒷축.
엔코더 거리로 위치를 세지 않음 (도균 금지). 짧은 거리(바닥 글자 지난 뒤 0.5 m 등)만 /odom 이동량으로 셈.
"""
import math
from dataclasses import dataclass, field

MODES = {'lane': 0, 'avoid': 1, 'cone': 2, 'park': 3}


@dataclass
class Obs:
    """한 주기의 입력. 없는 값은 None."""
    t: float
    dets: list = field(default_factory=list)   # [(이름, conf, X 앞, Y 왼쪽, 상자 높이 px)] 이번 주기에 새로 온 검출 프레임 (없으면 [])
    det_frame: bool = False                    # 이번 주기에 YOLO 프레임이 새로 왔는지 (연속 프레임 세기)
    line_rem: float = None                     # 앞바퀴 -> 고정된 흰 가로선 [m] (+ 선 앞). stop_line 노드
    pose: tuple = None                         # 도면 좌표 차 자세 (x, y, yaw). /odom 끊기면 None
    travel: float = 0.0                        # /odom 누적 이동 [m] (짧은 거리 계산에만)
    cam_ok: bool = True
    scan_ok: bool = True
    avoid_mode: int = 0                        # /avoid/state[0] (0 차선, 1 회피 중)
    cone_done: bool = False                    # /cone/state 끝 (콘 구간 지나 차선으로 넘김)
    park_state: int = 0                        # /park/state[0] (0 WAIT 1 SEARCH 2 TURN 3 STOP)
    fork_choice: int = 0                       # /fork/state[2] (0 모름 1 A 2 B)
    fork_done: bool = False                    # /fork/state[7] (갈림길 차로 변경 끝: 앞 1.2 m 안 콘 2개 이상)
    v: float = None                            # 12-10 엔코더 속도 [m/s] (/lane_to_drive/state[3]). 흰 선 예측·굴러갈 거리에만 씀
    v_entry: float = None                      # 12-10 서행 상한 기준 속도 [m/s] (entry_speed: 엔코더 실측 0.2 s 평균, 없으면 v_set). None = 모름
    v_entry_src: str = ''                      # 'enc' / 'v_set' (로그용)


@dataclass
class Out:
    mission: int = 0
    name: str = ''
    step: int = 0
    mode: str = 'lane'
    v_cap: float = None        # None = 상한 없음
    arm_line: bool = False     # stop_line 노드 켜기
    line_reset: bool = False   # 이번 주기에 새 선 찾기 시작 (이전 고정 지움)
    route_side: str = ''       # 'L' / 'R' / ''  lane_follow 갈림길 쪽
    floor_passed: bool = False # 12-10: 지금 회피+갈림길 단계에서 바닥 글자 지나고 floor_after_m 갔는지 (avoid_node 가 /mission/state[12] 로 받아 회피 끝냄)
    sensor_stop: bool = False
    events: list = field(default_factory=list)


def resolve(missions, refs):
    """missions_json 안 "v_slow" 같은 글자 값을 파라미터 숫자로"""
    def r(v):
        return refs[v] if isinstance(v, str) and v in refs else v
    for m in missions:
        for s in m['steps']:
            for k in ('cap', 'cap_after', 'at'):
                if k in s:
                    s[k] = r(s[k])
    return missions


def entry_speed(samples, t, win=0.2, stale_s=0.3, v_min=0.1):
    """12-10 도균 '흰 선 순간 실측 (0.2초)': 서행 상한 기준 진입 속도. samples = [(시각, v_enc, v_set)] (/lane_follow/debug [7], [8]).
    직전 win s 안 v_enc 평균. 그 안에 값이 없으면 가장 최근 값 하나 (stale_s 넘게 묵었으면 안 씀).
    그 값이 v_min 미만이거나 없으면 가장 최근 v_set. -> (값, 'enc' | 'v_set') / (None, '')"""
    if not samples:
        return None, ''
    ve = [v for ts, v, _ in samples if t - win <= ts <= t and math.isfinite(v)]
    if not ve:
        ts, v, _ = samples[-1]
        ve = [v] if (t - ts <= stale_s and math.isfinite(v)) else []
    if ve and sum(ve) / len(ve) >= v_min:
        return sum(ve) / len(ve), 'enc'
    vs = samples[-1][2]
    return (vs, 'v_set') if math.isfinite(vs) and vs > 0.0 else (None, '')


def in_box(pose, box):
    """box = [xmin, xmax, ymin, ymax] (도면 m). pose None 이면 판단 못 함 -> None"""
    if pose is None or not box:
        return None
    return box[0] <= pose[0] <= box[1] and box[2] <= pose[1] <= box[3]


class SignTrack:
    """클래스별 연속 프레임 수와 '연속으로 보이기 시작한 시각'. 프레임이 오는데 그 클래스가 없으면 끊김."""

    def __init__(self):
        self.n = {}; self.since = {}; self.last = {}
        self.vt = []                 # 12-14 표지판 한 장 = 자리로 이어 붙인 기록 [{'X','Y','t','s': {이름: conf 합}}] (sign_vote_classes 켤 때만)

    def _vote(self, t, dets, c):
        """12-14 도균 짚은 것: 해제 표지판을 서행으로 잘못 읽는 것은 끝 선 직전 4~11 장 연속, 서행을 해제로 잘못 읽는 것은 1~2 장.
        같은 자리(바닥 투영 X, Y)에 이어 보이는 상자를 한 장의 표지판으로 묶고, 그 표지판이 지금까지 받은 conf 합이 가장 큰 이름으로 고쳐 씀.
        한 장의 표지판은 종류가 바뀌지 않으므로, 앞에서 해제로 여러 장 읽힌 표지판이 가까이서 몇 장 서행으로 읽혀도 해제로 남음."""
        grp = c.get('sign_vote_classes') or ()
        gate, gap, vmax = float(c.get('sign_vote_gate_m', 0.5)), float(c.get('sign_vote_gap_s', 1.0)), float(c.get('sign_vote_vmax', 1.2))
        self.vt = [tr for tr in self.vt if t - tr['t'] <= gap]
        out, obs = [], []
        # 한 프레임에서 같은 자리(gate/2 안)에 겹친 상자들 (예: 같은 판에 서행·해제 상자 둘) = 표지판 한 장의 관측 하나
        for d in dets:
            name, X, Y = d[0], d[2], d[3]
            if name not in grp or not (math.isfinite(X) and math.isfinite(Y)):
                out.append(d); continue
            for ob in obs:
                if math.hypot(X - ob['d'][2], Y - ob['d'][3]) <= gate / 2:
                    ob['s'][name] = ob['s'].get(name, 0.0) + float(d[1])
                    if d[1] > ob['d'][1]:
                        ob['d'] = d
                    break
            else:
                obs.append({'d': d, 's': {name: float(d[1])}})
        used = set()
        for ob in sorted(obs, key=lambda o: -sum(o['s'].values())):
            X, Y = ob['d'][2], ob['d'][3]
            best, bd = None, 1e9
            for i, tr in enumerate(self.vt):
                if i in used:
                    continue
                dx, dy = X - tr['X'], Y - tr['Y']
                lim = gate + vmax * (t - tr['t'])          # 차가 다가가는 만큼 X 가 줄어듦
                if -lim <= dx <= gate and abs(dy) <= gate and math.hypot(dx, dy) < bd:
                    best, bd = i, math.hypot(dx, dy)
            if best is None:
                self.vt.append({'X': X, 'Y': Y, 't': t, 's': {}}); best = len(self.vt) - 1
            used.add(best)
            tr = self.vt[best]
            tr['X'], tr['Y'], tr['t'] = X, Y, t
            for k, v in ob['s'].items():
                tr['s'][k] = tr['s'].get(k, 0.0) + v
            vote = max(tr['s'], key=tr['s'].get)
            out.append((vote,) + tuple(ob['d'][1:]))
        return out

    def update(self, t, dets, frame, c):
        """c = 설정: conf, min_h (상자 높이 px), max_x / max_y (바닥 투영 거리 m, 콘처럼 바닥에 있는 것만), min_n (한 장에 몇 개)"""
        if not frame:
            return
        cnt = {}
        if c.get('sign_vote_classes'):
            dets = self._vote(t, [d for d in dets if d[1] >= c['conf'].get(d[0], c['conf'].get('_default', 0.5))
                                  and d[4] >= c['min_h'].get(d[0], 0.0)], c)
        for name, conf, X, Y, h in dets:
            if conf < c['conf'].get(name, c['conf'].get('_default', 0.5)) or h < c['min_h'].get(name, 0.0):
                continue
            if name in c['max_x'] and not (0.0 < X <= c['max_x'][name] and abs(Y) <= c['max_y'].get(name, 9.0)):
                continue
            cnt[name] = cnt.get(name, 0) + 1
            for al, (base, nx) in c.get('near', {}).items():   # 12-10: 가까운 것만 따로 세는 이름 (예: road_crosswalk_near = 횡단보도 1.2 m 안)
                if name == base and 0.0 < X <= nx:
                    cnt[al] = cnt.get(al, 0) + 1
        seen = {k for k, v in cnt.items() if v >= c['min_n'].get(k, 1)}
        for name in set(self.n) | seen:
            if name in seen:
                if t - self.last.get(name, -1e9) > c.get('streak_gap_s', 3.0):
                    self.since[name] = t      # 깜빡임(streak_gap_s 안)은 같은 연속으로 봄: '언제부터 보였나' 가 리셋되지 않게
                self.n[name] = self.n.get(name, 0) + 1
                self.last[name] = t
            else:
                self.n[name] = 0

    def count(self, name):
        return self.n.get(name, 0)


class MissionSM:
    """missions = mission.yaml 의 목록. 각 미션 = dict(name, steps=[...], window, exit, timeout_s).
    step 종류
      sign       classes, frames                     : 표지판·글자가 frames 프레임 연속 -> 다음
      line       at, cap_after, stop(bool)           : 흰 가로선 고정 뒤 앞바퀴가 선 at m 앞까지 오면 cap_after 적용 -> 다음
                                                       stop 이면 다가가는 동안 v = sqrt(2 a (남은 거리)) 로 줄임
      cap        cap                                 : 속도 상한 바꾸고 바로 다음 (null = 상한 없음)
      hold       time_s                              : time_s 동안 정지
      hold_until classes, frames, max_s              : 그 클래스가 frames 프레임 연속 보일 때까지 정지 (max_s 0 = 끝없이)
      mode       mode, until                         : avoid / cone / park 모드. until = floor_passed | cone_done | park_stop
      until_next                                     : 다음 미션 시작 신호가 올 때까지 (그 신호로 정상 종료)
    """

    def __init__(self, missions, cfg=None, start=0):
        self.M = missions
        c = dict(fix_signal_stop=True, protect_signal_wait=True,
                 conf={'_default': 0.5}, min_h={}, max_x={}, max_y={}, min_n={}, skip_min_s=3.0, skip_frames=3, decel=0.6, v_creep=0.12,
                 floor_classes=['road_a', 'road_b'], floor_gone_s=0.5, floor_after_m=0.5, floor_frames=2,
                 route_side={1: 'L', 2: 'R'}, route_hold_m=0.0,   # 12-10 회피 해제 묶음: 0 = 예전 (도균 선택 전 꺼짐)
                 v_slow=0.30, v_slow_ratio=0.0, v_slow_min=0.20,   # 12-10 도균: 서행 = 진입 속도 x v_slow_ratio (0 이면 고정 v_slow)
                 pre_slow_s=0.0,
                 pre_slow_frac=1.0,
                 v_slow_split=0.0, v_slow_hi=0.40, v_slow_lo=0.30,
                 sign_vote_classes=(), sign_vote_gate_m=0.5, sign_vote_gap_s=1.0, sign_vote_vmax=1.2)   # 12-14 표지판 한 장 투표: 빈 목록 = 끔 (예전과 같음)
                 # 12-12 도균 "0.75 이상 0.4 미만 0.3": split 0 = 끔 (비율 방식). 12-12   # 12-12 도균 "선 전 1/3, 선 넘고 나머지 2/3": 선 앞에서 줄일 몫 (1.0 = 12-11 방식, 선 앞에서 다 줄임)
        # pre_slow_s 12-11 도균 "흰 선 밟기 전 0.5초 동안 천천히 감속": 들어오는 선 판정 이만큼 [s] 전부터 상한을 거리에 맞춰 내림. 0 = 예전 (선에서 한 번에)
        c.update(cfg or {})
        self.c = c
        self.tr = SignTrack()
        self.i = int(start) if 0 <= int(start) < len(missions) else 0; self.k = 0   # start: 이 미션부터 시작 (앞 미션은 안 함)
        self.t_mis = None; self.t_step = None
        self.cap = None; self.mode = 'lane'
        self.missed = []; self.done_all = False
        self.st = {}                 # 단계 안 기억 (바닥 글자 봤는지 등)
        self.route = ''
        self.prev_arm = False
        self.used = {}               # 표지판 이름 -> 이미 쓴 연속 구간의 시작 시각 (같은 표지판 한 장을 두 미션이 쓰지 않게)
        self.fork_done = False       # 이 미션 안에서 갈림길 끝 신호를 봤는지 (fork 노드는 1 s 만 냄 -> 기억)
        self.hold_route = None       # 12-10: (쪽, 이 /odom 이동량까지) 회피+갈림길 끝난 뒤에도 route_side 를 합류까지 유지

    # ---------- 도움 ----------
    def mis(self):
        return self.M[self.i] if self.i < len(self.M) else None

    def step(self):
        m = self.mis()
        return m['steps'][self.k] if m and self.k < len(m['steps']) else None

    def _enter_mission(self, i, t, why, ev):
        if self.i < len(self.M) and i != self.i and why != 'done':
            self.missed.append(self.M[self.i]['name'])
        # 직전 미션의 녹색 표본은 현재 미션에 넘기지 않는다.
        if self.c['fix_signal_stop']:
            for cache in (self.tr.n, self.tr.since, self.tr.last):
                cache.pop('light_front_go', None)
        self.i = i; self.k = 0; self.t_mis = t; self.t_step = t; self.st = {}; self.fork_done = False; self.route = ''
        if not (i < len(self.M) and self.M[i].get('keep_cap')):
            self.cap = None          # 미션이 바뀌면 속도 상한을 풂 (keep_cap: 앞 미션 서행을 이어 감, 예: 지그재그 -> 횡단보도)
        self.mode = 'lane'
        if i >= len(self.M):
            self.done_all = True
            ev.append(f'모든 미션 끝 (놓친 미션: {", ".join(self.missed) or "없음"})')
        else:
            ev.append(f'미션 {self.M[i]["name"]} 시작 ({why})')

    def _next_step(self, t, ev):
        self.k += 1; self.t_step = t; self.st = {}
        m = self.mis()
        if self.k >= len(m['steps']):
            ev.append(f'미션 {m["name"]} 끝')
            self._enter_mission(self.i + 1, t, 'done', ev)

    def _use(self, classes):
        for cl in classes:
            if cl in self.tr.since:
                self.used[cl] = self.tr.since[cl]

    def _cap_val(self, v, o, ev):
        """단계의 cap 값 -> 숫자. 'v_slow' 글자면 (12-10 도균 '원래 속도의 60%') 이 순간 진입 속도 x 비율로 정하고 그 미션 동안 고정"""
        if v != 'v_slow':
            return v
        c = self.c; r = float(c['v_slow_ratio'] or 0.0)
        ve = o.v_entry
        known = ve is not None and math.isfinite(ve) and ve > 0.0
        # 12-12 도균 "0.75 이상 0.4 미만 0.3": 진입 속도 >= v_slow_split 이면 v_slow_hi, 아니면 v_slow_lo (진입 속도보다 높게는 안 함)
        sp = float(c.get('v_slow_split', 0.0) or 0.0)
        if sp > 0.0 and known:
            cap = min(float(c['v_slow_hi']) if ve >= sp else float(c['v_slow_lo']), ve)
            ev.append(f'서행 상한 = {cap:.2f} m/s (진입 {ve:.2f} {">=" if ve >= sp else "<"} {sp:.2f})')
            return cap
        if r <= 0.0:
            return float(c['v_slow'])
        if not known:
            ev.append(f'서행 상한 = 고정 {c["v_slow"]:.2f} m/s (진입 속도 모름)')
            return float(c['v_slow'])
        cap = min(max(r * ve, float(c['v_slow_min'])), ve)
        src = {'enc': '엔코더', 'v_set': 'v_set'}.get(o.v_entry_src, o.v_entry_src)
        ev.append(f'서행 상한 = {r:g} x 진입 {ve:.2f} m/s({src}) = {cap:.2f} m/s (하한 {c["v_slow_min"]:.2f})')
        return cap

    def _sign_ok(self, s):
        return any(self.tr.count(cl) >= int(s.get('frames', 3)) for cl in s['classes'])

    # ---------- 흰 가로선 판정 (12-10) ----------
    # line_rem 은 앞바퀴 중심 -> 선 [m]. 값이 전부 0 이면 12-09 판정(line_rem <= at)과 같음.
    def _line_kind(self, s):
        """'stop' 정지선 / 'in' 들어오는 선 (속도 상한이 생기거나 내려감) / 'out' 나가는 선 (상한 풂)"""
        if s.get('stop'):
            return 'stop'
        return 'out' if s.get('cap_after', None) is None else 'in'

    def _line_hit(self, s, o):
        kind = self._line_kind(s)
        ref = s.get('ref', 'bumper' if kind == 'in' else 'wheel')       # step 에 "ref" 를 쓰면 그게 우선
        off = float(self.c.get('bumper_ahead', 0.0)) if ref == 'bumper' else 0.0
        v = max(0.0, o.v or 0.0)
        lead = 0.0
        if kind == 'in':
            lead = v * float(self.c.get('line_pred_s', 0.0))         # 한 주기 앞 예측 (0 = 끔)
        elif kind == 'stop':
            lead = v * float(self.c.get('stop_roll_s', 0.0))         # 판정 뒤 굴러갈 거리 (0 = 끔)
        return o.line_rem - lead <= float(s.get('at', 0.0)) + off

    def _pre_slow(self, s, o, ev):
        """12-11 도균: 들어오는 흰 선을 밟기 pre_slow_s 초 전부터 상한을 서행 값까지 거리에 맞춰 곧게 내림.
        서행 값(진입 속도 x 비율)은 감속을 시작하는 순간의 속도로 정함 -> 선에서 다시 재지 않음 (미리 줄인 속도 x 비율이 되지 않게).
        선을 놓치면(line_rem 없음) 그때 상한 그대로 둠. 정지선·나가는 선에는 안 씀."""
        ps = float(self.c.get('pre_slow_s', 0.0) or 0.0)
        if ps <= 0.0 or self._line_kind(s) != 'in' or s.get('cap_after', None) is None:
            return
        off = float(self.c.get('bumper_ahead', 0.0)) if s.get('ref', 'bumper') == 'bumper' else 0.0
        v = max(0.0, o.v or 0.0)
        d = o.line_rem - v * float(self.c.get('line_pred_s', 0.0)) - float(s.get('at', 0.0)) - off   # 판정까지 남은 거리
        pre = self.st.get('pre')
        if pre is None:
            if self.st.get('pre_skip') or v <= 0.0 or d > v * ps or d <= 0.0:
                return
            v0 = v
            if o.v_entry is not None and math.isfinite(o.v_entry) and o.v_entry > 0.0:
                v0 = float(o.v_entry)
            tgt = self._cap_val(s['cap_after'], o, ev)
            if tgt is None or tgt >= v0:
                self.st['pre_skip'] = True            # 줄일 것 없음 (하한 때문 등) -> 선에서 예전대로
                return
            self.st['pre'] = pre = (v0, float(tgt), d, self.cap)   # 마지막 = 감속 전 상한 (앞 미션에서 이어 온 것, 없으면 None)
            fr = min(1.0, max(0.0, float(self.c.get('pre_slow_frac', 1.0))))
            ev.append(f'{self.mis()["name"]}: 흰 선 {d:.2f} m 전 -> {v0:.2f} 에서 {v0 - (v0 - float(tgt)) * fr:.2f} m/s 까지 미리 감속 ({ps:.2f} s), 선 지나면 {float(tgt):.2f}')
        v0, tgt, d0, prev = pre
        fr = min(1.0, max(0.0, float(self.c.get('pre_slow_frac', 1.0))))
        t_pre = v0 - (v0 - tgt) * fr                 # 12-12: 선에 닿을 때 상한 (fr 1/3 = 줄일 양의 1/3 만 선 앞에서)
        f = min(1.0, max(0.0, d / d0)) if d0 > 0 else 0.0
        cap = t_pre + (v0 - t_pre) * f
        self.cap = cap if prev is None else min(prev, cap)

    # ---------- 한 주기 ----------
    def update(self, o: Obs) -> Out:
        ev = []
        if self.t_mis is None:
            self._enter_mission(self.i, o.t, 'start', ev)
        signal = any(self._green_wait(s) for s in (self.mis() or {}).get('steps', ()))
        dets = o.dets if signal or not self.c['fix_signal_stop'] else [v for v in o.dets if v[0] != 'light_front_go']
        self.tr.update(o.t, dets, o.det_frame, self.c)
        if not self.done_all:
            self._check_skip_force(o, ev)
        if o.fork_choice in self.c['route_side'] and not o.fork_done:
            self.route = self.c['route_side'][o.fork_choice]
        if o.fork_done:
            self.fork_done = True
        if not self.done_all:
            self._run_step(o, ev)

        out = Out(mission=self.i, name=(self.mis() or {}).get('name', 'end'), step=self.k, mode=self.mode,
                  v_cap=self.cap, events=ev)
        s = self.step()
        out.arm_line = bool(s and s['type'] == 'line')
        out.line_reset = out.arm_line and self.st.get('line_new', False)
        self.st['line_new'] = False
        m = self.mis()
        if m and m.get('route_side') and self.route:
            out.route_side = self.route
        elif self.hold_route and not o.fork_done and o.travel < self.hold_route[1]:
            out.route_side = self.hold_route[0]      # 12-10: 바닥 글자 뒤 route_hold_m 까지 (섬 옆에서 넘겨받아도 고른 길 유지)
        else:
            self.hold_route = None
        out.floor_passed = bool(s and s['type'] == 'mode' and s.get('until') == 'floor_passed' and self.st.get('floor_passed'))
        # 센서 정지 (도균 12-09: 이것만 멈춤)
        if not (o.cam_ok and o.scan_ok):
            out.sensor_stop = True; out.v_cap = 0.0
        # stop 선 다가가기 감속
        if s and s['type'] == 'line' and s.get('stop') and o.line_rem is not None:
            d = max(0.0, o.line_rem - float(s.get('at', 0.0)))
            v = max(self.c['v_creep'], math.sqrt(2 * self.c['decel'] * d))
            out.v_cap = v if out.v_cap is None else min(out.v_cap, v)
        return out

    def _check_skip_force(self, o, ev):
        m = self.mis()
        step = self.step()
        # 신호 정지선 도달과 같은 주기의 주차 검출도 정지 판정보다 우선할 수 없다.
        if self.c['protect_signal_wait'] and self._green_wait(step):
            return
        if (self.c['protect_signal_wait'] and step and step.get('stop') and self.k + 1 < len(m['steps'])
                and self._green_wait(m['steps'][self.k + 1])
                and o.line_rem is not None and self._line_hit(step, o)):
            return
        # 1) 위치가 이 미션 구간 끝을 지남 -> 강제 진행
        if in_box(o.pose, m.get('exit')):
            ev.append(f'미션 {m["name"]}: 위치가 구간을 지남 -> 강제 진행')
            self._enter_mission(self.i + 1, o.t, 'force', ev); return
        # 2) 시간 초과 -> 그 미션만 포기
        to = float(m.get('timeout_s', 0) or 0)
        if to > 0 and o.t - self.t_mis > to:
            ev.append(f'미션 {m["name"]}: {to:.0f} s 넘음 -> 포기하고 다음')
            self._enter_mission(self.i + 1, o.t, 'timeout', ev); return
        # 2.5) 회피/갈림길이 이미 시작됐는데 상태머신이 아직 앞 미션에 묶여 있으면 즉시 회피+갈림길로 전이 (지연 방지)
        if o.avoid_mode == 1 or (o.fork_choice in self.c['route_side'] and not o.fork_done):
            for j in range(self.i + 1, len(self.M)):
                mj = self.M[j]
                if mj.get('route_side') or any(st.get('type') == 'mode' and st.get('mode') == 'avoid' for st in mj.get('steps', [])):
                    why_txt = '회피 시작' if o.avoid_mode == 1 else '갈림길 확정'
                    ev.append(f'{mj["name"]} 신호({why_txt}) -> 앞 미션 건너뜀')
                    between = [self.M[q]['name'] for q in range(self.i + 1, j)]
                    self._enter_mission(j, o.t, 'skip', ev)
                    self.missed += between
                    return
        # 3) 다음 미션 시작 신호 -> 건너뛰기 (until_next 단계면 정상 끝). 회피가 조향을 잡고 있는 동안은 안 넘김
        # 갈림길 끝(fork_done)이면 회피 노드가 아직 모드 1이어도 콘 표지판 건너뛰기 허용
        if o.avoid_mode == 1 and not self.fork_done:
            return
        for j in (self.i + 1, self.i + 2):
            if j >= len(self.M):
                break
            s0 = self.M[j]['steps'][0]
            if s0['type'] != 'sign':
                continue
            cur = self.step()
            own = set(cur['classes']) if cur is not None and cur['type'] == 'sign' else set()
            # 지금 단계가 같은 표지판을 기다리는 중이면 그 표지판은 지금 미션 것 (예: 서행 표지판 = 감속구간·지그재그 둘 다)
            # 이미 앞 미션이 쓴 표지판(같은 연속 구간)은 다시 안 씀. 예: 출발 직후 서행 표지판으로 감속구간 시작 -> 바로 지그재그로 건너뛰던 문제
            cls = [cl for cl in s0['classes'] if cl not in own
                   and self.tr.since.get(cl, -1e9) > self.used.get(cl, -1e9)
                   and self.tr.count(cl) >= max(int(s0.get('frames', 3)), self.c['skip_frames'])]
            if not cls:
                continue
            normal = cur is not None and cur['type'] == 'until_next' and j == self.i + 1
            fresh = all(self.tr.since.get(cl, -1e9) >= self.t_mis + self.c['skip_min_s'] for cl in cls)
            win = in_box(o.pose, self.M[j].get('window'))
            if win is False or (win is None and not fresh and not normal):
                continue      # 위치가 그 미션 구간 밖 / 위치 없고 이 미션 들어오기 전부터 보이던 표지판 -> 무시
            ev.append(f'{self.M[j]["name"]} 신호({cls[0]}) -> ' + ('정상 넘김' if normal else f'미션 {m["name"]} 놓침, 건너뜀'))
            if normal:
                self._enter_mission(j, o.t, 'done', ev)
            else:
                between = [self.M[q]['name'] for q in range(self.i + 1, j)]
                self._enter_mission(j, o.t, 'skip', ev)
                self.missed += between
            self._use(cls)
            self._next_step(o.t, ev)     # 시작 신호 단계는 이미 만족
            return

    @staticmethod
    def _green_wait(step):
        return bool(step and step['type'] == 'hold_until' and 'light_front_go' in step['classes'])

    def _run_step(self, o, ev):
        for _ in range(4):           # 한 주기에 여러 단계가 바로 끝날 수 있음 (cap 등)
            s = self.step()
            if s is None:
                return
            k0, i0 = self.k, self.i
            self._do(s, o, ev)
            if self.c['fix_signal_stop'] and s.get('stop') and self._green_wait(self.step()):
                # 이번 update의 최종 출력 자체를 0으로 확정한다. 다음 갱신부터 출발을 판단한다.
                self.cap = 0.0
                self.tr.n['light_front_go'] = 0
                return
            if (self.k, self.i) == (k0, i0) or self.done_all:
                return

    def _do(self, s, o, ev):
        ty = s['type']; t = o.t
        if ty == 'sign':
            win = in_box(o.pose, self.mis().get('window'))
            if self._sign_ok(s) and win is not False:
                ev.append(f'{self.mis()["name"]}: {"/".join(s["classes"])} 확인')
                self._use([cl for cl in s['classes'] if self.tr.count(cl) > 0])
                self._next_step(t, ev)
        elif ty == 'line':
            if 'armed' not in self.st:
                self.st['armed'] = True; self.st['line_new'] = True
                return
            if o.line_rem is not None and not self._line_hit(s, o):
                self._pre_slow(s, o, ev)
            if o.line_rem is not None and self._line_hit(s, o):
                if 'pre' in self.st:
                    self.cap = self.st['pre'][1]          # 12-11: 감속 시작 때 정한 서행 값 (선 순간 속도는 이미 줄어 있음)
                elif 'cap_after' in s:
                    self.cap = self._cap_val(s['cap_after'], o, ev)
                ev.append(f'{self.mis()["name"]}: 흰 가로선 (남은 {o.line_rem:+.3f} m) -> 속도 상한 {self.cap}')
                self._next_step(t, ev)
        elif ty == 'cap':
            self.cap = self._cap_val(s.get('cap'), o, ev); self._next_step(t, ev)
        elif ty == 'hold':
            self.cap = 0.0
            if t - self.t_step >= float(s['time_s']):
                self.cap = self._cap_val(s.get('cap_after'), o, ev); ev.append(f'{self.mis()["name"]}: {s["time_s"]} s 정지 끝 -> 출발')
                self._next_step(t, ev)
        elif ty == 'hold_until':
            self.cap = 0.0
            mx = float(s.get('max_s', 0) or 0)
            green = self.c['protect_signal_wait'] and self._green_wait(s)
            if green and not (o.cam_ok and o.scan_ok):
                self.tr.n['light_front_go'] = 0
                return
            if self._sign_ok(s) or (not green and mx > 0 and t - self.t_step >= mx):
                self.cap = self._cap_val(s.get('cap_after'), o, ev)
                ev.append(f'{self.mis()["name"]}: ' + ('출발 신호 확인 -> 출발' if self._sign_ok(s) else f'{mx:.0f} s 기다림 끝 -> 출발'))
                self._next_step(t, ev)
        elif ty == 'mode':
            self.mode = s['mode']
            if self._mode_done(s, o):
                ev.append(f'{self.mis()["name"]}: {s["mode"]} 끝 -> 차선')
                if (s.get('until') == 'floor_passed' and self.mis().get('route_side') and self.route
                        and 'gone_travel' in self.st and float(self.c['route_hold_m']) > 0):
                    self.hold_route = (self.route, self.st['gone_travel'] + float(self.c['route_hold_m']))
                    ev.append(f'갈림길 길 신호 {self.route} 유지: 바닥 글자 뒤 {float(self.c["route_hold_m"]):.1f} m 까지')
                self.mode = 'lane'
                self._next_step(t, ev)
        elif ty == 'until_next':
            pass

    def _mode_done(self, s, o):
        u = s.get('until')
        if u == 'cone_done':
            return o.cone_done
        if u == 'park_stop':
            return o.park_state == 3 and False      # 주차는 마지막: 멈춘 채 끝 (모드 유지)
        if u == 'floor_passed':
            st = self.st; c = self.c
            seen = any(self.tr.count(cl) >= c['floor_frames'] for cl in c['floor_classes'])
            if seen:
                st['floor_seen'] = True; st.pop('gone_t', None); st.pop('gone_travel', None); st['floor_passed'] = False
                return False
            # 회피가 끝났거나(모드 0) 갈림길 차로 변경이 끝났으면(fork_done) 바닥 글자 지난 뒤 끝
            if not st.get('floor_seen'):
                return False
            if 'gone_t' not in st:      # 글자가 사라진 때부터 셈 (회피가 아직 켜져 있어도)
                st['gone_t'] = o.t; st['gone_travel'] = o.travel
            passed = o.t - st['gone_t'] >= c['floor_gone_s'] and o.travel - st['gone_travel'] >= c['floor_after_m']
            st['floor_passed'] = passed        # 12-10: 회피 중이어도 알림 -> avoid_node 가 floor_release true 일 때만 이걸로 회피를 끝냄
            if o.avoid_mode == 1 and not self.fork_done:
                return False
            return passed
        return False
