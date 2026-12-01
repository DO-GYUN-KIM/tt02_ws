"""10번 신호등 미션 출발 판단 (ROS 없이 쓰는 순수 파이썬 모듈).

도균 결정 (2026-12-01, 선택지 1번): 정지선에 선 뒤에만 신호등을 보고,
정면에서 크게 보이는 초록(light_go)이 N장 연속일 때 출발한다. 기준값은 전부 config에서 받는다.

근거 (2026-12-01 측정, 학교컴 label_1124/light_eval_1201/결과_신호등_1201.md):
- 상자 높이 120 px 이상(정지선 거리)에서는 초록 32/32, 빨강 45/45, 색 혼동 0.
- 45 px 미만에서는 거의 못 본다. 정지선 거리만 믿는다.
- 잘못된 출발 후보: 차가 옆을 지날 때 보이는 신호등 '옆면' 초록(앞면이 빨강일 때),
  사람 다리. 둘 다 2장 이상 연속되지 않았다 -> 연속 N장 + 크기 기준으로 막는다.

사용법 (미션 상태머신 쪽):
    gate = LightGate(LightGateParams.from_dict(params))
    gate.arm(now_s)                       # 정지선에 완전히 선 순간
    go = gate.update(now_s, detections)   # 검출 결과가 나올 때마다
    gate.disarm()                         # 미션 종료/상태 이탈 시
detections: [(cls_name, conf, x1, y1, x2, y2), ...]  (원본 이미지 픽셀 좌표)
"""
from dataclasses import dataclass, fields


@dataclass
class LightGateParams:
    go_class: str = 'light_go'
    stop_class: str = 'light_stop'
    conf_min: float = 0.5            # 측정: 0.25와 0.5 모두 색 혼동 0, 0.5가 오인식이 적음
    min_box_h_px: float = 100.0      # 측정: 정지선 거리 상자 128~178 px. 45 px 미만은 못 봄
    aspect_min: float = 1.6          # 상자 높이/폭. 정면 신호등 측정 중앙값 약 2.5~2.8
    aspect_max: float = 4.0          # 옆면(폭이 좁음)을 거르기 위한 상한. TODO 옆면 실측 후 조정
    x_center_min: float = 0.0        # 상자 중심 x 허용 범위(이미지 폭 대비 0~1). 기본은 제한 없음
    x_center_max: float = 1.0
    image_width_px: float = 640.0
    min_go_frames: int = 3           # 연속 초록 장수
    min_go_duration_s: float = 0.2   # 첫 초록부터 이 시간 이상 유지
    max_gap_frames: int = 1          # 검출이 빈 프레임은 이만큼까지 연속으로 봐 줌(초록·빨강 모두 없을 때)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


class LightGate:
    def __init__(self, params: LightGateParams):
        self.p = params
        self.armed = False
        self._reset()

    def _reset(self):
        self.go_count = 0
        self.gap = 0
        self.go_start_s = None
        self.decided = False

    def arm(self, now_s):
        """정지선에 완전히 선 뒤 호출. 이전 판단은 모두 버린다."""
        self.armed = True
        self._reset()

    def disarm(self):
        self.armed = False
        self._reset()

    def _valid(self, det):
        cls, conf, x1, y1, x2, y2 = det
        p = self.p
        if cls not in (p.go_class, p.stop_class) or conf < p.conf_min:
            return False
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h < p.min_box_h_px:
            return False
        if not (p.aspect_min <= h / w <= p.aspect_max):
            return False
        cx = 0.5 * (x1 + x2) / p.image_width_px
        return p.x_center_min <= cx <= p.x_center_max

    def update(self, now_s, detections):
        """True를 돌려주면 출발. 한 번 True가 되면 disarm/arm 전까지 계속 True."""
        if not self.armed:
            return False
        if self.decided:
            return True
        valid = [d for d in detections if self._valid(d)]
        has_go = any(d[0] == self.p.go_class for d in valid)
        has_stop = any(d[0] == self.p.stop_class for d in valid)

        if has_stop or (has_go and has_stop):
            # 빨강이 하나라도 보이면 초록 판단을 처음부터 다시 (안전 쪽)
            self.go_count, self.gap, self.go_start_s = 0, 0, None
        elif has_go:
            if self.go_count == 0:
                self.go_start_s = now_s
            self.go_count += 1
            self.gap = 0
        else:
            self.gap += 1
            if self.gap > self.p.max_gap_frames:
                self.go_count, self.go_start_s = 0, None

        if (self.go_count >= self.p.min_go_frames
                and now_s - self.go_start_s >= self.p.min_go_duration_s):
            self.decided = True
        return self.decided
