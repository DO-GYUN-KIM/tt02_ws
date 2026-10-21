"""뒷축 기준 pure pursuit (ROS 의존 없음, 시뮬·단위 테스트에서 그대로 씀).

10-20 오프라인 시뮬(tools/sim/study_redesign.py)에서 가장 좋았던 조향식. 기존 pure_pursuit 모드는
범퍼에서 lookahead_m 앞 한 점을 뒷축용 공식에 넣어 기하가 맞지 않았고 거리도 짧았다 (시뮬에서 최하).
여기서는
  1) 인식이 준 (미리보기 횡위치, 접선 방향, 곡률)로 선 모델 y(x) = y0 + tanψ (x-la) + ½ k (x-la)^2 를 만들고
     (x 는 범퍼 기준 전방, y 좌측. 곡률은 2차식 맞춤이 실제의 약 2배로 나와 curv_scale 로 나눔)
  2) 카메라 지연 + 반 프레임 동안 차가 움직인 만큼 선 모델을 지금 차 좌표로 옮기고 (최근 명령 -> 서보 1차 모델로 바퀴각 추정)
  3) 뒷축에서 L_d = a + b*speed 앞의 선 위 점을 조준: steer = atan(2 L sin α / L_d)
  4) 명령에 저역통과 (계수 lowpass, 1이면 끔) 를 건다.
선 방향 항, 앞축 횡오차 항은 넣지 않는다 (시뮬: 넣을수록 커브 안쪽으로 파고듦).
속도는 실측이 아니라 이름표(0.5~1.0)이므로 L_d 도 그 기준. 모든 계수는 트랙에서 튜닝 전 [시뮬 기준].
"""
import math
import numpy as np


class RearPursuit:
    def __init__(self, wheelbase=0.257, axle_behind_bumper=0.06, lookahead_a=0.3, lookahead_b=0.5,
                 delay_s=0.08, cam_period_s=1.0 / 30.0, lowpass=0.5, curv_scale=2.0, servo_tau_s=0.06,
                 max_steer=0.33):
        self.L = wheelbase
        self.ab = axle_behind_bumper
        self.a, self.b = lookahead_a, lookahead_b
        self.delay = delay_s
        self.cam_period = cam_period_s
        self.lp = lowpass
        self.curv_scale = max(curv_scale, 1e-6)
        self.tau = servo_tau_s
        self.max_steer = max_steer
        self.reset()

    def reset(self):
        self.prev_cmd = 0.0        # 직전 출력 (클립 후)
        self.delta_est = 0.0       # 서보 모델로 추정한 지금 바퀴각
        self.lp_state = 0.0

    # ---- 선 모델 (범퍼 좌표) ----
    @staticmethod
    def _eval(y0, m, k, la, x):
        dx = x - la
        return y0 + m * dx + 0.5 * k * dx * dx

    def _predict(self, y0, m, k, la, speed):
        """지연 + 반 프레임 동안 차가 움직인 만큼 선 모델을 지금 차 좌표로 옮겨 다시 맞춘다."""
        T = self.delay + 0.5 * self.cam_period
        kap = math.tan(self.delta_est) / self.L
        dth = speed * kap * T
        if abs(kap) > 1e-6:
            px, py = math.sin(dth) / kap, (1.0 - math.cos(dth)) / kap
        else:
            px, py = speed * T, 0.0
        xs = np.linspace(-0.45, 1.3, 12)
        ys = self._eval(y0, m, k, la, xs)
        c, s = math.cos(dth), math.sin(dth)
        xn = (xs - px) * c + (ys - py) * s
        yn = -(xs - px) * s + (ys - py) * c
        a2, a1, a0 = np.polyfit(xn, yn, 2)
        return float(a0 + a1 * la + a2 * la * la), float(a1 + 2.0 * a2 * la), float(2.0 * a2)

    def step(self, lateral_m, heading_rad, curvature, lookahead_m, speed, dt):
        """한 제어 주기. lateral_m: 미리보기 지점 횡위치(+좌), heading_rad: 접선 방향, curvature: 1/m (+좌),
        lookahead_m: 그 값을 잰 전방 거리(범퍼 기준), speed: 속도 이름표(m/s), dt: 제어 주기(s). 반환: 조향각(rad, +좌)."""
        self.delta_est += (self.prev_cmd - self.delta_est) * dt / max(self.tau, dt)
        y0, m, k = lateral_m, math.tan(heading_rad), curvature / self.curv_scale
        if self.delay > 0.0 and speed > 0.0:
            y0, m, k = self._predict(y0, m, k, lookahead_m, speed)
        ld = max(self.a + self.b * speed, 0.1)
        x_rear = -(self.ab + self.L)                       # 뒷축 x (범퍼 기준)
        yt = self._eval(y0, m, k, lookahead_m, x_rear + ld)
        alpha = math.atan2(yt, ld)
        cmd = math.atan2(2.0 * self.L * math.sin(alpha), ld)
        if self.lp < 1.0:
            self.lp_state += self.lp * (cmd - self.lp_state)
            cmd = self.lp_state
        cmd = max(-self.max_steer, min(self.max_steer, cmd))
        self.prev_cmd = cmd
        return cmd
