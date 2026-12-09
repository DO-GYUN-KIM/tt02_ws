"""갈림길(미션 7) 노드 (12-08). 표지판 A/B 투표 -> 고른 길 알림 -> 콘이 가까이 보이면 갈림길 끝.

입력
  /det/boxes    box_det_node 출력 [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n]
  /avoid/state  회피 노드 상태 [모드, ...]. 모드가 1(회피)이 되면 = 상자 구간에 들어옴 -> 투표 무장(arm)
출력
  /fork/state   Float32MultiArray [무장, 확정, 고른 길(0 모름/1 A/2 B), A 점수, B 점수, 큰 쪽 비율,
                                   바닥 글자 확인(-1 모름/0 틀림/1 맞음), 끝(0/1), A 표 수, B 표 수]
                avoid_node(fork_goal: true)가 받아서 회피 경로 끝 차선을 A = 왼쪽 차선, B = 오른쪽 차선으로 함.
갈림길 끝 (도균 12-08 제안: 갈림길 지나 코너 돌면 바로 콘 구간 -> 콘이 잡히면 콘 미션으로 넘김)
  12-03 녹화 확인: 콘은 섬 앞(뒷축 x 5.2 m)부터 멀리(2~6 m) 보임 -> '콘이 보이면'이 아니라
  '콘 cone_n 개 이상이 차 앞 cone_x m, 옆 cone_y m 안에 cone_frames 장 연속'일 때 끝. 이 조건은 합류 뒤 코너에서 처음 맞음.
  끝나면 /fork/state 끝 = 1 을 done_hold_s 초 동안 낸 뒤 처음 상태로 (다음 바퀴).
  콘이 안 잡히는 경우를 위해 확정 뒤 done_timeout_s 초가 지나면 끝.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String

from . import fork_core as FC

CONE = 12


class ForkNode(Node):
    def __init__(self):
        super().__init__('fork')
        P = self.declare_parameter
        for k, v in FC.DEFAULT.items():
            P(k, v)
        P('det_topic', '/det/boxes')
        P('arm_on_avoid', True)      # 회피 시작 = 상자 구간 = 갈림길 앞 -> 투표 시작
        P('cone_conf', 0.4); P('cone_x', 1.2); P('cone_y', 0.6); P('cone_n', 2); P('cone_frames', 2)
        P('done_timeout_s', 25.0)
        P('done_hold_s', 1.0)
        P('img_w', 640)
        P('tau_cam', 0.10)           # /det/boxes[0] 은 Float32 라 128 s 단위로 뭉개짐 -> 노드 시계(self.now) 기준 통일
        P('pub_route_side', False)   # 단독 avoid+fork 시험용 (race.launch 에서는 mission_sm 이 발행)
        self.V = FC.ForkVote(self.cfg())
        self.cone_k = 0; self.done = False; self.t_done = None
        self.pub = self.create_publisher(Float32MultiArray, '/fork/state', 10)
        self.pub_side = self.create_publisher(String, '/lane_follow/route_side', 5) if self.get_parameter('pub_route_side').value else None
        self.create_subscription(Float32MultiArray, self.get_parameter('det_topic').value, self.on_det, 10)
        self.create_subscription(Float32MultiArray, '/avoid/state', self.on_avoid, 10)
        self.create_timer(0.1, self.publish)
        self.get_logger().info('fork 시작: 회피가 시작되면 표지판 투표, A = 왼쪽 / B = 오른쪽 차선')

    def cfg(self):
        return {k: self.get_parameter(k).value for k in FC.DEFAULT}

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_avoid(self, m):
        if self.get_parameter('arm_on_avoid').value and len(m.data) and m.data[0] >= 0.5 and not self.V.armed and not self.done:
            self.V.arm(self.now())
            self.get_logger().info(f'회피 시작 -> 갈림길 표지판 투표 시작 (무장 전 표 {self.V.n_votes[1]}/{self.V.n_votes[2]})')

    def on_det(self, m):
        d = np.asarray(m.data, float)
        if len(d) < 2:
            return
        n = int(d[1]); D = d[2:2 + 8 * n].reshape(n, 8) if n > 0 else np.zeros((0, 8))
        # /det/boxes[0] 은 Float32 Unix epoch (~1.8e9)라 128 s 단위로 양자화됨 -> arm()/done 과 같은 Float64 노드 시계로 통일
        t = self.now() - float(self.get_parameter('tau_cam').value)
        if self.done:
            if self.now() - self.t_done > self.get_parameter('done_hold_s').value:
                self.V.reset(); self.done = False; self.cone_k = 0
            return
        was = self.V.locked
        self.V.update(t, D.tolist(), img_w=int(self.get_parameter('img_w').value))
        if self.V.locked and not was:
            s = self.V.state()
            self.get_logger().info(f"갈림길 확정: {'A(왼쪽)' if s['choice'] == FC.A else 'B(오른쪽)'} ({s['why']}), "
                                   f"점수 A {s['SA']:.2f} / B {s['SB']:.2f}, 표 A {s['nA']} / B {s['nB']}")
        if not self.V.locked:
            return
        g = lambda k: self.get_parameter(k).value
        near = (D[:, 0] == CONE) & (D[:, 1] >= g('cone_conf')) & (D[:, 2] < g('cone_x')) & (np.abs(D[:, 3]) < g('cone_y'))
        self.cone_k = self.cone_k + 1 if near.sum() >= g('cone_n') else 0
        why = None
        if self.cone_k >= g('cone_frames'):
            why = f'콘 {int(near.sum())}개 가까이 보임'
        elif t - self.V.t_lock > g('done_timeout_s'):
            why = f"확정 뒤 {g('done_timeout_s')} s"
        if why:
            self.done = True; self.t_done = self.now()
            self.get_logger().info(f'갈림길 끝 ({why}) -> 콘 미션으로')

    def publish(self):
        s = self.V.state()
        chk = -1.0 if s['check'] is None else float(s['check'])
        self.pub.publish(Float32MultiArray(data=[float(s['armed']), float(s['locked']), float(s['choice']), s['SA'], s['SB'],
                                                 float(s['ratio']), chk, float(self.done), float(s['nA']), float(s['nB'])]))
        if self.pub_side is not None:
            side = ('L' if s['choice'] == FC.A else 'R' if s['choice'] == FC.B else '') if (s['locked'] and not self.done) else ''
            self.pub_side.publish(String(data=side))


def main():
    rclpy.init()
    n = ForkNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
