"""코스 순서형 상태머신.

순서(트랙 설계안 기준): ③ 회피 -> ⑤ 속도 제한 -> ⑥ 연속 코너 -> ② 터널 -> ④ 차단기 -> ① 회전 교차로
속도 제한 구간이 ③을 포함하도록 바뀌었으므로 SPEED_LIMIT은 다른 상태와 겹칠 수 있는 '플래그'로 둔다.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8
from tt02_interfaces.msg import LaneInfo, MissionCmd, Obstacle, SceneInfo, Walls

ORDER = ['AVOID', 'CORNER', 'TUNNEL', 'BARRIER_STOP', 'ROUNDABOUT']


class Mission(Node):
    def __init__(self):
        super().__init__('mission')
        p = self.declare_parameter
        self.v = {k: p(f'speed.{k}', d).value for k, d in [
            ('lane', 0.8), ('slow', 0.5), ('corner', 0.6), ('tunnel', 0.5), ('approach', 0.5)]}
        self.laps_total = p('laps', 2).value
        self.state = 'LANE'
        self.next_idx = 0
        self.lap = 1
        self.speed_limit = False
        self.sign = ''
        self.branches_seen = 0
        self.target_line = 0                          # 차선 변경 요청 (+1 왼쪽, -1 오른쪽 흰선). 바꾼 뒤엔 그 선에 머문다
        self.lane = LaneInfo(); self.obs = Obstacle(); self.scene = SceneInfo(); self.walls = Walls()
        self.lane_t = None
        self.lane_timeout_s = p('lane_timeout_s', 0.5).value
        self.create_subscription(LaneInfo, 'perception/lane', self.on_lane, 10)
        self.create_subscription(Obstacle, 'lidar/obstacle', lambda m: setattr(self, 'obs', m), 10)
        self.create_subscription(SceneInfo, 'perception/scene', lambda m: setattr(self, 'scene', m), 10)
        self.create_subscription(Walls, 'lidar/walls', lambda m: setattr(self, 'walls', m), 10)
        self.pub = self.create_publisher(MissionCmd, 'mission/cmd', 10)
        self.target_pub = self.create_publisher(Int8, 'mission/target_line', 10)
        self.create_timer(0.05, self.tick)

    def on_lane(self, msg):
        self.lane = msg
        if msg.valid:
            self.lane_t = self.get_clock().now()

    def lane_fresh(self):
        return self.lane_t is not None and \
            (self.get_clock().now() - self.lane_t).nanoseconds * 1e-9 < self.lane_timeout_s

    def go(self, state):
        self.get_logger().info(f'{self.state} -> {state} (lap {self.lap})')
        self.state = state

    def expected(self):
        return ORDER[self.next_idx] if self.next_idx < len(ORDER) else None

    def done_mission(self):
        self.next_idx += 1
        self.go('LANE')

    def tick(self):
        cmd = MissionCmd()
        cmd.header.stamp = self.get_clock().now().to_msg()
        s = self.scene
        # 속도 제한 플래그 (다른 상태와 동시에 켜질 수 있음)
        self.speed_limit = s.red_ratio > 0.3        # TODO 임계값, 히스테리시스

        if self.state == 'LANE':
            exp = self.expected()
            if not self.lane_fresh():
                pass                                  # 차선을 못 보는 동안은 미션을 진행하지 않는다 (controller가 정지)
            elif exp == 'AVOID' and self.obs.in_lane and self.lane.own_line != 0:
                self.target_line = -self.lane.own_line    # 장애물은 두 흰선에 번갈아 있음 -> 지금 선의 반대쪽 흰선으로
                self.go('AVOID')
            elif exp == 'CORNER' and abs(self.lane.curvature) > 1.0:   # TODO
                self.go('CORNER')
            elif exp == 'TUNNEL' and s.brightness < 40 and self.walls.left_valid and self.walls.right_valid:
                self.go('TUNNEL')
            elif exp == 'BARRIER_STOP' and (s.stop_line_seen or s.barrier_closed):
                self.go('BARRIER_STOP')
            elif exp == 'ROUNDABOUT' and self.lane.branch_count >= 2:
                self.branches_seen = 0
                self.go('ROUNDABOUT')
            elif exp is None:
                self.lap += 1
                if self.lap > self.laps_total:
                    self.go('FINISH')
                else:
                    self.next_idx = 0
            cmd.speed_mps = self.v['lane']

        elif self.state == 'AVOID':
            cmd.speed_mps = self.v['slow']
            # TODO 회피 구간의 장애물 여러 개를 번갈아 피하기 (지금은 하나 피하고 LANE으로), obstacle 복도를 차 밑 선 기준으로
            if self.obs.detected and self.obs.bearing_rad > 1.6:   # 측면을 지나 후방으로
                self.done_mission()
            elif not self.obs.detected:
                pass                                  # TODO 사라짐 vs 통과 구분

        elif self.state == 'CORNER':
            cmd.speed_mps = self.v['corner']
            if abs(self.lane.curvature) < 0.3:        # TODO
                self.done_mission()

        elif self.state == 'TUNNEL':
            cmd.wall_follow = True
            cmd.speed_mps = self.v['tunnel']
            if s.brightness > 80:                     # TODO 출구 판정
                self.done_mission()

        elif self.state == 'BARRIER_STOP':
            cmd.speed_mps = self.v['approach']
            if s.stop_line_seen and s.stop_line_dist_m < 0.15:    # TODO 정지 거리 표
                cmd.stop = True
                if s.sign:
                    self.sign = s.sign
                if self.sign and not s.barrier_closed:            # TODO 0.5 s 유지
                    self.done_mission()

        elif self.state == 'ROUNDABOUT':
            cmd.speed_mps = self.v['slow']
            need = 1 if self.sign == 'exit_now' else 2
            # TODO 분기 이벤트 카운트(불감대 포함) 후 need번째 분기에서 탈출 가지 선택
            cmd.branch_choice = 0

        elif self.state == 'FINISH':
            cmd.stop = True

        if self.speed_limit and not cmd.stop:
            cmd.speed_mps = min(cmd.speed_mps, self.v['slow'])
        cmd.state = self.state
        cmd.target_line = self.target_line
        self.pub.publish(cmd)
        self.target_pub.publish(Int8(data=cmd.target_line))


def main():
    rclpy.init()
    rclpy.spin(Mission())
