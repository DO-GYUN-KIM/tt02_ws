"""미션 노드: 차선 추종 + 직선 구간 상자 회피(차선 변경).

실제 트랙은 상자 장애물 + 차선뿐이다 (사용자, 2026-10-08). 예전 트랙 설계안 순서(회피 -> 코너 -> 터널 ->
차단기 -> 회전 교차로)는 실제 트랙에 없는 단계에서 멈춰 회피가 한 번만 되었으므로 뺐다 (10-19).
회피 판단은 avoid.py. 입력:
  perception/lane       차선 보임/횡오차, own_line(지금 따라가는 흰선 +1 왼쪽, -1 오른쪽)
  control/in_corner     controller 코너 판정. 회피 시작은 직선에서만 (사용자 제안 10-19: 장애물은 직선에만 있음)
  lidar/obstacle        차로별 장애물
출력: mission/cmd (속도, 정지), mission/target_line (따라갈 흰선)
"""
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Bool, Int8
from tt02_interfaces.msg import LaneInfo, MissionCmd, Obstacle

from .avoid import Avoid, AvoidInput, AvoidOutput, AvoidParams


class Mission(Node):
    def __init__(self):
        super().__init__('mission')
        p = self.declare_parameter
        self.v_lane = p('speed.lane', 0.8).value
        self.v_slow = p('speed.slow', 0.5).value
        # 회피 중 속도 (10-21 사용자: 느린 게 아니라 민첩하게). 음수면 speed.lane과 같게
        v_avoid = p('avoid.speed', -1.0).value
        self.v_avoid = self.v_lane if v_avoid < 0 else v_avoid
        self.lane_timeout_s = p('lane_timeout_s', 0.5).value
        self.stale_s = p('input_timeout_s', 0.5).value      # in_corner, obstacle가 이보다 오래되면 없는 것으로 봄
        d = AvoidParams()
        ap = AvoidParams(**{k: type(getattr(d, k))(p(f'avoid.{k}', getattr(d, k)).value)
                            for k in d.__dataclass_fields__})
        self.avoid = Avoid(ap, log=self.get_logger().info)
        # 회피 켜고 끄기 (10-20 사용자 요청: 주행 중 비교용). 끄면 늘 LANE, 선 바꾸기 명령 없음, 속도는 켰을 때와 같음.
        #   ros2 param set /mission avoid.enabled false   (런치 다시 안 띄워도 바로 적용)
        self.enabled = p('avoid.enabled', True).value
        self.add_on_set_parameters_callback(self.on_params)
        self.lane = LaneInfo()
        self.lane_t = None
        self.in_corner, self.corner_t = True, None
        self.obs, self.obs_t = Obstacle(), None
        self.create_subscription(LaneInfo, 'perception/lane', self.on_lane, 10)
        self.create_subscription(Bool, 'control/in_corner', self.on_corner, 10)
        self.create_subscription(Obstacle, 'lidar/obstacle', self.on_obs, 10)
        self.pub = self.create_publisher(MissionCmd, 'mission/cmd', 10)
        self.target_pub = self.create_publisher(Int8, 'mission/target_line', 10)
        self.create_timer(0.05, self.tick)

    def on_params(self, params):
        for q in params:
            if q.name == 'avoid.enabled':
                if q.type_ != q.Type.BOOL:
                    return SetParametersResult(successful=False, reason='avoid.enabled는 true/false')
                if q.value != self.enabled:
                    self.get_logger().info('회피 %s' % ('켬' if q.value else '끔'))
                    # 회피 도중에 꺼도 LANE으로 돌아가고, 차는 지금 따라가는 선을 계속 탄다
                    self.avoid = Avoid(self.avoid.p, log=self.get_logger().info)
                self.enabled = q.value
        return SetParametersResult(successful=True)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_lane(self, msg):
        self.lane = msg
        if msg.valid:
            self.lane_t = self.now()

    def on_corner(self, msg):
        self.in_corner, self.corner_t = msg.data, self.now()

    def on_obs(self, msg):
        self.obs, self.obs_t = msg, self.now()

    def fresh(self, t, timeout):
        return t is not None and self.now() - t < timeout

    def tick(self):
        now = self.now()
        i = AvoidInput()
        i.lane_ok = self.fresh(self.lane_t, self.lane_timeout_s)
        i.lateral_m = self.lane.lateral_m
        i.lane_side = self.lane.own_line
        i.heading_rad = self.lane.heading_rad
        # 코너 판정이 안 오면(controller가 정지 중 등) 직선이 아닌 것으로 봐서 회피를 시작하지 않는다
        i.straight = self.fresh(self.corner_t, self.stale_s) and not self.in_corner
        if self.fresh(self.obs_t, self.stale_s):
            o = self.obs
            i.own_x = o.x_m if o.in_lane else -1.0
            i.left_x, i.right_x = o.left_x_m, o.right_x_m
            i.left_beside, i.right_beside = o.left_beside, o.right_beside
        else:
            self.get_logger().warn('lidar/obstacle 없음: 회피 판정 불가', throttle_duration_sec=5.0)
        out = self.avoid.step(now, i) if self.enabled else AvoidOutput()
        cmd = MissionCmd()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.state = out.state
        cmd.target_line = out.target_line
        cmd.speed_mps = self.v_avoid if out.slow else self.v_lane
        cmd.stop = out.stop
        self.pub.publish(cmd)
        self.target_pub.publish(Int8(data=out.target_line))


def main():
    rclpy.init()
    rclpy.spin(Mission())
