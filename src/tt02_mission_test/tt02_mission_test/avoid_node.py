"""장애물 회피 시험 노드 (E안 격자 동적계획, 길 없으면 진행). 2026-12-01 첫 실차 시험용 최소 형태.

평소(FOLLOW): 차선 추종(lane_follow) 출력을 그대로 넘김.
  lane_follow의 /lane_follow/steer_rad·speed_mps 는 launch에서 /lane_follow_raw/... 로 바꿔 받고,
  이 노드가 /lane_follow/steer_rad·speed_mps 로 내서 기존 lane_to_drive -> cmd_mux -> drive 로 감 (기존 노드 수정 없음).
회피(AVOID): 내 차선 앞 trigger_x 안에 LiDAR 점이 trigger_min_pts 개 이상, trigger_scans 번 연속이면 시작.
  그 순간 차로 기준 좌표(s 앞, d 왼쪽, 가운데 차선 d=0)를 잡고, 엔코더 거리 + 내가 낸 조향으로 위치를 이어 감.
  차선이 보이면 차로 기준 옆 위치·방향을 조금씩 고침 (차선 한 칸 차이는 가까운 쪽으로 맞춤).
  LiDAR 점을 격자에 기억하고 plan_hz 로 E 경로를 다시 계획, ctrl_hz 로 pure pursuit.
  길이 없으면 충돌을 벌점으로 바꿔 다시 계획(진행), 그래도 없으면 직전 경로 유지.
  복귀 완료 지점(goal)을 지나 가운데로 돌아오면 FOLLOW로. max_avoid_len 넘으면 무조건 FOLLOW.
출력
  /lane_follow/steer_rad, /lane_follow/speed_mps  (lane_to_drive 입력)
  /avoid/state  Float32MultiArray [모드(0 평소/1 회피), s, d, 방향, goal, 계획 ms, 벌점경로 횟수, 직전유지 횟수,
                                    조향 rad, 속도, 기억 칸 수, e0, psi0, 차선 보정 횟수]
  /avoid/path   nav_msgs/Path (frame avoid, x=s, y=d) 녹화·확인용
"""
import math
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Path, Odometry
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, Float32MultiArray

from .avoid_core import AvoidPlanner, DEFAULT_CFG
from .common import EncDist, scan_xy, to_frame, LaneObs, OdomFollow


class AvoidNode(Node):
    def __init__(self):
        super().__init__('avoid')
        for k, v in DEFAULT_CFG.items():
            self.declare_parameter(k, v)
        P = self.declare_parameter
        P('enable', False)                 # launch run:=true 일 때만 true. false면 회피 중 속도 0
        P('v_avoid', 0.35)                 # 회피 중 목표 속도 [m/s]
        P('trigger_x', 1.9)                # 뒷축 앞 이 거리 안 [m] (앞범퍼 앞 약 1.58 m)
        P('trigger_x_min', 0.35)
        P('corridor_half', 0.22)           # 내 차선 가운데에서 좌우 이 안 [m] (상자 반 0.15 + 여유)
        P('trigger_min_pts', 4)
        P('trigger_scans', 2)
        P('entry_lane_d', 0.0)             # 회피 시작 때 차가 있는 차선 (0 = 가운데) [가정: 가운데로 진입]
        P('lidar_x', 0.283); P('lidar_yaw_offset', math.pi)
        P('self_filter_r', 0.18)           # LiDAR에서 이 거리 안은 차 자기 몸 [측정 12-01 녹화분석]
        P('scan_max_range', 3.5)
        P('track_margin', 0.03)            # 바깥 노란 선 밖 이만큼 넘은 점은 버림 (벽·사람)
        P('zone_len', 4.8)                 # 회피 시작점에서 이 앞까지만 장애물로 기억 (구간 뒤 코너 벽이 차로 안에 찍히는 것 막기)
        P('enc_k0', 0.000887); P('enc_timeout_s', 0.5)
        P('lane_fix', True); P('lane_fix_gain_d', 0.2); P('lane_fix_gain_th', 0.2)
        P('odom_source', 'internal')       # 12-03: internal = 엔코더+낸 조향 / lidar = lidar_odom 노드 /odom (ICP+벽 각도). 끊기면 엔코더로 이어감
        P('cam_heading_with_lidar', False)  # 12-03 도균: LiDAR 위치일 때 카메라 차선 방향(psi0)으로 방향을 고치지 않음(시작 방향 포함). true = 예전처럼
        P('psi_gate_deg', 0.0)             # 12-03 B: 차선 방향 값(psi0)이 이 각도를 넘으면 회피 시작·방향 보정에 안 씀. 0 = 끔
        P('lane_fix_gate', 0.12); P('lane_timeout_s', 0.3)
        P('plan_hz', 5.0); P('ctrl_hz', 20.0)
        P('max_avoid_len', 7.0)
        P('end_margin', 0.3)
        P('done_d', 0.08)
        P('fallback', 'proceed')           # proceed = 길 없으면 벌점 경로로 진행 (11-30 평가 기준) / stop
        P('Ld0', 0.3); P('kv', 0.5); P('Ld_min', 0.35)
        P('planner_compare', False)        # 12-02 시험용: 매 계획마다 python·numba 두 판을 모두 돌려 /avoid/compare 로 냄
        g = self.g
        self.pl = AvoidPlanner({k: g(k) for k in DEFAULT_CFG})
        from . import avoid_core
        if g('planner_impl') == 'numba' or g('use_heading') or g('planner_compare'):
            if avoid_core.SL is None:
                self.get_logger().warn('방향 격자(sl3)를 불러오지 못함: use_heading 켜도 numba E 판으로 계산')
            if avoid_core.NB is None:
                self.get_logger().warn('numba를 불러오지 못함: python 판으로 계산')
            else:
                self.get_logger().info(f'numba 판 미리 번역: {self.pl.warmup():.0f} ms')
        self.cmp = []
        self.pub_cmp = self.create_publisher(Float32MultiArray, '/avoid/compare', 10)
        self.enc = EncDist(float(g('enc_k0')))
        self.lane = LaneObs()
        self.mode = 0
        self.pose = [0.0, 0.0, 0.0]
        self.goal = 0.0
        self.path = None
        self.steer = 0.0
        self.v_out = 0.0
        self.t_enc = -1e9
        self.trig_n = 0
        self.plan_ms = 0.0; self.n_soft = 0; self.n_keep = 0; self.n_fix = 0; self.n_psi_rej = 0
        self.raw_v = 0.0
        self.pub_d = self.create_publisher(Float32, '/lane_follow/steer_rad', 10)
        self.pub_v = self.create_publisher(Float32, '/lane_follow/speed_mps', 10)
        self.pub_st = self.create_publisher(Float32MultiArray, '/avoid/state', 10)
        self.pub_path = self.create_publisher(Path, '/avoid/path', 2)
        self.create_subscription(Float32, '/lane_follow_raw/steer_rad', self.on_raw_d, 10)
        self.create_subscription(Float32, '/lane_follow_raw/speed_mps', self.on_raw_v, 10)
        self.create_subscription(Float32MultiArray, '/lane_follow/debug', self.on_lane, 10)
        self.create_subscription(Float32MultiArray, '/encoder/hz', self.on_enc, 20)
        self.of = OdomFollow()
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_timer(1.0 / g('plan_hz'), self.replan)
        self.create_timer(1.0 / g('ctrl_hz'), self.control)
        self.get_logger().info(f"avoid 시작: enable={g('enable')} v_avoid={g('v_avoid')} trigger_x={g('trigger_x')} "
                               f"fallback={g('fallback')}, 계획 방식 {'3D sl3' if g('use_heading') else '2D ' + g('planner_impl')} (평소엔 차선 추종 그대로)")

    def g(self, n):
        return self.get_parameter(n).value

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------------- 평소: 차선 추종 그대로 ----------------
    def on_raw_d(self, m):
        if self.mode == 0:
            self.steer = float(m.data)
            self.pub_d.publish(m)

    def on_raw_v(self, m):
        self.raw_v = float(m.data)
        if self.mode == 0:
            self.pub_v.publish(m)

    def on_lane(self, m):
        t = self.now()
        self.lane.update(m.data, t)
        if self.mode != 1 or not self.g('lane_fix') or not self.lane.good(t, self.g('lane_timeout_s')):
            return
        s, d, th = self.pose
        w = self.g('lane_w')
        c = self.g('entry_lane_d')
        d_raw = -self.lane.e0 * math.cos(self.lane.psi0)          # 차가 보고 있는 차선 가운데 기준 내 옆 위치
        k = round((d - c - d_raw) / w)                           # 몇 번째 차선을 보는지: 지금 추정에 가까운 쪽
        d_obs = c + d_raw + k * w
        if abs(d_obs - d) > self.g('lane_fix_gate'):
            return
        self.pose[1] = d + self.g('lane_fix_gain_d') * (d_obs - d)
        self.of.shift(dd=self.pose[1] - d)
        if self.lidar_heading():
            pass                                   # 방향은 LiDAR(ICP+벽)만 믿음
        elif self.psi_ok(self.lane.psi0):
            self.pose[2] = th + self.g('lane_fix_gain_th') * (-self.lane.psi0 - th)
            self.of.shift(dth=self.pose[2] - th)
        else:
            self.n_psi_rej += 1
        self.n_fix += 1

    def lidar_heading(self):
        return self.g('odom_source') == 'lidar' and not self.g('cam_heading_with_lidar')

    def psi_ok(self, psi0):
        g = float(self.g('psi_gate_deg'))
        return g <= 0 or abs(psi0) <= math.radians(g)

    # ---------------- 위치 ----------------
    def on_enc(self, m):
        if len(m.data) < 3:
            return
        self.t_enc = self.now()
        ds = self.enc.step(float(m.data[2]))
        if self.mode == 1 and ds > 0 and not self.use_odom():
            s, d, th = self.pose
            self.pose = [s + ds * math.cos(th), d + ds * math.sin(th), th + ds / self.g('wb') * math.tan(self.steer)]

    def use_odom(self):
        return self.g('odom_source') == 'lidar' and self.of.fresh(self.now())

    def on_odom(self, m):
        q = m.pose.pose.orientation
        was = self.of.fresh(self.now())
        self.of.update(m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w), self.now())
        if self.mode != 1 or self.g('odom_source') != 'lidar':
            return
        if not was or self.of.p0 is None:      # 처음이거나 끊겼다 다시 들어옴: 지금 자세에서 이어 붙임
            self.of.anchor(self.pose)
        self.pose = self.of.pose()

    # ---------------- LiDAR ----------------
    def on_scan(self, msg):
        P = scan_xy(msg, self.g('lidar_x'), self.g('lidar_yaw_offset'), self.g('self_filter_r'), self.g('scan_max_range'))
        if self.mode == 0:
            self.check_trigger(P)
        else:
            F = to_frame(P, self.pose)
            self.remember(F)

    def remember(self, F):
        ok = (np.abs(F[:, 1]) <= self.g('yellow') + self.g('track_margin')) & (F[:, 0] <= self.g('zone_len'))
        self.pl.add_points(F[ok, 0], F[ok, 1])

    def check_trigger(self, P):
        t = self.now()
        if self.lane.good(t, 1.0):
            e0, psi0 = self.lane.e0, self.lane.psi0
            if not self.psi_ok(psi0) or self.lidar_heading():   # 12-03 B / 도균: 카메라 방향으로 시작 방향을 잡지 않음
                e0, psi0 = 0.0, 0.0            # 12-03 (가): 방향을 안 믿으면 옆 위치도 안 믿음 -> 통로는 차 정면, 회피 좌표는 가운데 차선에서 시작
                                               # (18:58·18:59 코너에서 e0 -0.7 m 로 통로가 벽 쪽으로 옮겨져 벽을 상자로 잡음)
        else:
            e0, psi0 = 0.0, 0.0
        x = P[:, 0]; yc = e0 + x * math.tan(psi0)
        hit = (x > self.g('trigger_x_min')) & (x < self.g('trigger_x')) & (np.abs(P[:, 1] - yc) < self.g('corridor_half'))
        self.trig_n = self.trig_n + 1 if hit.sum() >= self.g('trigger_min_pts') else 0
        if self.trig_n < self.g('trigger_scans'):
            return
        # 회피 시작: 차로 기준 좌표를 지금 잡음
        self.pose = [0.0, self.g('entry_lane_d') - e0 * math.cos(psi0), -psi0]
        self.of.p0 = None                          # 회피 좌표계 새로 시작 -> 다음 /odom 에서 anchor
        self.pl.reset(); self.path = None; self.n_soft = self.n_keep = self.n_fix = self.n_psi_rej = 0
        F = to_frame(P, self.pose)
        self.remember(F)
        self.mode = 1
        self.get_logger().info(f"계획 방식: {'3D sl3 (방향 격자)' if self.impl() == 'sl3' else '2D ' + self.impl()}, 위치: {'LiDAR odom' if self.use_odom() else ('엔코더 (LiDAR odom 끊김)' if self.g('odom_source') == 'lidar' else '엔코더')}")
        self.get_logger().info(f"회피 시작: 앞 점 {int(hit.sum())}개, 최근 x {float(x[hit].min()):.2f} m, "
                               f"d {self.pose[1]:+.2f} 방향 {math.degrees(self.pose[2]):+.1f}°, 차선 {'봄' if self.lane.good(t, 1.0) else '못 봄'}")
        self.replan()

    # ---------------- 계획 ----------------
    def replan(self):
        if self.mode != 1:
            return
        s, d, th = self.pose
        self.goal = self.pl.goal_s(0.0)
        vmax = float(self.g('v_avoid'))
        t0 = time.perf_counter()
        st = (s, d, math.tan(th))
        if self.g('planner_compare'):
            self.compare(st, vmax)
            t0 = time.perf_counter()
        impl = self.impl()
        newp = self.pl.plan(st, self.goal, vmax, self.path, impl=impl)
        if newp is None and self.g('fallback') == 'proceed':
            self.n_soft += 1
            newp = self.pl.plan(st, self.goal, vmax, self.path, soft=True, impl=impl)
            if newp is None and self.path is not None:
                self.n_keep += 1; newp = self.path
            if newp is None:      # 처음부터 길이 없음: 지금 옆 위치 그대로 앞으로
                newp = self.pl.dense([s, self.goal], [d, d], self.goal)
        self.plan_ms = (time.perf_counter() - t0) * 1e3
        if self.pl.last_error:
            self.get_logger().warn(self.pl.last_error, throttle_duration_sec=1.0); self.pl.last_error = ''
        if newp is None:
            self.get_logger().warn('길 없음 (fallback stop): 속도 0', throttle_duration_sec=1.0)
        self.path = newp
        self.publish_path()

    def impl(self):
        """이번 계획 방식: use_heading(주행 중 ros2 param set 으로 바꿀 수 있음)이 켜져 있으면 sl3, 아니면 planner_impl"""
        return 'sl3' if self.g('use_heading') else self.g('planner_impl')

    def compare(self, st, vmax):
        """같은 입력으로 python·numba 판 비교: [python ms, numba ms, 경로 차이 최대 m, 길 있음/없음 불일치(0/1)]"""
        out = {}
        other = 'sl3' if self.g('use_heading') else 'numba'
        for impl in ('python', other):
            t0 = time.perf_counter()
            out[impl] = (self.pl.plan(st, self.goal, float(self.g('v_avoid')), self.path, impl=impl), (time.perf_counter() - t0) * 1e3)
        (a, ta), (b, tb) = out['python'], out[other]
        mis = float((a is None) != (b is None))
        diff = 0.0 if (a is None or b is None) else float(np.max(np.abs(np.interp(a[0], b[0], b[1]) - a[1])))
        self.cmp.append((ta, tb, diff, mis))
        self.pub_cmp.publish(Float32MultiArray(data=[ta, tb, diff, mis]))

    def control(self):
        if self.mode != 1:
            self.publish_state()
            return
        s, d, th = self.pose
        t = self.now()
        if s > self.g('max_avoid_len'):
            self.finish(f'최대 길이 {self.g("max_avoid_len")} m 넘음')
            return
        if s > self.goal - self.g('end_margin') and abs(d - self.g('goal_d')) < self.g('done_d'):
            self.finish('복귀 완료')
            return
        if self.path is None:
            d_cmd, v = self.steer, 0.0
        else:
            v_ref = self.pl.speed_at(self.path, s, float(self.g('v_avoid')))
            d_cmd = self.pl.pursuit(self.path, self.pose, v_ref, self.g('Ld0'), self.g('kv'), self.g('Ld_min'))
            v = v_ref
        if not self.g('enable') or t - self.t_enc > self.g('enc_timeout_s'):
            v = 0.0
        self.steer, self.v_out = d_cmd, v
        self.pub_d.publish(Float32(data=float(d_cmd)))
        self.pub_v.publish(Float32(data=float(v)))
        self.publish_state()

    def finish(self, why):
        s, d, th = self.pose
        self.get_logger().info(f"회피 끝 ({why}): s {s:.2f} d {d:+.2f} goal {self.goal:.2f}, 벌점경로 {self.n_soft}회, "
                               f"직전유지 {self.n_keep}회, 차선보정 {self.n_fix}회(방향 막이 {self.n_psi_rej}회) -> 차선 추종")
        if self.cmp:
            c = np.array(self.cmp)
            self.get_logger().info(f"비교 {len(c)}회: python 중앙 {np.median(c[:,0]):.1f} / 최대 {c[:,0].max():.1f} ms, "
                                   f"{self.impl()} 중앙 {np.median(c[:,1]):.1f} / 최대 {c[:,1].max():.1f} ms, "
                                   f"경로 차이 최대 {c[:,2].max()*1000:.2f} mm, 불일치 {int(c[:,3].sum())}회")
            self.cmp = []
        self.mode = 0; self.trig_n = 0
        self.publish_state()

    def publish_state(self):
        s, d, th = self.pose
        self.pub_st.publish(Float32MultiArray(data=[float(x) for x in (
            self.mode, s, d, th, self.goal, self.plan_ms, self.n_soft, self.n_keep, self.steer,
            self.v_out if self.mode == 1 else self.raw_v, self.pl.n_occ(), self.lane.e0, self.lane.psi0, self.n_fix)]))

    def publish_path(self):
        if self.path is None:
            return
        m = Path(); m.header.frame_id = 'avoid'; m.header.stamp = self.get_clock().now().to_msg()
        S, D = self.path
        for i in range(0, len(S), 2):
            p = PoseStamped(); p.header = m.header
            p.pose.position.x, p.pose.position.y = float(S[i]), float(D[i]); p.pose.orientation.w = 1.0
            m.poses.append(p)
        self.pub_path.publish(m)


def main():
    rclpy.init()
    n = AvoidNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            n.pub_v.publish(Float32(data=0.0))
        except Exception:
            pass
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()
