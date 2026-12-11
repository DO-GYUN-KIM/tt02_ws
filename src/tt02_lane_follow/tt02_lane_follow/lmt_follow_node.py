"""새 코너 방식 '선 기억 추적 + 여유 최대 경로 고르기' (LMT) 노드. 12-05 준비, 도균 선택 전에는 차에 안 올림.

알고리즘은 lmt_core.py (클라우드 sim·녹화 재생에서 다섯 검증한 lmt_final.py 와 같은 코드).
입력·출력 형식은 lane_follow_node 와 같다 (그래서 lane_to_drive·drive 는 그대로).

role (파라미터)
  shadow : 그림자. 현재 차 방식(lane_follow_node)이 운전하고, 이 노드는 같은 점으로 계산만 해서
           /lmt/steer_rad, /lmt/debug 로 낸다. 차를 움직이는 토픽은 안 냄. 자기 위치 계산에는 실제로 낸 조향
           (/lane_follow/steer_rad)을 쓴다 (녹화 재생 검증 1 과 같은 방식).
  drive  : 이 노드가 운전. /lane_follow/steer_rad, /lane_follow/speed_mps 로 냄 (lane_follow_node 는 켜지 않음).

입력
  /lane/points  sensor_msgs/PointCloud2  학습 모델 노란 선 점 (x 앞, y 왼쪽, 뒷축 기준 m)
  /encoder/hz   std_msgs/Float32MultiArray  [hz, 마지막 에지 후 s, 누적 카운트] -> 속도 (lane_follow_node 와 같은 계산)
  /lane_follow/steer_rad  (shadow 일 때만) 실제로 낸 조향
출력
  /lmt/debug  Float32MultiArray [steer_rad, mode_code, ms, v_meas, n_pts, L_len, R_len]
  /lmt/steer_rad (shadow) 또는 /lane_follow/steer_rad + /lane_follow/speed_mps (drive)

안전 (drive): enable false 면 속도 0, 엔코더 끊김 0.5 s 면 속도 0, 점 메시지 timeout_s 넘게 없으면 속도 0,
선을 1 s 넘게 못 보면(lost) 속도 0.
"""
import time
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32, Float32MultiArray

from tt02_common.encoder import EncoderSpeed
from tt02_common.ros_vehicle import load_vehicle

MODE_CODE = {"init": 0, "init_ok": 0, "both": 1, "left_only": 2, "right_only": 3, "hold": 4, "lost": 5}


class LmtFollowNode(Node):
    def __init__(self):
        super().__init__("lmt_follow")
        P = self.declare_parameter
        P("role", "shadow")               # shadow | drive
        P("enable", False)                # drive 일 때만 의미: false 면 속도 0
        P("v_set", 0.40)
        P("timeout_s", 0.3); P("enc_timeout_s", 0.5)
        P("tau_cam", 0.10)                # 받은 시각 - tau_cam = 촬영 시각 (lane_follow_node 와 같은 규칙)
        P("t_dead", 0.08); P("t_lag", 0.15)   # 조향 응답 [측정 12-04]: 순수 지연 + 1차 지연
        # 12-05 안쪽 선 끝이 시야 뒤로 밀릴 때 다른 선을 폭만큼 옮겨 이을 최대 길이 [m]. 0 = 끔(12-05 새벽 판과 같음)
        P("gap_fill", 0.0)
        self.veh = V = load_vehicle(self)
        g = lambda n: self.get_parameter(n).value
        self.role = g("role")
        from tt02_lane_follow.lmt_core import LMT
        q = dict(wb=V.wb, d_left=V.max_left, d_right=V.max_right, t_dead=g("t_dead"), t_lag=g("t_lag"),
                 tau_cam=g("tau_cam"), v_set=g("v_set"), gap_fill=g("gap_fill"))
        t0 = time.perf_counter()
        self._warm(LMT, q)                # numba 미리 번역 (첫 장면이 느리지 않게)
        self.get_logger().info(f"LMT 미리 계산 {(time.perf_counter() - t0):.1f} s")
        self.nd = LMT(q)
        self.spd = EncoderSpeed(V.enc_m_per_count, 0.1)
        self.v_meas = 0.0; self.t_enc = None; self.t_last_pts = 0.0
        self.real_cmd = None              # shadow: 실제로 낸 조향
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(PointCloud2, "/lane/points", self.on_points, qos)
        self.create_subscription(Float32MultiArray, "/encoder/hz", self.on_enc, 10)
        self.pub_dbg = self.create_publisher(Float32MultiArray, "/lmt/debug", 10)
        if self.role == "drive":
            self.pub_d = self.create_publisher(Float32, "/lane_follow/steer_rad", 10)
            self.pub_v = self.create_publisher(Float32, "/lane_follow/speed_mps", 10)
            self.create_timer(0.05, self.watchdog)
        else:
            self.pub_d = self.create_publisher(Float32, "/lmt/steer_rad", 10)
            self.pub_v = None
            self.create_subscription(Float32, "/lane_follow/steer_rad", self.on_real_cmd, 10)
        self.get_logger().info(f"lmt_follow 시작: role={self.role}, enable={g('enable')}")

    @staticmethod
    def _warm(LMT, q):
        x = np.linspace(0.35, 1.2, 40)
        P = np.r_[np.c_[x, np.full(40, 0.26)], np.c_[x, np.full(40, -0.26)]]
        w = LMT(q)
        for k in range(4):
            w.step(P, 0.05 * k - 0.076, 0.05 * k, 0.0)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_enc(self, m):
        if len(m.data) >= 3:
            self.t_enc = self.now()
            self.v_meas = self.spd.update(float(m.data[2]), self.now())

    def on_real_cmd(self, m):
        self.real_cmd = float(m.data)

    def on_points(self, msg):
        t_now = self.now()
        t_img = t_now - float(self.get_parameter("tau_cam").value)
        pts = np.array([[p[0], p[1]] for p in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True)],
                       dtype=float).reshape(-1, 2)
        enc_ok = self.t_enc is not None and t_now - self.t_enc < float(self.get_parameter("enc_timeout_s").value)
        v_in = self.v_meas if enc_ok else 0.0
        t0 = time.perf_counter()
        d, v, info = self.nd.step(pts, t_img, t_now, v_in, float(self.get_parameter("v_set").value))
        ms = (time.perf_counter() - t0) * 1e3
        if self.role != "drive" and self.real_cmd is not None and self.nd.cmd_t:
            self.nd.cmd_d[-1] = self.real_cmd     # 자기 위치는 실제로 낸 조향으로 (그림자)
            self.nd.last = d
        mode = info.get("mode", "")
        if self.role == "drive":
            if not enc_ok:
                self.get_logger().warn("/encoder/hz 가 안 들어옴: 속도 0", throttle_duration_sec=2.0)
                v = 0.0
            if not self.get_parameter("enable").value or mode == "lost":
                v = 0.0
            self.pub_v.publish(Float32(data=float(v)))
        self.pub_d.publish(Float32(data=float(d)))
        L = self.nd.L; R = self.nd.R
        ln = lambda X: 0.0 if X is None else float(np.hypot(*np.diff(X.C, axis=0).T).sum())
        self.pub_dbg.publish(Float32MultiArray(data=[float(d), float(MODE_CODE.get(mode, -1)), float(ms), float(self.v_meas),
                                                     float(len(pts)), ln(L), ln(R)]))
        self.t_last_pts = t_now

    def watchdog(self):
        if self.pub_v is not None and self.now() - self.t_last_pts > float(self.get_parameter("timeout_s").value):
            self.pub_v.publish(Float32(data=0.0))


def main():
    rclpy.init()
    n = LmtFollowNode()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException):   # Ctrl-C / launch 종료 (12-06: Jazzy 는 후자로 끝남)
        pass
    finally:
        if n.pub_v is not None and rclpy.ok():                 # 아직 살아 있으면 마지막으로 속도 0
            try:
                n.pub_v.publish(Float32(data=0.0))
            except Exception:
                pass
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
