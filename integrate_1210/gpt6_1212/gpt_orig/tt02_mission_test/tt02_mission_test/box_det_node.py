"""YOLO 검출 노드 (12-08): 카메라 압축 영상 -> det_v8c TensorRT -> 검출 상자를 차 기준 바닥 좌표로 /det/boxes.

회피 시작 조건(trigger_core.py, trigger_mode yolo)이 씀. 나중에 표지판·콘 미션도 같은 출력을 쓰도록 모든 클래스를 냄.
출력 /det/boxes  std_msgs/Float32MultiArray
  [t_img, n, (cls, conf, X, Y, u1, v1, u2, v2) x n]
  t_img = 받은 시각 - tau_cam (usb_cam header stamp 가 0.7~0.95 s 어긋나서 받은 시각을 씀, lane_follow 와 같은 방식)
  X, Y = 상자 아래 가운데 픽셀의 바닥 투영 (뒷축 기준, x 앞, y 왼쪽) [m]. 상자 아래 끝 = 바닥에 닿은 앞면이라고 보고 투영.
         12-07 녹화 LiDAR 대비 약 +0.16~+0.34 m 멀게 나옴 (거리 클수록 큼). 시작 판단용이고 위치는 LiDAR 로 잡으므로 그대로 씀.
/det/hz  [처리 Hz, 장당 ms (전처리, 엔진, 후처리, 합), 검출 수]  -- 부하 확인용

CPU 아끼기 (11-30 부하 측정: 학습 모델 노드 앞뒤 처리가 CPU 를 가장 많이 씀)
  - det_hz 로 처리 횟수 제한 (기본 15 Hz; 카메라 30 Hz 중 절반). 12-07 재생에서 30/15/10 Hz 결과 같음.
  - 전처리 cv2.dnn.blobFromImage 한 번, 후처리 numpy + cv2.dnn.NMSBoxes, 최대 max_det 개.
엔진: det_v8c.onnx (출력 1x17x8400 = 4 + 13 클래스) 를 Jetson 에서 trtexec 로 만든 .engine. 클래스 이름 순서는 class_names.
"""
import time
import ctypes
import numpy as np
import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, CameraInfo
from std_msgs.msg import Float32MultiArray

from tt02_common.ros_vehicle import load_vehicle

NAMES_V8C = ['slow_down', 'no_speed_limit', 'parking', 'fork_a', 'fork_b', 'light_stop', 'light_go', 'road_slow',
             'road_crosswalk', 'road_a', 'road_b', 'box', 'cone']


def ground_xy(K, veh, u, v):
    """왜곡 보정된 픽셀 -> 바닥 (tt02_lane_follow.park_vision.ground_xy 와 같은 식; 그쪽을 import 하면 cv2/scipy 무거운 모듈까지 따라와 여기 둠)"""
    import math
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p = math.radians(veh.cam_pitch_deg); yaw = math.radians(veh.cam_yaw_deg)
    xo = (u - cx) / fx; yo = (v - cy) / fy
    fwd = math.cos(p) - yo * math.sin(p); down = math.sin(p) + yo * math.cos(p)
    t = np.where(down > 1e-3, veh.cam_h / np.maximum(down, 1e-3), np.nan)
    Xc, Yc = t * fwd, -xo * t
    cs, sn = math.cos(yaw), math.sin(yaw)
    return veh.cam_x + Xc * cs - Yc * sn, veh.cam_y + Xc * sn + Yc * cs


def postprocess(o0, nc, conf, iou, max_det, scale, padx, pady):
    """YOLO 원 출력 (4+nc, 8400) -> (N, 6) [cls, conf, x1, y1, x2, y2] 원본 픽셀. 클래스별 NMS (ultralytics 기본과 같음)"""
    sc_all = o0[4:4 + nc]
    cls = sc_all.argmax(0); sc = sc_all[cls, np.arange(sc_all.shape[1])]
    keep = np.where(sc > conf)[0]
    if not len(keep):
        return np.zeros((0, 6))
    keep = keep[np.argsort(-sc[keep])[:300]]
    bx = o0[:4, keep].T.astype(np.float64)
    xyxy = np.c_[bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2]
    b = xyxy + cls[keep][:, None] * 4096.0
    idx = np.array(cv2.dnn.NMSBoxes(np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist(), sc[keep].astype(np.float64).tolist(),
                                    conf, iou), int).reshape(-1)[:max_det]
    if not len(idx):
        return np.zeros((0, 6))
    xy = (xyxy[idx] - [padx, pady, padx, pady]) / scale
    return np.c_[cls[keep[idx]], sc[keep[idx]], xy]


def merge_speed_signs(boxes, names, min_iou):
    """서행·해제 한 쌍만 교차 억제한다. 동일 점수는 입력 순서를 따른다."""
    if len(boxes) < 2 or 'slow_down' not in names or 'no_speed_limit' not in names:
        return boxes
    a, b = names.index('slow_down'), names.index('no_speed_limit')
    ids = np.flatnonzero((boxes[:, 0] == a) | (boxes[:, 0] == b))
    if len(ids) < 2:
        return boxes
    keep = np.ones(len(boxes), dtype=bool)
    chosen = []
    for i in ids[np.argsort(-boxes[ids, 1], kind='stable')]:
        x, y, r, s = boxes[i, 2:6]
        for j in chosen:
            if boxes[i, 0] == boxes[j, 0]:
                continue
            u, v, w, h = boxes[j, 2:6]
            inter = max(0., min(r, w) - max(x, u)) * max(0., min(s, h) - max(y, v))
            union = (r - x) * (s - y) + (w - u) * (h - v) - inter
            if inter > 0 and union > 0 and inter >= min_iou * union:
                keep[i] = False
                break
        if keep[i]:
            chosen.append(i)
    return boxes[keep]


class TrtDet:
    """plain YOLO11 det 엔진 (입력 1x3x640x640 float, 출력 1x(4+nc)x8400). trt_seg.TrtSeg 와 같은 ctypes 방식"""
    def __init__(self, path):
        import tensorrt as trt
        self.cud = ctypes.CDLL('libcudart.so')
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(path, 'rb') as f:
            self.eng = rt.deserialize_cuda_engine(f.read())
        if self.eng is None:
            raise RuntimeError(f'엔진을 못 읽음: {path}')
        self.ctx = self.eng.create_execution_context(); self.io = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            host = np.zeros(tuple(self.ctx.get_tensor_shape(n)), trt.nptype(self.eng.get_tensor_dtype(n)))
            p = ctypes.c_void_p(); self._ck(self.cud.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(host.nbytes)))
            self.ctx.set_tensor_address(n, p.value)
            self.io[n] = (host, p.value, self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        st = ctypes.c_void_p(); self._ck(self.cud.cudaStreamCreate(ctypes.byref(st))); self.stream = st.value
        self.inp = [n for n, v in self.io.items() if v[2]][0]
        self.out = [n for n, v in self.io.items() if not v[2]][0]
        self.isz = self.io[self.inp][0].shape[2:]
        self.nc = self.io[self.out][0].shape[1] - 4

    @staticmethod
    def _ck(r):
        if r != 0:
            raise RuntimeError(f'cuda err {r}')

    def run(self, blob):
        host, dev, _ = self.io[self.inp]
        host[...] = blob.astype(host.dtype, copy=False)
        c = self.cud; s = ctypes.c_void_p(self.stream)
        self._ck(c.cudaMemcpyAsync(ctypes.c_void_p(dev), host.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(host.nbytes), 1, s))
        self.ctx.execute_async_v3(self.stream)
        h, d, _ = self.io[self.out]
        self._ck(c.cudaMemcpyAsync(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(d), ctypes.c_size_t(h.nbytes), 2, s))
        self._ck(c.cudaStreamSynchronize(s))
        return h[0].astype(np.float32)


def letterbox_blob(bgr, H, W):
    h0, w0 = bgr.shape[:2]; s = min(H / h0, W / w0); nw, nh = int(round(w0 * s)), int(round(h0 * s))
    px, py = (W - nw) // 2, (H - nh) // 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w0, h0) else bgr
    img = cv2.copyMakeBorder(img, py, H - nh - py, px, W - nw - px, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True), s, px, py      # 학습 입력 = RGB


class BoxDetNode(Node):
    def __init__(self):
        super().__init__('box_det')
        P = self.declare_parameter
        P('engine', '/home/KNU/tt02_claude/trt_1208/det_v8c_fp16.engine')
        P('class_names', NAMES_V8C)
        P('det_hz', 15.0)          # 처리 상한 [Hz]
        P('conf', 0.25)            # 내보낼 최소 점수 (시작 조건은 avoid.yaml yolo_conf 로 따로 거름)
        P('iou', 0.5); P('max_det', 50)
        P('merge_speed_signs', True)
        P('speed_sign_iou', float(self.get_parameter('iou').value))
        P('tau_cam', 0.10)         # lane_test.yaml 과 같은 값 [가정]
        P('image_topic', '/camera/image_raw/compressed'); P('info_topic', '/camera/camera_info')
        self.veh = load_vehicle(self)
        self.K = None; self.D = None
        self.det = TrtDet(self.get_parameter('engine').value)
        names = list(self.get_parameter('class_names').value)
        if len(names) != self.det.nc:
            raise ValueError(f'엔진 클래스 수 {self.det.nc} != class_names {len(names)}')
        self.names = names
        self.t_last = -1e9; self.n = 0; self.t_stat = time.time(); self.ms = []
        self.pub = self.create_publisher(Float32MultiArray, '/det/boxes', 10)
        self.pub_hz = self.create_publisher(Float32MultiArray, '/det/hz', 10)
        self.create_subscription(CameraInfo, self.get_parameter('info_topic').value, self.on_info, 10)
        self.create_subscription(CompressedImage, self.get_parameter('image_topic').value, self.on_img, qos_profile_sensor_data)
        self.get_logger().info(f"box_det 시작: {self.get_parameter('engine').value}, 클래스 {self.det.nc}개 (box = {names.index('box') if 'box' in names else '없음'}), "
                               f"{self.get_parameter('det_hz').value} Hz 상한")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_info(self, m):
        if self.K is None:
            K = np.array(m.k, float).reshape(3, 3)
            if K[0, 0] > 0:
                self.K = K; self.D = np.array(m.d, float)

    def on_img(self, msg):
        t_rx = self.now()
        if self.K is None or t_rx - self.t_last < 1.0 / float(self.get_parameter('det_hz').value) - 0.005:
            return
        self.t_last = t_rx
        g = lambda n: self.get_parameter(n).value
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return
        H, W = self.det.isz
        blob, s, px, py = letterbox_blob(bgr, H, W)
        t1 = time.perf_counter()
        o0 = self.det.run(blob)
        t2 = time.perf_counter()
        B = postprocess(o0, self.det.nc, float(g('conf')), float(g('iou')), int(g('max_det')), s, px, py)
        if g('merge_speed_signs'):
            B = merge_speed_signs(B, self.names, float(g('speed_sign_iou')))
        out = [t_rx - float(g('tau_cam')), float(len(B))]
        if len(B):
            uc = (B[:, 2] + B[:, 4]) / 2
            q = cv2.undistortPoints(np.c_[uc, B[:, 5]].astype(np.float32).reshape(-1, 1, 2), self.K, self.D, P=self.K).reshape(-1, 2)
            X, Y = ground_xy(self.K, self.veh, q[:, 0].astype(float), q[:, 1].astype(float))
            X = np.nan_to_num(X, nan=99.0); Y = np.nan_to_num(Y, nan=0.0)
            for i in range(len(B)):
                out += [B[i, 0], B[i, 1], X[i], Y[i], B[i, 2], B[i, 3], B[i, 4], B[i, 5]]
        self.pub.publish(Float32MultiArray(data=[float(v) for v in out]))
        t3 = time.perf_counter()
        self.n += 1; self.ms.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3))
        if time.time() - self.t_stat >= 2.0:
            m = np.median(np.array(self.ms), 0); hz = self.n / (time.time() - self.t_stat)
            self.pub_hz.publish(Float32MultiArray(data=[float(hz), *map(float, m), float(len(B))]))
            self.t_stat = time.time(); self.n = 0; self.ms = []


def main():
    rclpy.init()
    n = BoxDetNode()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
