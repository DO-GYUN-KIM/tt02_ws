# 학습 모델 추론 노드(측정용). 카메라 영상 -> CPU 전처리(640 레터박스, 정규화) -> TensorRT(GPU) -> CPU 후처리.
# 엔진이 대리(trt_proxy_build.py)든 진짜(trtexec로 만든 YOLO11n)든 같은 방식으로 돈다. 출력은 /<name>/ms 에 처리 시간만 냄.
# 사용: python3 trt_node.py <name> <engine> [seg|det] [every_n=1]
import sys, time, ctypes, numpy as np, cv2, tensorrt as trt, rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

cud = ctypes.CDLL('libcudart.so')
def ck(r):
    if r != 0: raise RuntimeError(f'cuda err {r}')
def dmalloc(n):
    p = ctypes.c_void_p(); ck(cud.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n))); return p.value

class TrtNode(Node):
    def __init__(self, name, path, kind, every):
        super().__init__(name)
        self.kind, self.every, self.k = kind, every, 0
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = rt.deserialize_cuda_engine(open(path, 'rb').read())
        self.ctx = self.eng.create_execution_context()
        self.io = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            shp = tuple(self.ctx.get_tensor_shape(n)); dt = trt.nptype(self.eng.get_tensor_dtype(n))
            host = np.zeros(shp, dt); dev = dmalloc(host.nbytes)
            self.ctx.set_tensor_address(n, dev)
            self.io[n] = (host, dev, self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        st = ctypes.c_void_p(); ck(cud.cudaStreamCreate(ctypes.byref(st))); self.stream = st.value
        self.inp = [n for n, v in self.io.items() if v[2]][0]
        self.isz = self.io[self.inp][0].shape[2:]
        self.pub = self.create_publisher(Float32MultiArray, f'/{name}/ms', 10)
        self.create_subscription(Image, '/camera/image_raw', self.on_img, qos_profile_sensor_data)
        self.get_logger().info(f'{name} up: {path} in {self.isz}, io {[ (n, v[0].shape) for n, v in self.io.items()]}')

    def on_img(self, msg):
        self.k += 1
        if self.k % self.every: return
        t0 = time.perf_counter()
        lat_in = (self.get_clock().now().nanoseconds - (msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec)) * 1e-6
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        H, W = self.isz; s = min(H / msg.height, W / msg.width)
        r = cv2.resize(img, (int(msg.width * s), int(msg.height * s)))
        pad = np.full((H, W, 3), 114, np.uint8); pad[:r.shape[0], :r.shape[1]] = r
        host = self.io[self.inp][0]
        host[0] = (pad.transpose(2, 0, 1).astype(np.float32) / 255.0).astype(host.dtype)
        t1 = time.perf_counter()
        ck(cud.cudaMemcpyAsync(ctypes.c_void_p(self.io[self.inp][1]), host.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(host.nbytes), 1, ctypes.c_void_p(self.stream)))
        self.ctx.execute_async_v3(self.stream)
        for n, (h, d, isin) in self.io.items():
            if not isin:
                ck(cud.cudaMemcpyAsync(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(d), ctypes.c_size_t(h.nbytes), 2, ctypes.c_void_p(self.stream)))
        ck(cud.cudaStreamSynchronize(ctypes.c_void_p(self.stream)))
        t2 = time.perf_counter()
        outs = [v[0] for n, v in self.io.items() if not v[2]]
        o0 = outs[0][0].astype(np.float32)                     # (4+nc[+32], 8400)
        nc = o0.shape[0] - 4 - (32 if len(outs) > 1 else 0)
        sc = o0[4:4 + nc].max(0); keep = np.where(sc > 0.25)[0]
        keep = keep[np.argsort(-sc[keep])[:300]]                 # 신뢰도 0.25 넘는 후보 최대 300개 (YOLO 기본 후처리와 비슷)
        idx = np.zeros(0, int)
        if len(keep):
            bx = o0[:4, keep].T.astype(np.float64); boxes = np.c_[bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 2], bx[:, 3]]
            idx = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), sc[keep].astype(np.float64).tolist(), 0.25, 0.5), int).reshape(-1)[:20]
        self.ndet = len(idx)
        if len(outs) > 1:                                      # 마스크: 계수(32) x proto(32x160x160) -> 시그모이드 -> 원본 크기
            coef = o0[4 + nc:, keep[idx]].T
            m = 1 / (1 + np.exp(-(coef @ outs[1][0].astype(np.float32).reshape(32, -1))))
            m = m.reshape(-1, 160, 160)
            if len(m): cv2.resize((m.max(0) > 0.5).astype(np.uint8), (msg.width, msg.height), interpolation=cv2.INTER_NEAREST)
        t3 = time.perf_counter()
        self.pub.publish(Float32MultiArray(data=[(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t3 - t0) * 1e3 + lat_in, float(self.ndet)]))

def main():
    a = sys.argv[1:]
    rclpy.init(); n = TrtNode(a[0], a[1], a[2] if len(a) > 2 else 'seg', int(a[3]) if len(a) > 3 else 1)
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
