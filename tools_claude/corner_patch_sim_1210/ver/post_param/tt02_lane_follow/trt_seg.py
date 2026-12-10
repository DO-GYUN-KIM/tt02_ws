"""학습 차선 세그(YOLO11n-seg TensorRT engine) -> 차선 픽셀 좌표. ultralytics 없이 ctypes+tensorrt로 돈다.
엔진 실행 방식은 ~/tt02_claude/tools/load_test/trt_node.py(11-30 부하 측정)와 같다.
CPU를 아끼려고 (11-30 부하 측정: 앞뒤 처리 32 ms, 1.35코어)
  - 전처리는 cv2.dnn.blobFromImage 한 번 (리사이즈·정규화·CHW를 C++에서)
  - 마스크는 고른 클래스만, ROI 행(roi_row) 아래만, proto(160x160) 해상도에서 계산. 시그모이드 대신 logit>0 (=0.5)
  - 원본 크기 마스크를 만들지 않고 픽셀 좌표만 돌려줌 (왜곡 보정은 점에만, 노드에서)
"""
import ctypes
import numpy as np
import cv2
import tensorrt as trt

_cud = None


def _ck(r):
    if r != 0:
        raise RuntimeError(f"cuda err {r}")


class TrtSeg:
    def __init__(self, path, names=("lane_yellow", "lane_white_dashed", "stop_line")):   # lane_seg_v4.onnx 메타데이터 순서
        global _cud
        _cud = _cud or ctypes.CDLL("libcudart.so")
        self.names = list(names)
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(path, "rb") as f:
            self.eng = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.eng.create_execution_context()
        self.io = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            host = np.zeros(tuple(self.ctx.get_tensor_shape(n)), trt.nptype(self.eng.get_tensor_dtype(n)))
            p = ctypes.c_void_p(); _ck(_cud.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(host.nbytes)))
            self.ctx.set_tensor_address(n, p.value)
            self.io[n] = (host, p.value, self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        st = ctypes.c_void_p(); _ck(_cud.cudaStreamCreate(ctypes.byref(st))); self.stream = st.value
        self.inp = [n for n, v in self.io.items() if v[2]][0]
        self.outs = sorted([n for n, v in self.io.items() if not v[2]], key=lambda n: self.io[n][0].ndim)  # (1,C,N), (1,32,mh,mw)
        self.isz = self.io[self.inp][0].shape[2:]
        nc = self.io[self.outs[0]][0].shape[1] - 4 - 32
        if nc != len(self.names):
            raise ValueError(f"엔진 클래스 수 {nc} != names {self.names}")

    def infer(self, rgb, classes, roi_row=0, conf=0.3, iou=0.5, up=2):
        """rgb: HxWx3 uint8 RGB(원본, 왜곡 보정 전). 반환: (u, v) 원본 픽셀 좌표 배열(float), 클래스별 검출 수.
        up: proto 해상도의 몇 배로 키워서 픽셀을 뽑을지 (2 = 입력 640 기준 2 px 간격)"""
        h0, w0 = rgb.shape[:2]; H, W = self.isz
        s = min(H / h0, W / w0); nw, nh = int(round(w0 * s)), int(round(h0 * s))
        px, py = (W - nw) // 2, (H - nh) // 2                     # ultralytics 레터박스: 가운데, 114 회색
        img = rgb if (nw, nh) == (w0, h0) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, py, H - nh - py, px, W - nw - px, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        host = self.io[self.inp][0]
        host[...] = cv2.dnn.blobFromImage(img, 1 / 255.0).astype(host.dtype, copy=False)
        _ck(_cud.cudaMemcpyAsync(ctypes.c_void_p(self.io[self.inp][1]), host.ctypes.data_as(ctypes.c_void_p),
                                 ctypes.c_size_t(host.nbytes), 1, ctypes.c_void_p(self.stream)))
        self.ctx.execute_async_v3(self.stream)
        for n in self.outs:
            h, d, _ = self.io[n]
            _ck(_cud.cudaMemcpyAsync(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(d), ctypes.c_size_t(h.nbytes),
                                     2, ctypes.c_void_p(self.stream)))
        _ck(_cud.cudaStreamSynchronize(ctypes.c_void_p(self.stream)))
        o0 = self.io[self.outs[0]][0][0]; proto = self.io[self.outs[1]][0][0]
        nc = len(self.names); count = {c: 0 for c in classes}; none = (np.zeros(0), np.zeros(0))
        sc_all = o0[4:4 + nc]
        cls = sc_all.argmax(0); sc = sc_all.max(0)
        want = [self.names.index(c) for c in classes if c in self.names]
        keep = np.where((sc > conf) & np.isin(cls, want))[0]
        if not len(keep):
            return none, count
        keep = keep[np.argsort(-sc[keep])[:100]]
        bx = o0[:4, keep].T.astype(np.float64)
        xyxy = np.c_[bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2]
        off = cls[keep][:, None] * 4096.0                           # 클래스별 NMS (ultralytics 기본)
        b = xyxy + off
        idx = np.array(cv2.dnn.NMSBoxes(np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist(),
                                        sc[keep].astype(np.float64).tolist(), conf, iou), int).reshape(-1)[:20]
        if not len(idx):
            return none, count
        mh, mw = proto.shape[1:]; r = mw / W                        # 입력 640 -> proto 160
        # proto에서 쓸 행: ROI 아래 + 레터박스 안쪽만
        r0 = int(max(py + roi_row * s, py) * r); r1 = int(np.ceil((py + nh) * r)); c0 = int(px * r); c1 = int(np.ceil((px + nw) * r))
        pr = proto[:, r0:r1, c0:c1].astype(np.float32)
        ph, pw = pr.shape[1:]
        # cv2.gemm: numpy @ 는 OpenBLAS 스레드가 코어를 다 잡아 lane_follow를 굶김 (11-30 dry run: 13 -> 6 Hz)
        lg = cv2.gemm(np.ascontiguousarray(o0[4 + nc:, keep[idx]].T, np.float32), np.ascontiguousarray(pr.reshape(32, -1)),
                      1.0, None, 0.0).reshape(-1, ph, pw)
        bb = xyxy[idx] * r - np.array([c0, r0, c0, r0])            # 상자 (proto ROI 좌표)
        yy = np.arange(ph)[:, None] + 0.5; xx = np.arange(pw)[None, :] + 0.5
        acc = np.full((ph, pw), -1.0, np.float32)
        for j in range(len(idx)):
            inb = (xx >= bb[j, 0]) & (xx <= bb[j, 2]) & (yy >= bb[j, 1]) & (yy <= bb[j, 3])   # ultralytics crop_mask
            acc = np.maximum(acc, np.where(inb, lg[j], -1.0))
            count[self.names[cls[keep[idx[j]]]]] += 1
        if up > 1:
            acc = cv2.resize(acc, (pw * up, ph * up), interpolation=cv2.INTER_LINEAR)
        v, u = np.nonzero(acc > 0)
        # proto ROI 좌표 -> 입력 640 좌표 -> 원본 픽셀
        uin = (u + 0.5) / up + c0; vin = (v + 0.5) / up + r0
        U = (uin / r - px) / s; V = (vin / r - py) / s
        ok = (V >= roi_row) & (U >= 0) & (U < w0) & (V < h0)
        return (U[ok], V[ok]), count



class TrtSegFused:
    """앞뒤 처리를 엔진 안에 넣은 새 엔진 (부하 측정 스레드 11-30, lane_seg_v4_fused_fp16.engine).
    입력 image (1,480,640,3) uint8 RGB / 출력 lane_mask (1,300,640) uint8 0/1 = 원본 180~479행,
    lane_yellow+lane_white_dashed 합친 한 장 (stop_line은 det_*에만). 클래스·ROI는 엔진에 고정이라 인자는 무시."""
    def __init__(self, path, names=None):
        global _cud
        _cud = _cud or ctypes.CDLL("libcudart.so")
        lg = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(lg, "")                    # 엔진 안 EfficientNMS_TRT 플러그인
        rt = trt.Runtime(lg)
        with open(path, "rb") as f:
            self.eng = rt.deserialize_cuda_engine(f.read())
        if self.eng is None:
            raise RuntimeError(f"엔진을 못 읽음: {path}")
        self.ctx = self.eng.create_execution_context()
        self.io = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            host = np.zeros(tuple(self.ctx.get_tensor_shape(n)), trt.nptype(self.eng.get_tensor_dtype(n)))
            p = ctypes.c_void_p(); _ck(_cud.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(host.nbytes)))
            self.ctx.set_tensor_address(n, p.value)
            self.io[n] = (host, p.value)
        st = ctypes.c_void_p(); _ck(_cud.cudaStreamCreate(ctypes.byref(st))); self.stream = st.value
        mh, mw = self.io["lane_mask"][0].shape[1:]
        self.st = 640 // mw                                    # 12-03: line fused 1 / area fused up2 2 (mask 1px = 원본 2px)
        self.roi0 = 480 - mh * self.st                         # 둘 다 180
        self.want_dets = False   # 12-01: true면 검출 상자도 받음 (흰 가로선 = stop_line, 주차 시험). 기본 false = 11-30과 같음

    def infer(self, rgb, classes=None, roi_row=None, conf=None, iou=None, up=None):
        a = np.ascontiguousarray(rgb, np.uint8)
        _, d = self.io["image"]
        _ck(_cud.cudaMemcpyAsync(ctypes.c_void_p(d), a.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes),
                                 1, ctypes.c_void_p(self.stream)))
        self.ctx.execute_async_v3(self.stream)
        for n in ("lane_mask", "num_dets") + (("det_boxes", "det_scores", "det_classes") if self.want_dets else ()):
            h, d = self.io[n]
            _ck(_cud.cudaMemcpyAsync(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(d), ctypes.c_size_t(h.nbytes),
                                     2, ctypes.c_void_p(self.stream)))
        _ck(_cud.cudaStreamSynchronize(ctypes.c_void_p(self.stream)))
        v, u = np.nonzero(self.io["lane_mask"][0][0])
        info = {"dets": int(self.io["num_dets"][0].reshape(-1)[0])}
        if self.want_dets:   # 원본 픽셀 좌표 상자 (x1, y1, x2, y2), 점수, 클래스 번호 (0 노랑 / 1 흰 점선 / 2 stop_line)
            nd = info["dets"]
            info["boxes"] = self.io["det_boxes"][0].reshape(-1, 4)[:nd].astype(float)
            info["scores"] = self.io["det_scores"][0].reshape(-1)[:nd].astype(float)
            info["classes"] = self.io["det_classes"][0].reshape(-1)[:nd].astype(int)
        st = self.st                                           # st 1 = 11-30 그대로 / 2 = TrtSeg(up=2) 점 (2u+1, 2v+181)과 같음
        return ((u * st + st // 2).astype(float), (v * st + st // 2 + self.roi0).astype(float)), info
