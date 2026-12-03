# 기존 엔진(+ CPU 앞뒤 처리, ultralytics와 같은 계산) vs 융합 엔진: 같은 bag 프레임에서 차선 마스크 IoU와 CPU/GPU 시간 비교.
# 사용: python3 compare_seg.py <old.engine> <fused.engine> <bag> [프레임수 300]
import sys, os, time, json, ctypes, numpy as np, cv2, tensorrt as trt
sys.path.insert(0, os.path.expanduser('~/tt02_claude/tools/load_test'))
from cam_proxy import load
cud = ctypes.CDLL('libcudart.so')
def ck(r):
    if r: raise RuntimeError(r)
class Eng:
    def __init__(self, path):
        L = trt.Logger(trt.Logger.WARNING); trt.init_libnvinfer_plugins(L, '')
        self.e = trt.Runtime(L).deserialize_cuda_engine(open(path, 'rb').read()); self.c = self.e.create_execution_context()
        self.io = {}
        for i in range(self.e.num_io_tensors):
            n = self.e.get_tensor_name(i); h = np.zeros(tuple(self.c.get_tensor_shape(n)), trt.nptype(self.e.get_tensor_dtype(n)))
            d = ctypes.c_void_p(); ck(cud.cudaMalloc(ctypes.byref(d), ctypes.c_size_t(h.nbytes))); self.c.set_tensor_address(n, d.value)
            self.io[n] = (h, d.value, self.e.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        s = ctypes.c_void_p(); ck(cud.cudaStreamCreate(ctypes.byref(s))); self.s = s.value
        self.ev = [ctypes.c_void_p(), ctypes.c_void_p()]
        for v in self.ev: ck(cud.cudaEventCreate(ctypes.byref(v)))
    def run(self, outs=None):
        ck(cud.cudaEventRecord(self.ev[0], ctypes.c_void_p(self.s)))
        for n, (h, d, i) in self.io.items():
            if i: ck(cud.cudaMemcpyAsync(ctypes.c_void_p(d), h.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(h.nbytes), 1, ctypes.c_void_p(self.s)))
        self.c.execute_async_v3(self.s)
        for n, (h, d, i) in self.io.items():
            if not i and (outs is None or n in outs):
                ck(cud.cudaMemcpyAsync(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_void_p(d), ctypes.c_size_t(h.nbytes), 2, ctypes.c_void_p(self.s)))
        ck(cud.cudaEventRecord(self.ev[1], ctypes.c_void_p(self.s))); ck(cud.cudaStreamSynchronize(ctypes.c_void_p(self.s)))
        ms = ctypes.c_float(); ck(cud.cudaEventElapsedTime(ctypes.byref(ms), self.ev[0], self.ev[1])); return ms.value

def ref_post(o0, proto, cap=None):
    p = o0[0].T; sc = p[:, 4:7]; conf = sc.max(1); cls = sc.argmax(1); k = np.where(conf > 0.25)[0]
    out = np.zeros((300, 640), np.uint8); dets = []
    if len(k):
        b = p[k, :4]; xyxy = np.c_[b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2]
        keep = np.array(cv2.dnn.NMSBoxesBatched(np.c_[xyxy[:, :2], b[:, 2:]].astype(np.float64).tolist(), conf[k].astype(np.float64).tolist(),
                                                 cls[k].astype(np.int32).tolist(), 0.25, 0.7), int).reshape(-1)
        keep = keep[np.argsort(-conf[k][keep])]
        if cap: keep = keep[:cap]
        sel = k[keep]; dets = list(zip(cls[sel].tolist(), conf[sel].round(3).tolist()))
        lanes = sel[cls[sel] < 2]
        if len(lanes):
            m = 1 / (1 + np.exp(-(p[lanes, 7:] @ proto[0].reshape(32, -1)))).reshape(-1, 160, 160)
            bb = np.c_[p[lanes, :2] - p[lanes, 2:4] / 2, p[lanes, :2] + p[lanes, 2:4] / 2] / 4
            r = np.arange(160, dtype=np.float32)
            crop = (r[None, None, :] >= bb[:, 0, None, None]) & (r[None, None, :] < bb[:, 2, None, None]) & \
                   (r[None, :, None] >= bb[:, 1, None, None]) & (r[None, :, None] < bb[:, 3, None, None])
            m = (m * crop).astype(np.float32)
            up = np.stack([cv2.resize(x, (640, 640), interpolation=cv2.INTER_LINEAR) for x in m])
            out = (up[:, 260:560].max(0) > 0.5).astype(np.uint8)
    return out, dets

def main(old, new, bag, n=300):
    F, _ = load(bag, n)
    A, B = Eng(old), Eng(new)
    res = []; T = {'old_pre': [], 'old_gpu': [], 'old_post': [], 'old_wall': [], 'new_cpu': [], 'new_gpu': [], 'new_wall': []}
    for it, f in enumerate(F):
        t0 = time.perf_counter()
        pad = np.full((640, 640, 3), 114, np.uint8); pad[80:560] = f
        A.io['images'][0][0] = pad.transpose(2, 0, 1).astype(np.float32) / 255.0
        t1 = time.perf_counter(); g = A.run(); t2 = time.perf_counter()
        ref, dref = ref_post(A.io['output0'][0], A.io['output1'][0]); t3 = time.perf_counter()
        ref32, _ = ref_post(A.io['output0'][0], A.io['output1'][0], cap=32)
        u0 = time.perf_counter()
        B.io['image'][0][0] = f
        u1 = time.perf_counter(); g2 = B.run(); u2 = time.perf_counter()
        new = B.io['lane_mask'][0][0].copy(); u3 = time.perf_counter()
        if it >= 5:
            T['old_pre'].append((t1 - t0) * 1e3); T['old_gpu'].append(g); T['old_post'].append((t3 - t2) * 1e3); T['old_wall'].append((t3 - t0) * 1e3)
            T['new_cpu'].append(((u1 - u0) + (u3 - u2)) * 1e3 + max(0.0, (u2 - u1) * 1e3 - g2)); T['new_gpu'].append(g2); T['new_wall'].append((u3 - u0) * 1e3)
        def iou(a, b):
            un = np.logical_or(a, b).sum(); return 1.0 if un == 0 else np.logical_and(a, b).sum() / un
        nd = int(B.io['num_dets'][0][0, 0])
        res.append(dict(iou=iou(ref, new), iou32=iou(ref32, new), px_ref=int(ref.sum()), px_new=int(new.sum()), n_ref=len(dref), n_new=nd,
                        cls_ref=sorted(c for c, _ in dref), cls_new=sorted(B.io['det_classes'][0][0, :nd].tolist())))
        if it == 40:
            cv2.imwrite('/tmp/claude-2002/-home-KNU-tt02-ws--claude-worktrees-exciting-herschel-424001/8a2523cc-4c1d-4316-b48c-3018dac9a790/scratchpad/cmp40.png',
                        np.vstack([cv2.cvtColor(f, cv2.COLOR_RGB2BGR)[180:], np.dstack([ref * 255, new * 255, np.zeros_like(new)])]))
    io = np.array([r['iou'] for r in res]); io32 = np.array([r['iou32'] for r in res])
    print(json.dumps(dict(frames=len(res), iou_mean=round(float(io.mean()), 4), iou_min=round(float(io.min()), 4), iou_p5=round(float(np.percentile(io, 5)), 4),
                          iou32_mean=round(float(io32.mean()), 4), iou32_min=round(float(io32.min()), 4),
                          frames_iou_lt_0_95=int((io < 0.95).sum()), mask_px_ref_mean=float(np.mean([r['px_ref'] for r in res])),
                          mask_px_new_mean=float(np.mean([r['px_new'] for r in res])), dets_ref_max=max(r['n_ref'] for r in res), dets_new_max=max(r['n_new'] for r in res),
                          class_match_frames=sum(r['cls_ref'] == r['cls_new'] for r in res)), ensure_ascii=False))
    for k, v in T.items(): print(f'{k}: median {np.median(v):.2f} p95 {np.percentile(v, 95):.2f} ms')
    worst = np.argsort(io)[:3]; print('worst', [(int(i), res[i]['iou'], res[i]['px_ref'], res[i]['px_new'], res[i]['cls_ref'], res[i]['cls_new']) for i in worst])
if __name__ == '__main__': main(*sys.argv[1:4], *(int(a) for a in sys.argv[4:]))
