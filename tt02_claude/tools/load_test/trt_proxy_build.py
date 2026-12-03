# 학습 모델 대리(흉내) TensorRT 엔진 만들기. 진짜 YOLO 가중치가 Jetson에 없어서(11-30 확인)
# YOLO11n 크기(연산량 GFLOPs, 입력 640x640, 출력 모양)를 맞춘 무작위 가중치 conv 망을 FP16으로 만든다.
# 정확도는 의미 없음. 부하(GPU 시간, 메모리)만 흉내 낸다.
# 사용: python3 trt_proxy_build.py seg out.engine   (YOLO11n-seg: 약 10.4 GFLOPs, nc=2, 마스크 proto 32x160x160)
#       python3 trt_proxy_build.py det out.engine   (YOLO11n: 약 6.5 GFLOPs, nc=4)
import sys, numpy as np, tensorrt as trt

kind, out = sys.argv[1], sys.argv[2]
NC = 2 if kind == 'seg' else 4
TARGET = 10.4e9 if kind == 'seg' else 6.5e9
L = trt.Logger(trt.Logger.WARNING)
b = trt.Builder(L)
net = b.create_network(0)
rng = np.random.default_rng(0)
W = []   # 가중치 배열을 빌드 끝날 때까지 살려 둠
flops = [0.0]

def conv(x, cout, k=3, s=1, act=True):
    cin, h, w = x.shape[1], x.shape[2], x.shape[3]
    wt = (rng.standard_normal((cout, cin, k, k)) * (1.0 / np.sqrt(cin * k * k))).astype(np.float32)
    bs = np.zeros(cout, np.float32); W.extend([wt, bs])
    c = net.add_convolution_nd(x, cout, (k, k), trt.Weights(wt), trt.Weights(bs))
    c.stride_nd = (s, s); c.padding_nd = (k // 2, k // 2)
    y = c.get_output(0)
    flops[0] += 2 * k * k * cin * cout * (h // s) * (w // s)
    if act:   # SiLU = x*sigmoid(x)
        sg = net.add_activation(y, trt.ActivationType.SIGMOID).get_output(0)
        y = net.add_elementwise(y, sg, trt.ElementWiseOperation.PROD).get_output(0)
    return y

x = net.add_input('images', trt.float32, (1, 3, 640, 640))
c1 = conv(x, 16, s=2)          # 320
c2 = conv(c1, 32, s=2)         # 160
c3 = conv(c2, 64, s=2)         # 80
c4 = conv(c3, 128, s=2)        # 40
c5 = conv(c4, 256, s=2)        # 20
base = [c3, c4, c5]
proto = conv(c2, 32) if kind == 'seg' else None
heads_cost = 0
# 목표 연산량이 될 때까지 각 단계에 3x3 conv를 돌아가며 붙인다
feats = [c3, c4, c5]
extra_cost = [2 * 9 * 64 * 64 * 80 * 80, 2 * 9 * 128 * 128 * 40 * 40, 2 * 9 * 256 * 256 * 20 * 20]
head_est = sum(2 * 9 * f.shape[1] * 64 * f.shape[2] * f.shape[3] for f in feats) + (2 * 9 * 32 * 32 * 160 * 160 if kind == 'seg' else 0)
i = 0
while flops[0] + head_est + extra_cost[i % 3] <= TARGET:
    feats[i % 3] = conv(feats[i % 3], feats[i % 3].shape[1]); i += 1
outs = []
no = 4 + NC + (32 if kind == 'seg' else 0)
for f in feats:
    h = conv(f, 64)
    o = conv(h, no, k=1, act=False)                  # (1, no, H, W)
    sh = net.add_shuffle(o); sh.reshape_dims = (1, no, -1); outs.append(sh.get_output(0))
cat = net.add_concatenation(outs); cat.axis = 2      # (1, no, 8400)
o0 = cat.get_output(0); o0.name = 'output0'; net.mark_output(o0)
if kind == 'seg':
    p = conv(proto, 32, k=1, act=False); p.name = 'output1'; net.mark_output(p)   # (1, 32, 160, 160)
cfg = b.create_builder_config()
cfg.set_flag(trt.BuilderFlag.FP16)
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
eng = b.build_serialized_network(net, cfg)
open(out, 'wb').write(eng)
print(f'{kind}: {flops[0]/1e9:.2f} GFLOPs, extra convs {i}, outputs', [net.get_output(k).shape for k in range(net.num_outputs)])
