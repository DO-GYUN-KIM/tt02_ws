# 12-03 area_v2p 융합 엔진: build_seg_fused.py(11-30 lane_seg_v4)와 같은 방식.
# 앞처리(uint8 RGB 640x480 -> /255 -> 위아래 80행 회색 114 = ultralytics 가운데 레터박스) + YOLO 본체(ONNX)
# + 뒤처리(EfficientNMS conf 0.3 IoU 0.5 최대 20 = 차 노드 TrtSeg area 값, 마스크 = sigmoid(계수@proto) -> 상자 자르기
# -> 2배 bilinear(half-pixel) -> 상자들 max -> 0.5 문턱) 을 TensorRT 하나로.
# 출력 area_mask (1,150,320) uint8 0/1 = 원본 2 px 격자(area_edges cell 2), 원본 행 180~479 (ROI 180)
# 사용: python3 build_area_fused.py <area_v2p.onnx> <out.engine>
import sys, numpy as np, tensorrt as trt
K, ROI0, PAD, NC = 20, 180, 80, 1
L = trt.Logger(trt.Logger.WARNING); trt.init_libnvinfer_plugins(L, '')
b = trt.Builder(L); net = b.create_network(0)
p = trt.OnnxParser(net, L)
assert p.parse(open(sys.argv[1], 'rb').read()), [p.get_error(i) for i in range(p.num_errors)]
old_in = net.get_input(0); outs = [net.get_output(i) for i in range(net.num_outputs)]
o0 = [o for o in outs if o.name == 'output0'][0]; proto = [o for o in outs if o.name == 'output1'][0]
for o in outs: net.unmark_output(o)
W = []
def const(a):
    a = np.ascontiguousarray(a); W.append(a); return net.add_constant(a.shape, trt.Weights(a)).get_output(0)
def ew(a, c, op): return net.add_elementwise(a, c, op).get_output(0)
E = trt.ElementWiseOperation
def shuffle(x, shape=None, perm=None):
    s = net.add_shuffle(x)
    if perm is not None: s.first_transpose = perm
    if shape is not None: s.reshape_dims = shape
    return s.get_output(0)
def sl(x, start, shape): return net.add_slice(x, start, shape, [1] * len(shape)).get_output(0)
def cast(x, t): return net.add_cast(x, t).get_output(0)
# ---- 앞처리
img = net.add_input('image', trt.uint8, (1, 480, 640, 3))
x = cast(img, trt.float32)
x = shuffle(x, perm=(0, 3, 1, 2))                                  # (1,3,480,640)
x = ew(x, const(np.full((1, 1, 1, 1), 1 / 255.0, np.float32)), E.PROD)
padc = const(np.full((1, 3, PAD, 640), 114 / 255.0, np.float32))
cat = net.add_concatenation([padc, x, padc]); cat.axis = 2; x = cat.get_output(0)   # (1,3,640,640)
for i in range(net.num_layers):
    ly = net.get_layer(i)
    for j in range(ly.num_inputs):
        if ly.get_input(j) is not None and ly.get_input(j).name == old_in.name: ly.set_input(j, x)
net.remove_tensor(old_in)
# ---- 뒤처리
C = 4 + NC + 32
t = shuffle(o0, perm=(0, 2, 1))                                     # (1,8400,37)
cxcy = sl(t, (0, 0, 0), (1, 8400, 2)); wh = sl(t, (0, 0, 2), (1, 8400, 2))
half = ew(wh, const(np.full((1, 1, 1), 0.5, np.float32)), E.PROD)
c = net.add_concatenation([ew(cxcy, half, E.SUB), ew(cxcy, half, E.SUM)]); c.axis = 2; boxes = c.get_output(0)   # xyxy (1,8400,4)
scores = sl(t, (0, 0, 4), (1, 8400, NC)); coef = sl(t, (0, 0, 4 + NC), (1, 8400, 32))
cr = trt.get_plugin_registry().get_plugin_creator('EfficientNMS_TRT', '1', '')
PF = trt.PluginField; I32, F32 = trt.PluginFieldType.INT32, trt.PluginFieldType.FLOAT32
fc = trt.PluginFieldCollection([PF('background_class', np.array([-1], np.int32), I32), PF('max_output_boxes', np.array([K], np.int32), I32),
    PF('score_threshold', np.array([0.3], np.float32), F32), PF('iou_threshold', np.array([0.5], np.float32), F32),
    PF('score_activation', np.array([0], np.int32), I32), PF('class_agnostic', np.array([0], np.int32), I32), PF('box_coding', np.array([0], np.int32), I32)])
nms = net.add_plugin_v2([boxes, scores], cr.create_plugin('nms', fc))
num, dbox, dsc, dcls = [nms.get_output(i) for i in range(4)]       # (1,1) (1,K,4) (1,K) (1,K)
# 고른 상자가 후보 8400개 중 몇 번인지: 좌표 차이 합이 가장 작은 것
diff = net.add_unary(ew(shuffle(dbox, (K, 1, 4)), shuffle(boxes, (1, 8400, 4)), E.SUB), trt.UnaryOperation.ABS).get_output(0)
dist = net.add_reduce(diff, trt.ReduceOperation.SUM, 1 << 2, False).get_output(0)            # (K,8400)
idx = shuffle(net.add_topk(dist, trt.TopKOperation.MIN, 1, 1 << 1).get_output(1), (K,))
cf = net.add_gather(shuffle(coef, (8400, 32)), idx, 0).get_output(0)                             # (K,32)
pr = shuffle(proto, (32, 160 * 160))
m = net.add_matrix_multiply(cf, trt.MatrixOperation.NONE, pr, trt.MatrixOperation.NONE).get_output(0)
m = shuffle(net.add_activation(m, trt.ActivationType.SIGMOID).get_output(0), (K, 160, 160))
# 상자 안만 (proto 칸 가운데 기준, 차 노드 TrtSeg 와 같게)
bq = ew(shuffle(dbox, (K, 4)), const(np.full((1, 1), 0.25, np.float32)), E.PROD)
x1, y1, x2, y2 = [shuffle(sl(bq, (0, k), (K, 1)), (K, 1, 1)) for k in range(4)]
gx = const((np.arange(160, dtype=np.float32) + 0.5).reshape(1, 1, 160)); gy = const((np.arange(160, dtype=np.float32) + 0.5).reshape(1, 160, 1))
def ge(a, c): return cast(net.add_unary(ew(a, c, E.LESS), trt.UnaryOperation.NOT).get_output(0), trt.float32)
def le(a, c): return cast(net.add_unary(ew(a, c, E.GREATER), trt.UnaryOperation.NOT).get_output(0), trt.float32)
def lt(a, c): return cast(ew(a, c, E.LESS), trt.float32)
box = ew(ew(ge(gx, x1), le(gx, x2), E.PROD), ew(ge(gy, y1), le(gy, y2), E.PROD), E.PROD)       # (K,160,160)
m = ew(m, box, E.PROD)
valid = shuffle(lt(const(np.arange(K, dtype=np.float32).reshape(K)), cast(shuffle(num, (1,)), trt.float32)), (K, 1, 1))
m = ew(m, valid, E.PROD)
# 원본 행 2j+1 (j 0..239) = 입력 행 2j+81 = 2배 격자 행 j+40. ROI 180 -> j 90..239 = 2배 행 130..279
# proto 행 60..145 만 잘라 2배 (가장자리 여유 포함) 뒤 맞춤
p0, p1 = 60, 146
ms = shuffle(sl(m, (0, p0, 0), (K, p1 - p0, 160)), (1, K, p1 - p0, 160))
rz = net.add_resize(ms); rz.shape = (1, K, 2 * (p1 - p0), 320); rz.resize_mode = trt.InterpolationMode.LINEAR
rz.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
up = sl(rz.get_output(0), (0, 0, (ROI0 + PAD) // 2 - 2 * p0, 0), (1, K, (480 - ROI0) // 2, 320))
mx = net.add_reduce(up, trt.ReduceOperation.MAX, 1 << 1, False).get_output(0)                # (1,150,320)
area = cast(ew(mx, const(np.full((1, 1, 1), 0.5, np.float32)), E.GREATER), trt.uint8)
area.name = 'area_mask'; net.mark_output(area)
o = net.add_identity(num).get_output(0); o.name = 'num_dets'; net.mark_output(o)
cfg = b.create_builder_config(); cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
start = [i for i in range(net.num_layers) if net.get_layer(i).type == trt.LayerType.SHUFFLE and net.get_layer(i).get_input(0).name == o0.name]
first_post = start[0] if start else 0
for i in range(net.num_layers):   # 뒤처리 전체 FP32
    ly = net.get_layer(i)
    if i >= first_post and ly.type not in (trt.LayerType.PLUGIN_V2, trt.LayerType.CONSTANT) and all(ly.get_output(j).dtype in (trt.float32, trt.float16) for j in range(ly.num_outputs)) and all(ly.get_input(j) is None or ly.get_input(j).dtype in (trt.float32, trt.float16) for j in range(ly.num_inputs)):
        try: ly.precision = trt.float32
        except Exception: pass
eng = b.build_serialized_network(net, cfg)
assert eng is not None, 'build failed'
open(sys.argv[2], 'wb').write(eng); print('ok', [(net.get_output(i).name, net.get_output(i).shape, net.get_output(i).dtype) for i in range(net.num_outputs)])
