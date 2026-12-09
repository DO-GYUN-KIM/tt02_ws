"""bag -> pkl: camera frames matching /lane/points stamps -> area pixels (onnx, TrtSeg.infer clone), plus recorded topics."""
import sys, pickle, math
import numpy as np, cv2, onnxruntime as ort
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

bag, out, onnx = sys.argv[1:4]
sess = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"])
WANT = {"/scan", "/encoder/hz", "/camera/image_raw/compressed", "/camera/camera_info", "/lane/points", "/lane_follow_raw/steer_rad",
        "/lane_follow/debug", "/rosout", "/mission/state", "/odom", "/fork/state", "/encoder/state", "/lane_follow/steer_rad"}
D = {k: [] for k in WANT}
K = Dd = None
with open(bag, "rb") as f:
    r = make_reader(f, decoder_factories=[DecoderFactory()])
    for sch, ch, msg, m in r.iter_decoded_messages(topics=list(WANT)):
        t = msg.log_time * 1e-9
        tp = ch.topic
        if tp == "/camera/camera_info":
            if K is None:
                K = np.array(m.k, float).reshape(3, 3); Dd = np.array(m.d, float)
            continue
        if tp == "/camera/image_raw/compressed":
            D[tp].append((t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, bytes(m.data)))
        elif tp == "/lane/points":
            a = np.frombuffer(bytes(m.data), np.float32).reshape(-1, m.point_step // 4)[:, :2].copy() if m.width * m.height else np.zeros((0, 2), np.float32)
            D[tp].append((t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, a))
        elif tp in ("/lane_follow_raw/steer_rad", "/lane_follow/steer_rad"):
            D[tp].append((t, float(m.data)))
        elif tp in ("/lane_follow/debug", "/mission/state", "/fork/state"):
            D[tp].append((t, list(m.data)))
        elif tp == "/rosout":
            D[tp].append((t, m.name, m.msg))
        elif tp == "/odom":
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            D[tp].append((t, m.pose.pose.position.x, m.pose.pose.position.y, yaw, m.twist.twist.linear.x, m.twist.twist.angular.z))
        elif tp == "/scan":
            D[tp].append((t, m.angle_min, m.angle_increment, np.array(m.ranges, np.float32)))
        elif tp == "/encoder/hz":
            D[tp].append((t, list(m.data)))
        elif tp == "/encoder/state":
            D[tp].append((t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, float(m.position[0])))

# camera frames used by the car = header stamp equal to a /lane/points stamp
lp_st = {round(s, 6): i for i, (_, s, _) in enumerate(D["/lane/points"])}
cams = [(t, s, b) for (t, s, b) in D["/camera/image_raw/compressed"] if round(s, 6) in lp_st]
MANUAL = not D["/lane/points"]
if MANUAL:
    cams = D["/camera/image_raw/compressed"]
print(bag, "cam", len(D["/camera/image_raw/compressed"]), "lane/points", len(D["/lane/points"]), "matched", len(cams))


def infer(rgb, roi_row=180, conf=0.3, iou=0.5, up=2):
    h0, w0 = rgb.shape[:2]; H = W = 640
    s = min(H / h0, W / w0); nw, nh = int(round(w0 * s)), int(round(h0 * s))
    px, py = (W - nw) // 2, (H - nh) // 2
    img = rgb if (nw, nh) == (w0, h0) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, py, H - nh - py, px, W - nw - px, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    o0, proto = sess.run(None, {"images": cv2.dnn.blobFromImage(img, 1 / 255.0)})
    o0 = o0[0]; proto = proto[0]; nc = 1
    sc = o0[4]; keep = np.where(sc > conf)[0]
    none = (np.zeros(0), np.zeros(0))
    if not len(keep):
        return none
    keep = keep[np.argsort(-sc[keep])[:100]]
    bx = o0[:4, keep].T.astype(np.float64)
    xyxy = np.c_[bx[:, 0] - bx[:, 2] / 2, bx[:, 1] - bx[:, 3] / 2, bx[:, 0] + bx[:, 2] / 2, bx[:, 1] + bx[:, 3] / 2]
    idx = np.array(cv2.dnn.NMSBoxes(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]].tolist(),
                                    sc[keep].astype(np.float64).tolist(), conf, iou), int).reshape(-1)[:20]
    if not len(idx):
        return none
    mh, mw = proto.shape[1:]; r = mw / W
    r0 = int(max(py + roi_row * s, py) * r); r1 = int(np.ceil((py + nh) * r)); c0 = int(px * r); c1 = int(np.ceil((px + nw) * r))
    pr = proto[:, r0:r1, c0:c1].astype(np.float32); ph, pw = pr.shape[1:]
    lg = (o0[4 + nc:, keep[idx]].T.astype(np.float32) @ pr.reshape(32, -1)).reshape(-1, ph, pw)
    bb = xyxy[idx] * r - np.array([c0, r0, c0, r0])
    yy = np.arange(ph)[:, None] + 0.5; xx = np.arange(pw)[None, :] + 0.5
    acc = np.full((ph, pw), -1.0, np.float32)
    for j in range(len(idx)):
        inb = (xx >= bb[j, 0]) & (xx <= bb[j, 2]) & (yy >= bb[j, 1]) & (yy <= bb[j, 3])
        acc = np.maximum(acc, np.where(inb, lg[j], -1.0))
    if up > 1:
        acc = cv2.resize(acc, (pw * up, ph * up), interpolation=cv2.INTER_LINEAR)
    v, u = np.nonzero(acc > 0)
    uin = (u + 0.5) / up + c0; vin = (v + 0.5) / up + r0
    U = (uin / r - px) / s; V = (vin / r - py) / s
    ok = (V >= roi_row) & (U >= 0) & (U < w0) & (V < h0)
    return U[ok].astype(np.float32), V[ok].astype(np.float32)


frames = []
for i, (t, s, b) in enumerate(cams):
    bgr = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    U, V = infer(np.ascontiguousarray(bgr[:, :, ::-1]))
    frames.append((t, s, U, V))
del D["/camera/image_raw/compressed"]
pickle.dump(dict(K=K, D=Dd, frames=frames, topics=D), open(out, "wb"))
print("done", out, len(frames))
