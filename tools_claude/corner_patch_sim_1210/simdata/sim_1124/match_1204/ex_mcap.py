"""메타데이터 없는(녹화 중단) bag: mcap StreamReader 로 직접 읽어 bagx 형식으로 (corner_classic lat_1204/ext_mcap.py 방식, 읽기만).
영상은 저장 안 함(그림용은 fig_mask.py 가 따로). python ex_mcap.py BAG1,BAG2"""
import sys, numpy as np
from mcap.stream_reader import StreamReader
from mcap.records import Schema, Channel, Message
from rosbags.typesys import Stores, get_typestore
import ex_bag as E

ts = get_typestore(Stores.ROS2_JAZZY)
TOP = {"/lane/points", "/lane_follow/debug", "/lane_follow/steer_rad", "/drive", "/encoder/hz", "/drive/output_us", "/camera/camera_info", "/lane/proc_ms"}


def run(name):
    f = next(E.bagdir(name).glob("*.mcap")); sch = {}; ch = {}
    arr = {k: [] for k in ("dbg", "steer", "drive", "enc", "us", "img_t")}; pts_t, pts_st, pts = [], [], []; proc = []; K = D = None; n = 0
    try:
        with open(f, "rb") as fh:
            for rec in StreamReader(fh, skip_magic=False).records:
                if isinstance(rec, Schema):
                    sch[rec.id] = rec.name
                    if rec.name not in ts.fielddefs:     # ackermann 등 기본 타입표에 없는 것은 mcap 안 정의로 등록
                        try:
                            from rosbags.typesys import get_types_from_msg
                            txt = rec.data.decode()
                            types = {}
                            parts = txt.split("=" * 80)
                            types.update(get_types_from_msg(parts[0], rec.name))
                            for p in parts[1:]:
                                p = p.strip()
                                if p.startswith("MSG:"):
                                    nm, body = p.split(chr(10), 1); types.update(get_types_from_msg(body, nm[4:].strip()))
                            ts.register(types)
                        except Exception as e:
                            print("타입 등록 실패", rec.name, e)
                elif isinstance(rec, Channel): ch[rec.id] = (rec.topic, rec.schema_id)
                elif isinstance(rec, Message) and rec.channel_id in ch and ch[rec.channel_id][0] in TOP:
                    tp, sid = ch[rec.channel_id]; m = ts.deserialize_cdr(rec.data, sch[sid]); tt = rec.log_time * 1e-9; n += 1
                    if tp == "/lane/points":
                        pts_t.append(tt); pts_st.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9); pts.append(E.pc2_xy(m))
                    elif tp == "/lane_follow/debug": arr["dbg"].append([tt] + list(m.data))
                    elif tp == "/lane_follow/steer_rad": arr["steer"].append([tt, m.data])
                    elif tp == "/drive": arr["drive"].append([tt, m.drive.steering_angle, m.drive.speed])
                    elif tp == "/encoder/hz": arr["enc"].append([tt] + list(m.data)[:3])
                    elif tp == "/drive/output_us": arr["us"].append([tt] + list(m.data)[:2])
                    elif tp == "/lane/proc_ms": proc.append((tt, m.data))
                    elif tp == "/camera/camera_info":
                        arr["img_t"].append([tt, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
                        if K is None: K = np.array(m.k, float).reshape(3, 3); D = np.array(m.d, float)
    except Exception as e:
        print(name, "끝에서 멈춤:", type(e).__name__, str(e)[:80], "읽은 메시지", n)
    out = {}
    for k, v in arr.items():
        w = max((len(r) for r in v), default=2)
        out[k] = np.array([list(r) + [np.nan] * (w - len(r)) for r in v], float) if v else np.zeros((0, 2))
    out.update(K=K if K is not None else np.eye(3), D=D if D is not None else np.zeros(5), pts_t=np.array(pts_t), pts_st=np.array(pts_st),
               pts_n=np.array([len(p) for p in pts]), pts_xy=np.vstack(pts) if pts else np.zeros((0, 2)))
    np.savez_compressed(E.OUT / f"{name}.npz", **out)
    if proc: np.save(E.OUT / f"{name}_proc.npy", np.array(proc))
    print(name, {k: (v.shape if hasattr(v, "shape") else v) for k, v in out.items() if k not in ("K", "D")}, flush=True)


if __name__ == "__main__":
    for b in sys.argv[1].split(","):
        run(b)


def iter_images(name, want=None):
    """영상 (stamp, BGR) 차례로. 정상 bag 은 rosbags AnyReader, 메타데이터 없는 bag 은 mcap 스트림 직접."""
    import cv2
    from rosbags.highlevel import AnyReader
    def dec(m, topic):
        if topic.endswith("compressed"):
            return cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        return cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else a
    try:
        with AnyReader([E.bagdir(name)]) as rd:
            cons = [c for c in rd.connections if c.topic == "/camera/image_raw/compressed"] or [c for c in rd.connections if c.topic == "/camera/image_raw"]
            for c, t, raw in rd.messages(connections=cons):
                m = rd.deserialize(raw, c.msgtype); s = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6)
                if want is None or s in want: yield s, dec(m, c.topic)
        return
    except Exception as e:
        if "metadata" not in str(e).lower() and "yaml" not in str(e).lower() and not isinstance(e, (FileNotFoundError, KeyError)):
            print("AnyReader 실패 -> mcap 직접:", type(e).__name__, str(e)[:60])
    f = next(E.bagdir(name).glob("*.mcap")); sch = {}; ch = {}
    try:
        with open(f, "rb") as fh:
            for rec in StreamReader(fh, skip_magic=False).records:
                if isinstance(rec, Schema): sch[rec.id] = rec.name
                elif isinstance(rec, Channel): ch[rec.id] = (rec.topic, rec.schema_id)
                elif isinstance(rec, Message) and rec.channel_id in ch and ch[rec.channel_id][0] in ("/camera/image_raw/compressed", "/camera/image_raw"):
                    tp, sid = ch[rec.channel_id]; m = ts.deserialize_cdr(rec.data, sch[sid]); s = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6)
                    if want is None or s in want: yield s, dec(m, tp)
    except Exception as e:
        print(name, "영상 스트림 끝에서 멈춤:", type(e).__name__, str(e)[:60])
