"""12-04 song3 녹화(학교컴 tt02_bags_1204/젯슨녹화파일) -> bagx 형식 + LiDAR 스캔. ex_mcap.py 방식 사본(원본 안 고침).
python ex26.py BAG1,BAG2 -> sim26_1205/bagx/<bag>.npz (+ <bag>_scan.npz)"""
import sys, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
from mcap.stream_reader import StreamReader
from mcap.records import Schema, Channel, Message
import ex_mcap as X, ex_bag as E
ROOT = HERE.parents[2] / "tt02_bags_1204/젯슨녹화파일"
def bagdir(n):
    for d in ("tt02_bags_1204_song3", "tt02_bags_1204"):
        if (ROOT / d / n).exists(): return ROOT / d / n
    raise FileNotFoundError(n)
TOP = X.TOP | {"/scan", "/lane_follow/speed_mps", "/lane_follow/corner", "/rosout"}
def run(name):
    ts = X.ts; f = next(bagdir(name).glob("*.mcap")); sch = {}; ch = {}
    arr = {k: [] for k in ("dbg", "steer", "spd", "drive", "enc", "us", "img_t", "corner")}; pts_t, pts_st, pts = [], [], []; scan_t, scan_r = [], []; logs = []; K = D = None; n = 0; sinfo = None
    try:
        with open(f, "rb") as fh:
            for rec in StreamReader(fh, skip_magic=False).records:
                if isinstance(rec, Schema):
                    sch[rec.id] = rec.name
                    if rec.name not in ts.fielddefs:
                        try:
                            from rosbags.typesys import get_types_from_msg
                            txt = rec.data.decode(); types = {}; parts = txt.split("=" * 80)
                            types.update(get_types_from_msg(parts[0], rec.name))
                            for p in parts[1:]:
                                p = p.strip()
                                if p.startswith("MSG:"):
                                    nm, body = p.split(chr(10), 1); types.update(get_types_from_msg(body, nm[4:].strip()))
                            ts.register(types)
                        except Exception as e: print("타입 등록 실패", rec.name, e)
                elif isinstance(rec, Channel): ch[rec.id] = (rec.topic, rec.schema_id)
                elif isinstance(rec, Message) and rec.channel_id in ch and ch[rec.channel_id][0] in TOP:
                    tp, sid = ch[rec.channel_id]; m = ts.deserialize_cdr(rec.data, sch[sid]); tt = rec.log_time * 1e-9; n += 1
                    if tp == "/lane/points": pts_t.append(tt); pts_st.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9); pts.append(E.pc2_xy(m))
                    elif tp == "/lane_follow/debug": arr["dbg"].append([tt] + list(m.data))
                    elif tp == "/lane_follow/steer_rad": arr["steer"].append([tt, m.data])
                    elif tp == "/lane_follow/speed_mps": arr["spd"].append([tt, m.data])
                    elif tp == "/lane_follow/corner": arr["corner"].append([tt] + list(m.data)[:6])
                    elif tp == "/drive": arr["drive"].append([tt, m.drive.steering_angle, m.drive.speed])
                    elif tp == "/encoder/hz": arr["enc"].append([tt] + list(m.data)[:3])
                    elif tp == "/drive/output_us": arr["us"].append([tt] + list(m.data)[:2])
                    elif tp == "/camera/camera_info":
                        arr["img_t"].append([tt, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
                        if K is None: K = np.array(m.k, float).reshape(3, 3); D = np.array(m.d, float)
                    elif tp == "/scan":
                        scan_t.append([tt, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9]); scan_r.append(np.asarray(m.ranges, np.float32))
                        if sinfo is None: sinfo = (m.angle_min, m.angle_increment)
                    elif tp == "/rosout": logs.append(f"{tt:.3f} [{m.name}] {m.msg}")
    except Exception as e:
        print(name, "끝에서 멈춤:", type(e).__name__, str(e)[:80], "읽은 메시지", n)
    out = {}
    for k, v in arr.items():
        w = max((len(r) for r in v), default=2)
        out[k] = np.array([list(r) + [np.nan] * (w - len(r)) for r in v], float) if v else np.zeros((0, 2))
    out.update(K=K if K is not None else np.eye(3), D=D if D is not None else np.zeros(5), pts_t=np.array(pts_t), pts_st=np.array(pts_st),
               pts_n=np.array([len(p) for p in pts]), pts_xy=np.vstack(pts) if pts else np.zeros((0, 2)))
    np.savez_compressed(HERE / "bagx" / f"{name}.npz", **out)
    L = max(len(r) for r in scan_r) if scan_r else 0
    if scan_r: np.savez_compressed(HERE / "bagx" / f"{name}_scan.npz", scan_t=np.array(scan_t), scan_r=np.array([np.r_[r, np.full(L - len(r), np.nan)] for r in scan_r], np.float32), amin=sinfo[0], ainc=sinfo[1])
    (HERE / "bagx" / f"{name}_rosout.txt").write_text("\n".join(logs), encoding="utf-8")
    print(name, "steer", out["steer"].shape, "pts", len(pts), "scan", len(scan_r), "dbg", out["dbg"].shape, flush=True)
if __name__ == "__main__":
    for b in sys.argv[1].split(","): run(b)
