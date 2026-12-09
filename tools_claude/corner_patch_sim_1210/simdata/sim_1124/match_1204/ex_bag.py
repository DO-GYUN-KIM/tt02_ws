"""bag -> 작은 npz (차 기록 토픽만, 영상 제외). match_1204/bagx/<bag>.npz
기록: /lane/points(수신 시각, header stamp, 점), /lane_follow/debug, steer_rad, speed_mps, /drive, /encoder/hz,
/lane_to_drive/state, /drive/output_us, /lane_follow/corner, /rosout 텍스트.
python ex_bag.py BAG1,BAG2   (bag 이름은 tt02_bags_1203 아래 폴더 이름)"""
import sys, pathlib, json
import numpy as np
from rosbags.highlevel import AnyReader

G = pathlib.Path(r"G:/다른 컴퓨터/노트북/Documents/TT-02")
OUT = pathlib.Path(__file__).resolve().parent / "bagx"; OUT.mkdir(exist_ok=True)


def bagdir(name):
    for d in ("tt02_bags_1203", "tt02_bags_1204", "tt02_bags_1201"):
        if (G / d / name).exists():
            return G / d / name
    raise FileNotFoundError(name)


def pc2_xy(m):
    n = m.width * m.height
    if n == 0:
        return np.zeros((0, 2), np.float32)
    off = {f.name: f.offset for f in m.fields}
    a = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step)
    x = a[:, off["x"]:off["x"] + 4].copy().view(np.float32).ravel()
    y = a[:, off["y"]:off["y"] + 4].copy().view(np.float32).ravel()
    return np.c_[x, y]


def run(name):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("있음", f); return
    arr = {k: [] for k in ("dbg", "steer", "spd", "drive", "enc", "l2d", "us", "corner", "img_t")}
    pts_t, pts_st, pts = [], [], []
    logs = []
    with AnyReader([bagdir(name)]) as rd:
        want = {"/lane/points", "/lane_follow/debug", "/lane_follow/steer_rad", "/lane_follow/speed_mps", "/drive",
                "/encoder/hz", "/lane_to_drive/state", "/drive/output_us", "/lane_follow/corner", "/rosout",
                "/camera/camera_info"}
        cons = [c for c in rd.connections if c.topic in want]
        for c, t, raw in rd.messages(connections=cons):
            tt = t * 1e-9; m = rd.deserialize(raw, c.msgtype); tp = c.topic
            if tp == "/lane/points":
                pts_t.append(tt); pts_st.append(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9); pts.append(pc2_xy(m))
            elif tp == "/lane_follow/debug": arr["dbg"].append([tt] + list(m.data))
            elif tp == "/lane_follow/steer_rad": arr["steer"].append([tt, m.data])
            elif tp == "/lane_follow/speed_mps": arr["spd"].append([tt, m.data])
            elif tp == "/drive": arr["drive"].append([tt, m.drive.steering_angle, m.drive.speed])
            elif tp == "/encoder/hz": arr["enc"].append([tt] + list(m.data)[:3])
            elif tp == "/lane_to_drive/state": arr["l2d"].append([tt] + list(m.data)[:8])
            elif tp == "/drive/output_us": arr["us"].append([tt] + list(m.data)[:4])
            elif tp == "/lane_follow/corner": arr["corner"].append([tt] + list(m.data)[:6])
            elif tp == "/camera/camera_info":
                arr["img_t"].append([tt, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
                if "K" not in arr:
                    arr["K"] = np.array(m.k, float).reshape(3, 3); arr["D"] = np.array(m.d, float)
            elif tp == "/rosout": logs.append(f"{tt:.3f} [{m.name}] {m.msg}")
    d = {}
    for k, v in arr.items():
        if k in ("K", "D"):
            d[k] = v; continue
        w = max((len(r) for r in v), default=1)
        d[k] = np.array([list(r) + [np.nan] * (w - len(r)) for r in v], float) if v else np.zeros((0, 2))
    d["pts_t"] = np.array(pts_t); d["pts_st"] = np.array(pts_st)
    d["pts_n"] = np.array([len(p) for p in pts]); d["pts_xy"] = np.vstack(pts) if pts else np.zeros((0, 2))
    np.savez_compressed(f, **d)
    (OUT / f"{name}_rosout.txt").write_text("\n".join(logs), encoding="utf-8")
    print(name, {k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in d.items()}, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1].split(","):
        try:
            run(n)
        except Exception as e:
            print("실패", n, type(e).__name__, e, flush=True)
