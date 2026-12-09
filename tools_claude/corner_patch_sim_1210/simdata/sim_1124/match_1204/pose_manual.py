"""수동 랩 bag 위치: /scan -> ICP 오도메트리 -> lo_1 지도 정합 -> 스캔-지도 위치 -> 합침.
mission_sm_1204/scripts/s2_pose.py 의 함수를 읽기 전용으로 불러 씀(그 폴더에 아무것도 쓰지 않음). 결과 match_1204/loc/<bag>_fuse.npy, bagx/<bag>.npz(영상 시각·K·엔코더)
python pose_manual.py BAG"""
import sys, os, pathlib, importlib.util, math
import numpy as np
from rosbags.highlevel import AnyReader
from scipy.ndimage import median_filter

HERE = pathlib.Path(__file__).resolve().parent; P = HERE.parent.parent
G = pathlib.Path(r"G:/다른 컴퓨터/노트북/Documents/TT-02/tt02_bags_1203")


def load_s2():
    d = str(P / "mission_sm_1204/scripts"); sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location("s2_pose_ro", d + "/s2_pose.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.remove(d); return m


def main(bag):
    scans, img_t, enc, K, D = [], [], [], None, None
    with AnyReader([G / bag]) as rd:
        cons = [c for c in rd.connections if c.topic in ("/scan", "/camera/camera_info", "/encoder/hz")]
        for c, t, raw in rd.messages(connections=cons):
            m = rd.deserialize(raw, c.msgtype); tt = t * 1e-9
            if c.topic == "/scan": scans.append(np.r_[tt, np.asarray(m.ranges, float)])
            elif c.topic == "/encoder/hz": enc.append([tt] + list(m.data)[:3])
            else:
                img_t.append([tt, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
                if K is None: K = np.array(m.k, float).reshape(3, 3); D = np.array(m.d, float)
    S = np.array([s for s in scans if len(s) == 721])
    (HERE / "loc").mkdir(exist_ok=True)
    np.savez(HERE / "loc" / f"{bag}_scan.npz", scan_r=S[:, 1:], scan_t=np.c_[S[:, 0], S[:, 0]])
    sys.path.insert(0, str(P / "tt02_bags_1124/analysis_1124/scripts")); import icp_odom as I
    o = np.asarray(I.run(HERE / "loc" / f"{bag}_scan.npz"))
    s2 = load_s2()
    rg = s2.register(S[:, 1:], o); print(bag, "정합", np.round(rg, 3), flush=True)
    L = np.array(s2.localize(S[:, 1:], o, rg)); L[:, 0] = S[:len(L), 0]
    def T(x): c, s = math.cos(x[2]), math.sin(x[2]); return np.array([[c, -s, x[0]], [s, c, x[1]], [0, 0, 1]])
    def V(m): return np.array([m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0])])
    n = len(L); C = np.array([V(T(L[i, 1:4]) @ np.linalg.inv(T(o[i, 1:4]))) for i in range(n)]); C[:, 2] = np.unwrap(C[:, 2])
    good = (L[:, 5] >= 0.45) & (L[:, 4] < 0.05)
    Cs = C.copy()
    for k in range(3):
        g = np.interp(np.arange(n), np.nonzero(good)[0], C[good, k]); Cs[:, k] = median_filter(g, size=31, mode="nearest")
    F = np.array([[S[i, 0], *V(T(Cs[i]) @ T(o[i, 1:4])), L[i, 5]] for i in range(n)])
    np.save(HERE / "loc" / f"{bag}_fuse.npy", F)
    np.savez_compressed(HERE / "bagx" / f"{bag}.npz", img_t=np.array(img_t), enc=np.array(enc), K=K, D=D,
                        pts_t=np.zeros(0), pts_st=np.zeros(0), pts_n=np.zeros(0, int), pts_xy=np.zeros((0, 2)), steer=np.zeros((0, 2)), dbg=np.zeros((0, 10)))
    print(bag, "위치", n, "inlier 중앙", round(float(np.median(L[:, 5])), 2), "good", round(float(good.mean()), 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
