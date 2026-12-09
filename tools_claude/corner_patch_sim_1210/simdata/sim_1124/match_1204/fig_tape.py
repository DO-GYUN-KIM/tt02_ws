"""17절 그림: 원본 영상 위에 색 규칙 테이프(파랑), 차가 받은 점(초록 = 테이프 5 cm 안, 빨강 = 밖), 학교컴 CPU seg 마스크(노랑 테두리)를
왜곡 그대로 겹침. 문제 종류마다 테이프 밖 점이 가장 많은 장면 + 중앙 장면. python fig_tape.py -> fig/tape_*.png"""
import os, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2, pandas as pd
from scipy.spatial import cKDTree
from rosbags.highlevel import AnyReader
import mcommon as M, ex_bag as E, mask_tape as MT


def to_raw_px(cam, D, P):
    Xc = P[:, 0] - cam.x_cam; p = cam.p
    z = Xc * math.cos(p) + cam.h * math.sin(p); yo = -Xc * math.sin(p) + cam.h * math.cos(p); xo = -P[:, 1]
    ok = z > 0.05
    q, _ = cv2.projectPoints(np.c_[xo, yo, z][ok].astype(np.float64), np.zeros(3), np.zeros(3), cam.K, D)
    return q.reshape(-1, 2), ok


def main():
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    Mo = pd.read_csv(M.HERE / "out/mask_tape_moments.csv"); Mo = Mo[Mo.verdict != "재현 안 됨"]
    picks = []
    for (bag, kind, ver), g in Mo.groupby(["bag", "kind", "verdict"]):
        g = g.sort_values("fake5", ascending=False); picks.append(g.iloc[0])
    for r in picks:
        bag = r.bag; d = np.load(M.HERE / "bagx" / f"{bag}.npz"); i = int(r.pidx); stamp = round(float(d["pts_st"][i]), 6)
        img = None
        with AnyReader([E.bagdir(bag)]) as rd:
            cons = [c for c in rd.connections if c.topic in ("/camera/image_raw/compressed", "/camera/image_raw")]
            for c, t, raw in rd.messages(connections=cons):
                m = rd.deserialize(raw, c.msgtype)
                if round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6) != stamp: continue
                img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR) if c.topic.endswith("compressed") else \
                    cv2.cvtColor(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1), cv2.COLOR_RGB2BGR)
                break
        if img is None: continue
        K, D = d["K"], d["D"]; cam = M.CamGeom(K); vis = img.copy()
        res = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.3, retina_masks=True, classes=[0, 1])[0]
        if res.masks is not None:
            mk = (res.masks.data.cpu().numpy() > 0.5).any(0).astype(np.uint8); mk[:180] = 0
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(vis, cs, -1, (0, 230, 255), 1)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv); h_ = MT.HSV
        tm = (H >= h_["h0"]) & (H <= h_["h1"]) & (S >= h_["s0"]) & (V >= h_["v0"]); tm[:180] = False
        vis[tm] = (0.5 * vis[tm] + 0.5 * np.array((255, 120, 0))).astype(np.uint8)
        T, _ = MT.tape_points(img, K, D)
        off = np.r_[0, np.cumsum(d["pts_n"])]; P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
        dpt = cKDTree(T).query(P)[0] if len(T) else np.full(len(P), 9.0)
        q, ok = to_raw_px(cam, D, P); dd = dpt[ok]
        for (u, v), e in zip(q, dd):
            if 0 <= u < 640 and 0 <= v < 480: cv2.circle(vis, (int(u), int(v)), 2, (0, 0, 255) if e > 0.05 else (0, 220, 0), -1)
        cv2.line(vis, (0, 180), (639, 180), (160, 160, 160), 1)
        t1 = f"{bag[14:]} s={r.s} {r.kind[0]} -> {('MASK' if r.verdict == '마스크 탓' else 'TRACKER/CTRL')}  steer rec {r.rec:+.2f} / tape-replay {r.replay_tape:+.2f}"
        t2 = f"car pts off tape(>5cm) {np.mean(dpt > 0.05):.0%}  blue=tape(color rule)  yellow edge=seg mask  green/red=car /lane/points"
        cv2.putText(vis, t1, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, t2, (5, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        out = M.HERE / "fig" / f"tape_{bag[14:]}_{r.kind[0]}_{'mask' if r.verdict == '마스크 탓' else 'trk'}_s{r.s:.2f}.png"
        cv2.imencode(".png", np.hstack([img, vis]))[1].tofile(str(out)); print(out, flush=True)


if __name__ == "__main__":
    main()
