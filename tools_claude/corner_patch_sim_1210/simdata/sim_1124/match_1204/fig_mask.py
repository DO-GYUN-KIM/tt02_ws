"""17절 그림: 문제 순간 프레임의 카메라 영상(왜곡 보정) + 학교컴 CPU seg_v4 마스크(노랑=노란 선 클래스, 하늘=흰 점선 클래스)
+ 차가 실제로 받은 /lane/points(빨간 점, 300점) + 도면 노란 선(초록, v2 위치에서 투영) + 차로 왼/오 선(굵은 초록).
python fig_mask.py  -> fig/mask_<bag>_<s>.png"""
import os, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, cv2, pandas as pd
from rosbags.highlevel import AnyReader
import mcommon as M, ex_bag as E, mask_c1 as MC

PICK = [("lane_run_1203_193549", "A 입구 좌조향"), ("lane_run_1203_193800", "B 늦은 최대"), ("lane_run_1203_135108_area", "A 입구 좌조향"),
        ("lane_run_1203_135108_area", "C 코너 중 풀림"), ("lane_run_1203_193549", "B 늦은 최대")]


def main():
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    Mo = pd.read_csv(M.HERE / "out/mask_c1_moments.csv")
    for bag, kind in PICK:
        q = Mo[(Mo.bag == bag) & (Mo.kind == kind) & (Mo.verdict != "재현 안 됨")]
        if not len(q): continue
        r = q.iloc[len(q) // 2]
        d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag); cam = M.CamGeom(d["K"])
        off = np.r_[0, np.cumsum(d["pts_n"])]; i = int(r.pidx); stamp = round(float(d["pts_st"][i]), 6)
        tc0 = d["pts_st"] + M.capture_offset(d); dtf, _ = MC.fit_dt(d, po, tc0, off)
        img = None
        with AnyReader([E.bagdir(bag)]) as rd:
            cons = [c for c in rd.connections if c.topic in ("/camera/image_raw/compressed", "/camera/image_raw")]
            for c, t, raw in rd.messages(connections=cons):
                m = rd.deserialize(raw, c.msgtype)
                if round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6) != stamp: continue
                if c.topic.endswith("compressed"): img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
                else:
                    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1); img = cv2.cvtColor(a, cv2.COLOR_RGB2BGR) if m.encoding.lower().startswith("rgb") else a
                break
        if img is None: print(bag, "영상 못 찾음"); continue
        K, Dd = d["K"], d["D"]; maps = cv2.initUndistortRectifyMap(K, Dd, None, K, (img.shape[1], img.shape[0]), cv2.CV_16SC2)
        und = cv2.remap(img, *maps, cv2.INTER_LINEAR); vis = und.copy()
        res = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.3, retina_masks=True, classes=[0, 1])[0]
        if res.masks is not None:
            cl = res.boxes.cls.cpu().numpy(); mk = res.masks.data.cpu().numpy() > 0.5
            for cv_, col in ((0, (0, 220, 255)), (1, (255, 200, 0))):
                if (cl == cv_).any():
                    mm = cv2.remap(mk[cl == cv_].any(0).astype(np.uint8), *maps, cv2.INTER_NEAREST).astype(bool); mm[:180] = False
                    vis[mm] = (0.45 * vis[mm] + 0.55 * np.array(col)).astype(np.uint8)
        x, y, h = (float(np.interp(tc0[i] + dtf, po["t"], po[k])) for k in ("x", "y", "h"))
        mY = (np.abs(MC.yel[:, 0] - x) < 2.5) & (np.abs(MC.yel[:, 1] - y) < 2.5)
        G = M.to_car(MC.yel[mY], x, y, h); sd = MC.YSIDE[mY]
        u, v, ok = cam.project(G[:, 0], G[:, 1]); ok &= (G[:, 0] > 0.3)
        for k in np.nonzero(ok)[0]:
            if 0 <= u[k] < 640 and 0 <= v[k] < 480: cv2.circle(vis, (int(u[k]), int(v[k])), 2 if sd[k] else 1, (0, 200, 0), -1)
        P = d["pts_xy"][off[i]:off[i + 1]].astype(float); u, v, ok = cam.project(P[:, 0], P[:, 1])
        for k in np.nonzero(ok)[0]:
            cv2.circle(vis, (int(u[k]), int(v[k])), 2, (0, 0, 255), -1)
        cv2.line(vis, (0, 180), (639, 180), (128, 128, 128), 1)
        txt = f"{bag[9:]} s={r.s} {kind[:1]} steer rec {r.rec:+.2f} / truth-replay {r.replay_truth:+.2f}  yel3={r.yel3:.2f} far={r.far10:.2f} recL={r.rec_L if pd.notna(r.rec_L) else -1:.2f}"
        cv2.putText(vis, txt, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "yellow tint=seg yellow, cyan=seg white-dash, red=/lane/points, green=map yellow (bold=lane L/R)", (5, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        out = M.HERE / "fig" / f"mask_{bag[14:]}_{kind[0]}_s{r.s:.2f}.png"
        cv2.imencode(".png", np.hstack([und, vis]))[1].tofile(str(out)); print(out, flush=True)


if __name__ == "__main__":
    main()
