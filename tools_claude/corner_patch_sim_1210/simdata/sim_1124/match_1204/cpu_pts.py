"""열린 루프 2단 입력: 녹화 영상(compressed) -> 학교컴 CPU seg_v4(.pt) -> 차 lane_points 와 같은 처리로 바닥 점.
차 fused 엔진 흉내: 원본(왜곡 보정 전) 영상, 클래스 lane_yellow+lane_white_dashed 합침, conf 0.3, 180행 아래,
마스크 픽셀 행 순서 -> 300점 linspace 솎음 -> 점만 왜곡 보정 -> ground(h 0.218, pitch 20.7, x_cam 0.30) -> x_max 1.30·y_max 0.60.
GPU 안 씀 (device=cpu). 결과 bagx/<bag>_cpu.npz (stamp, 점)
python cpu_pts.py BAG [every]"""
import sys, math, os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import cv2
import torch
from rosbags.highlevel import AnyReader
import ex_bag as E
import mcommon as M

torch.set_num_threads(int(os.environ.get("NT", "6")))


def ground(K, u, v, h=0.218, pitch=20.7, xc=0.30):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]; p = math.radians(pitch)
    xo = (u - cx) / fx; yo = (v - cy) / fy
    fwd = math.cos(p) - yo * math.sin(p); down = math.sin(p) + yo * math.cos(p)
    t = np.where(down > 1e-3, h / np.maximum(down, 1e-3), np.nan)
    return xc + t * fwd, t * (-xo)


def main(bag, every=1):
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    d = np.load(E.OUT / f"{bag}.npz"); K = d["K"]; Dd = d["D"]
    want = set(np.round(d["pts_st"], 6))
    st_, pts, n = [], [], 0
    with AnyReader([E.bagdir(bag)]) as rd:
        cons = [c for c in rd.connections if c.topic == "/camera/image_raw/compressed"]
        for c, t, raw in rd.messages(connections=cons):
            m = rd.deserialize(raw, c.msgtype); s = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6)
            if s not in want: continue                        # 차 노드가 처리한(점을 낸) 장면만
            n += 1
            if n % every: continue
            img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
            r = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.3, iou=0.5, retina_masks=True, classes=[0, 1])[0]
            if r.masks is None:
                st_.append(s); pts.append(np.zeros((0, 2), np.float32)); continue
            Mk = (r.masks.data.cpu().numpy() > 0.5).any(0); Mk[:180] = False
            v, u = np.nonzero(Mk)
            if len(u) > 300:
                idx = np.linspace(0, len(u) - 1, 300).astype(int); u, v = u[idx], v[idx]
            if len(u):
                q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, Dd, P=K).reshape(-1, 2)
                X, Y = ground(K, q[:, 0].astype(float), q[:, 1].astype(float))
                ok = np.isfinite(X) & (X - 0.30 <= 1.30) & (np.abs(Y) <= 0.60)
                P_ = np.c_[X[ok], Y[ok]].astype(np.float32)
            else:
                P_ = np.zeros((0, 2), np.float32)
            st_.append(s); pts.append(P_)
            if len(st_) % 200 == 0: print(bag, len(st_), flush=True)
    np.savez_compressed(E.OUT / f"{bag}_cpu.npz", st=np.array(st_), n=np.array([len(p) for p in pts]),
                        xy=np.vstack(pts) if pts else np.zeros((0, 2)))
    print(bag, "done", len(st_))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
