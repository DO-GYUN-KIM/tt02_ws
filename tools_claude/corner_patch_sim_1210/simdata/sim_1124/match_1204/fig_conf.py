"""20절 그림: conf 0.1 에서 가짜 점이 가장 많이 는 장면(구간마다 1장, 상위 N 구간). 원본 영상 위:
파랑 = 색 규칙 테이프, 초록 = conf 0.3 점, 자홍 = conf 0.1 에서만 생긴 점(굵게 = 테이프 5 cm 밖). python fig_conf.py [N]"""
import os, sys, glob, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
import mcommon as M, mask_tape as MT, conf_track as CT, ex_mcap as X, fig_tape as FT


def main(N=4):
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    F = pd.concat([pd.read_csv(f) for f in glob.glob(str(M.HERE / "out/conf_*_frames.csv"))])
    A = F[F.conf == 0.3].set_index(["bag", "key"]); B = F[F.conf == 0.1].set_index(["bag", "key"])
    D = (B.fake - A.fake.reindex(B.index)).rename("dfake").reset_index().merge(B.reset_index()[["bag", "key", "zone", "t"]], on=["bag", "key"])
    D = D.dropna().sort_values("dfake", ascending=False)
    picks = D.groupby("zone").head(1).head(N)
    for _, r in picks.iterrows():
        bag = r.bag; d = np.load(M.HERE / "bagx" / f"{bag}.npz", allow_pickle=True); K, Dd = d["K"], d["D"]; cam = M.CamGeom(K)
        it = d["img_t"]; off_img = float(np.median(it[:, 0] - it[:, 1]) - 0.0526)
        if len(d["pts_st"]):
            stamp = round(float(d["pts_st"][int(r.key)]), 6); gen = X.iter_images(bag, {stamp})
        else:
            gen = X.iter_images(bag); k0 = int(r.key)
            gen = (v for k, v in enumerate(gen) if k == k0)
        s, img = next(gen)
        res = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.05, iou=0.5, retina_masks=True, classes=[0, 1])[0]
        masks = res.masks.data.cpu().numpy() > 0.5; scores = res.boxes.conf.cpu().numpy(); classes = res.boxes.cls.cpu().numpy().astype(int)
        P3, _, _ = CT.points(masks, scores, classes, K, Dd, 0.3); P1, _, _ = CT.points(masks, scores, classes, K, Dd, 0.1)
        T, _ = MT.tape_points(img, K, Dd); vis = img.copy()
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv); h_ = MT.HSV
        tm = (H >= h_["h0"]) & (H <= h_["h1"]) & (S >= h_["s0"]) & (V >= h_["v0"]); tm[:180] = False
        vis[tm] = (0.5 * vis[tm] + 0.5 * np.array((255, 120, 0))).astype(np.uint8)
        new = P1[cKDTree(P3).query(P1)[0] > 0.02] if len(P3) and len(P1) else P1
        for Pp, col, rad in ((P3, (0, 220, 0), 2), (new, (255, 0, 255), 3)):
            if not len(Pp): continue
            q, ok = FT.to_raw_px(cam, Dd, Pp)
            off = cKDTree(T).query(Pp[ok])[0] > 0.05 if len(T) else np.ones(ok.sum(), bool)
            for (u, v), o in zip(q, off):
                if 0 <= u < 640 and 0 <= v < 480: cv2.circle(vis, (int(u), int(v)), rad + (1 if (o and col[0] == 255) else 0), col, -1)
        cv2.line(vis, (0, 180), (639, 180), (160, 160, 160), 1)
        cv2.putText(vis, f"{bag[-14:]} zone={r.zone} fake conf0.3->0.1 +{100 * r.dfake:.0f}%p", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, "blue=tape(color rule) green=conf0.3 pts magenta=only at conf0.1", (5, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        out = M.HERE / "fig" / f"conf_{bag[-6:]}_{r.key}.png"
        cv2.imencode(".png", np.hstack([img, vis]))[1].tofile(str(out)); print(out, r.zone, round(float(r.dfake), 3), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
