"""24절 시험 2·3: 트랙 전체(자율 7 + 수동 2) + 첫 코너, 모델 2개(lane_seg_v4 / seg_v4b) x 출력 방식 2개(노랑만 / 노랑+흰 점선), conf 0.3.
정답 = 영상 색 규칙 테이프. 지표: 테이프 재현율(전체, 먼 1.15~1.60 m), 테이프 밖 점(가짜), 구간별(갈림길 A/B 등), 조향 재생(놓침·코너 반대·직선 10°·기록 상관).
python trk24.py MODEL_KEY BAG [device] -> out/trk24_<model>_<bag>_frames.csv / _steer.csv"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as gf
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, ex_mcap as X, conf_track as CT, white23 as W

MODELS = {"v4": M.P / "label_1124/runs/seg_v4_e60/weights/best.pt", "v4b": M.P / "label_1124/runs/seg_v4b_e60/weights/best.pt"}
OPTS = ["노랑만", "노랑+흰"]; CONF = float(os.environ.get("TRK_CONF", "0.2"))  # 12-06 copy of trk24 for conf 0.2


def main(mk, bag, dev="cpu"):
    from ultralytics import YOLO
    seg = YOLO(str(MODELS[mk]))
    d = np.load(M.HERE / "bagx" / f"{bag}.npz", allow_pickle=True); K, D = d["K"], d["D"]; cam = M.CamGeom(K)
    po = M.pose_v2(bag); auto = len(d["pts_st"]) > 0
    it = d["img_t"]; off_img = float(np.median(it[:, 0] - it[:, 1]) - 0.0526)
    want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])} if auto else None
    dtf = MC.fit_dt(d, po, d["pts_st"] + M.capture_offset(d), np.r_[0, np.cumsum(d["pts_n"])])[0] if auto else 0.0
    e = d["enc"]; te = e[:, 0]; kk = np.searchsorted(te, te - 0.1)
    ve = (e[:, 3] - e[np.clip(kk, 0, None), 3]) * CN.VEH_SONG2["enc_m_per_count"] / np.maximum(te - te[np.clip(kk, 0, None)], 1e-3)
    xs, ys = gf(po["x"], 3), gf(po["y"], 3); ds = np.hypot(np.gradient(xs), np.gradient(ys)); hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    kap = gf(np.nan_to_num(np.where(ds > 0.003, np.gradient(hh) / np.maximum(ds, 1e-3), np.nan)), 2)
    PTS = {o: {} for o in OPTS}; rows = []; stamps = []
    for k, (s, img) in enumerate(X.iter_images(bag, set(want) if want else None)):
        r = seg.predict(img, device=dev, verbose=False, imgsz=640, conf=CONF, iou=0.5, retina_masks=True, classes=[0, 1])[0]
        Y = np.zeros((480, 640), bool); Wm = np.zeros((480, 640), bool)
        if r.masks is not None:
            ms = r.masks.data.cpu().numpy() > 0.5; cl = r.boxes.cls.cpu().numpy().astype(int)
            if (cl == 0).any(): Y = ms[cl == 0].any(0)
            if (cl == 1).any(): Wm = ms[cl == 1].any(0)
        Y[:180] = False; Wm[:180] = False
        key = want[s] if want else k; stamps.append((key, s))
        tc = s + off_img + dtf; x, y, h = (float(np.interp(tc, po["t"], po[q])) for q in ("x", "y", "h"))
        z = CT.zone_of(x, y, h, cam)
        T, _ = MT.tape_points(img, K, D); Tg = np.unique(np.round(T / 0.01), axis=0) * 0.01 if len(T) else T
        Tf = Tg[(Tg[:, 0] >= 1.15) & (Tg[:, 0] < 1.60)] if len(Tg) else Tg
        for o, Mk in (("노랑만", Y), ("노랑+흰", Y | Wm)):
            v_, u_ = np.nonzero(Mk); P = W.to_ground(u_, v_, K, D); PTS[o][key] = P
            rr = dict(bag=bag, model=mk, key=key, zone=z, opt=o, n=len(P))
            if len(P):
                dpt = cKDTree(T).query(P)[0] if len(T) else np.full(len(P), 9.0); rr["fake"] = float(np.mean(dpt > 0.05))
            if len(Tg) >= 20: rr["recall"] = float(np.mean(cKDTree(P).query(Tg)[0] < 0.03)) if len(P) else 0.0
            if len(Tf) >= 10: rr["recall_far"] = float(np.mean(cKDTree(P).query(Tf)[0] < 0.03)) if len(P) else 0.0
            rows.append(rr)
    pd.DataFrame(rows).to_csv(M.HERE / f"out/trk29_{mk}c{CONF}_{bag}_frames.csv", index=False, encoding="utf-8-sig")
    lf, veh, _ = CN.bag_params(bag); S = []
    if auto:
        st = d["steer"]; P2 = MC.pairs(bag)
        dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
        calls = [(TK[j], d["dbg"][j, 8], int(P2[round(st[j, 0], 6)]), st[j, 1], st[j, 0]) for j in range(len(st)) if round(st[j, 0], 6) in P2]
    else:
        calls = [(s + off_img + 0.076, float(np.interp(s + off_img, te - 0.05, ve)), key, np.nan, s + off_img) for key, s in stamps]
    for o in OPTS:
        nd = CN.make_lane_follow(lf, veh)
        for tn, vm, key, rec, tabs in calls:
            dc, _, db = CN.step(nd, PTS[o].get(key, np.zeros((0, 2))), tn, vm)
            S.append(dict(bag=bag, model=mk, opt=o, t=tabs, rec=rec, rep=dc, v=vm, mode=db[6], kap=float(np.interp(tabs + dtf, po["t"], kap))))
    pd.DataFrame(S).to_csv(M.HERE / f"out/trk29_{mk}c{CONF}_{bag}_steer.csv", index=False, encoding="utf-8-sig")
    print(mk, bag, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "cpu")
