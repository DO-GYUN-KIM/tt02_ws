"""23절: conf 0.1 에서 흰 점선 처리 방법 비교 (위치·구간 이름 하드코딩 없음; 구간은 결과를 나눠 보기에만).
  기준  : 지금 엔진 방식 그대로 노랑+흰 점선 합친 마스크 (conf 0.1)
  (가)  : 흰 점선 클래스를 추적용 점에서 뺌 (노랑만)
  (나)  : 노랑 점이 충분하면(솎기 전 노랑 픽셀 >= NY) 흰 점선 제외, 모자라면 합침
  (다)  : 흰 점선은 별도 필드로만 (추적기 입력은 (가)와 같음 -> 추적 지표는 (가)와 같고, 흰 점선 정보는 다른 노드가 따로 씀)
지표: 노란 테이프 재현율, 테이프 밖 점(가짜) 비율, 갈림길 A/B 가짜, '흰 점선만 의지' 장면(노랑 픽셀 < NY 이고 흰 점선 있음)에서 추적기 놓침·잡음.
조향 재생: carnode (자율 = 기록 짝·복원 시각, 수동 = 영상마다). 놓침(lost)·hold 비율, 코너 반대, 직선 10°, 기록 상관(자율).
python white23.py BAG -> out/white23_<bag>_frames.csv, out/white23_<bag>_steer.csv"""
import os, sys, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as gf
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, cpu_pts as CP, ex_mcap as X, conf_track as CT

CONF = 0.1; NY = int(os.environ.get("NY", "400"))      # 노랑 픽셀이 이만큼 있으면 흰 점선 뺌 (300점 솎기 전, 원본 픽셀 수)
OPTS = ["기준(합침)", "가(노랑만)", "나(노랑 부족 때만 흰)"]


def to_ground(u, v, K, D):
    if not len(u): return np.zeros((0, 2))
    if len(u) > 300:
        idx = np.linspace(0, len(u) - 1, 300).astype(int); u, v = u[idx], v[idx]
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    Xg, Yg = CP.ground(K, q[:, 0].astype(float), q[:, 1].astype(float))
    ok = np.isfinite(Xg) & (Xg - 0.30 <= 1.30) & (np.abs(Yg) <= 0.60)
    return np.c_[Xg[ok], Yg[ok]]


def option_points(masks, scores, classes, K, D):
    sel = scores >= CONF
    Y = masks[sel & (classes == 0)].any(0) if (sel & (classes == 0)).any() else np.zeros((480, 640), bool)
    W = masks[sel & (classes == 1)].any(0) if (sel & (classes == 1)).any() else np.zeros((480, 640), bool)
    Y = Y.copy(); W = W.copy(); Y[:180] = False; W[:180] = False
    ny, nw = int(Y.sum()), int((W & ~Y).sum())
    out = {}
    v, u = np.nonzero(Y | W); out[OPTS[0]] = to_ground(u, v, K, D)
    v, u = np.nonzero(Y); out[OPTS[1]] = to_ground(u, v, K, D)
    if ny >= NY: out[OPTS[2]] = out[OPTS[1]]
    else: out[OPTS[2]] = out[OPTS[0]]
    return out, ny, nw


def main(bag):
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    d = np.load(M.HERE / "bagx" / f"{bag}.npz", allow_pickle=True); K, D = d["K"], d["D"]; cam = M.CamGeom(K)
    po = M.pose_v2(bag); auto = len(d["pts_st"]) > 0
    it = d["img_t"]; off_img = float(np.median(it[:, 0] - it[:, 1]) - 0.0526)
    want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])} if auto else None
    dtf = MC.fit_dt(d, po, d["pts_st"] + M.capture_offset(d), np.r_[0, np.cumsum(d["pts_n"])])[0] if auto else 0.0
    e = d["enc"]; te = e[:, 0]; kk = np.searchsorted(te, te - 0.1)
    ve = (e[:, 3] - e[np.clip(kk, 0, None), 3]) * CN.VEH_SONG2["enc_m_per_count"] / np.maximum(te - te[np.clip(kk, 0, None)], 1e-3)
    xs, ys = gf(po["x"], 3), gf(po["y"], 3); ds = np.hypot(np.gradient(xs), np.gradient(ys)); hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs)))
    kap = gf(np.nan_to_num(np.where(ds > 0.003, np.gradient(hh) / np.maximum(ds, 1e-3), np.nan)), 2)
    PTS = {o: {} for o in OPTS}; rows = []; stamps = []; NYW = {}
    for k, (s, img) in enumerate(X.iter_images(bag, set(want) if want else None)):
        r = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.05, iou=0.5, retina_masks=True, classes=[0, 1])[0]
        if r.masks is None:
            masks = np.zeros((0, 480, 640), bool); scores = np.zeros(0); classes = np.zeros(0, int)
        else:
            masks = r.masks.data.cpu().numpy() > 0.5; scores = r.boxes.conf.cpu().numpy(); classes = r.boxes.cls.cpu().numpy().astype(int)
        key = want[s] if want else k; stamps.append((key, s))
        P_, ny, nw = option_points(masks, scores, classes, K, D); NYW[key] = (ny, nw)
        tc = s + off_img + dtf; x, y, h = (float(np.interp(tc, po["t"], po[q])) for q in ("x", "y", "h"))
        z = CT.zone_of(x, y, h, cam)
        T, _ = MT.tape_points(img, K, D); Tg = np.unique(np.round(T / 0.01), axis=0) * 0.01 if len(T) else T
        for o in OPTS:
            P = P_[o]; PTS[o][key] = P
            rr = dict(bag=bag, key=key, zone=z, opt=o, n=len(P), ny=ny, nw=nw, white_only=bool(ny < NY and nw >= 100))
            if len(P):
                dpt = cKDTree(T).query(P)[0] if len(T) else np.full(len(P), 9.0); rr["fake"] = float(np.mean(dpt > 0.05))
            if len(Tg) >= 20: rr["recall3"] = float(np.mean(cKDTree(P).query(Tg)[0] < 0.03)) if len(P) else 0.0
            rows.append(rr)
        if k % 500 == 0: print(bag, k, flush=True)
    F = pd.DataFrame(rows); F.to_csv(M.HERE / f"out/white23_{bag}_frames.csv", index=False, encoding="utf-8-sig")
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
            ny, nw = NYW.get(key, (0, 0))
            S.append(dict(bag=bag, opt=o, t=tabs, rec=rec, rep=dc, v=vm, mode=db[6], white_only=bool(ny < NY and nw >= 100),
                          kap=float(np.interp(tabs + dtf, po["t"], kap))))
    pd.DataFrame(S).to_csv(M.HERE / f"out/white23_{bag}_steer.csv", index=False, encoding="utf-8-sig")
    print(bag, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
