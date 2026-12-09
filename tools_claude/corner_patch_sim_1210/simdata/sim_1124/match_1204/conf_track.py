"""20절: conf 0.3 / 0.2 / 0.1 을 트랙 전체·구간별로 비교 (학교컴 CPU seg_v4 .pt = 차 fused 엔진과 같은 가중치, 180행·x_max 1.30·300점은 지금 그대로).
정답 = 색 규칙 노란 테이프(원본 영상, 점만 왜곡 보정). 가짜 점 = 테이프 5 cm 밖 점, 무엇인지 나눔: 흰 점선 클래스 점 / 노랑 클래스인데 도면 흰 표시 5 cm 안 / 그 밖(반사·상자 등).
구간(그 장면 차 위치, v2): 갈림길 A/B, 주차 구역, 횡단보도·흰 가로선(시야 안 도면 흰 표시가 많음), 지그재그, 코너 C1~, 콘 구역(왼쪽 세로 직선 [추정]), 직선.
조향: carnode 를 conf 마다 처음부터 재생. 자율 bag = 기록 짝·복원 시각, 기록 조향 대비 / 수동 bag = 영상마다(촬영+0.076 s), 엔코더 속도.
코너 반대 조향 = 경로 곡률 < −0.6 1/m 인 곳에서 > +0.05 rad.
python conf_track.py BAG -> out/conf_<bag>_frames.csv, out/conf_<bag>_steer.csv, out/conf_<bag>_hz.json"""
import os, sys, time, math, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d as gf
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, cpu_pts as CP, ex_mcap as X

CONF = [0.3, 0.2, 0.1]
tr = MC.tr; YEL, WHT = MC.yel, MC.wht; TW = MC.TW
CORNERS = []
_k = np.abs(tr.k) > 0.4; _e = np.nonzero(np.diff(_k.astype(int)) != 0)[0]
for a, b in zip(_e[::2], _e[1::2]):
    if tr.s[b] - tr.s[a] > 0.2: CORNERS.append((tr.s[a], tr.s[b]))


def zone_of(x, y, h, cam):
    if (y < 1.9) and (1.5 < x < 8.75): return "갈림길A" if y < 0.95 else "갈림길B"
    if 6.7 <= x <= 8.5 and 3.25 <= y <= 4.65: return "주차구역"
    m = (np.abs(WHT[:, 0] - x) < 1.8) & (np.abs(WHT[:, 1] - y) < 1.8)
    if m.any():
        Q = M.to_car(WHT[m], x, y, h); v = cam.visible(Q[:, 0], Q[:, 1])
        if v.sum() > 150: return "횡단보도·흰가로선"
    if 9.15 <= x <= 10.05 and 2.45 <= y <= 4.75: return "지그재그"
    i, e, d = tr.nearest(x, y); s = tr.s[i[0]]
    if d[0] < 0.5:
        for k, (a, b) in enumerate(CORNERS):
            if a - 0.1 <= s <= b + 0.1: return f"코너C{k + 1}"
    if 0.2 <= x <= 1.4 and 1.4 <= y <= 4.6: return "콘구역(왼쪽세로직선,추정)"
    return "직선"


def points(masks, scores, classes, K, D, c):
    t0 = time.perf_counter(); sel = scores >= c
    if not sel.any(): return np.zeros((0, 2)), np.zeros(0, int), time.perf_counter() - t0
    Y = masks[sel & (classes == 0)].any(0) if (sel & (classes == 0)).any() else np.zeros(masks.shape[1:], bool)
    Wm = masks[sel & (classes == 1)].any(0) if (sel & (classes == 1)).any() else np.zeros(masks.shape[1:], bool)
    Mk = Y | Wm; Mk[:180] = False
    v, u = np.nonzero(Mk)
    if len(u) > 300:
        idx = np.linspace(0, len(u) - 1, 300).astype(int); u, v = u[idx], v[idx]
    if not len(u): return np.zeros((0, 2)), np.zeros(0, int), time.perf_counter() - t0
    cl = np.where(Y[v, u], 0, 1)
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    Xg, Yg = CP.ground(K, q[:, 0].astype(float), q[:, 1].astype(float))
    ok = np.isfinite(Xg) & (Xg - 0.30 <= 1.30) & (np.abs(Yg) <= 0.60)
    return np.c_[Xg[ok], Yg[ok]], cl[ok], time.perf_counter() - t0


def main(bag):
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    d = np.load(M.HERE / "bagx" / f"{bag}.npz", allow_pickle=True); K, D = d["K"], d["D"]; cam = M.CamGeom(K)
    po = M.pose_v2(bag); auto = len(d["pts_st"]) > 0
    it = d["img_t"]; off_img = float(np.median(it[:, 0] - it[:, 1]) - 0.0526)
    if auto:
        want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])}
        offp = np.r_[0, np.cumsum(d["pts_n"])]; dtf, _ = MC.fit_dt(d, po, d["pts_st"] + M.capture_offset(d), offp)
    else:
        want = None; dtf = 0.0
    # 엔코더 속도 (0.1 s 창)
    e = d["enc"]; te = e[:, 0]; kk = np.searchsorted(te, te - 0.1)
    ve = (e[:, 3] - e[np.clip(kk, 0, None), 3]) * CN.VEH_SONG2["enc_m_per_count"] / np.maximum(te - te[np.clip(kk, 0, None)], 1e-3)
    # 경로 곡률 (v2 위치)
    pt_ = po["t"]; xs, ys = gf(po["x"], 3), gf(po["y"], 3); ds = np.hypot(np.gradient(xs), np.gradient(ys))
    hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs))); kap = gf(np.nan_to_num(np.where(ds > 0.003, np.gradient(hh) / np.maximum(ds, 1e-3), np.nan)), 2)
    PTS = {c: {} for c in CONF}; rows = []; tms = {c: [] for c in CONF}; stamps = []
    for k, (s, img) in enumerate(X.iter_images(bag, set(want) if want else None)):
        r = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.05, iou=0.5, retina_masks=True, classes=[0, 1])[0]
        if r.masks is None:
            masks = np.zeros((0, 480, 640), bool); scores = np.zeros(0); classes = np.zeros(0, int)
        else:
            masks = r.masks.data.cpu().numpy() > 0.5; scores = r.boxes.conf.cpu().numpy(); classes = r.boxes.cls.cpu().numpy().astype(int)
        tc = s + off_img + dtf
        x, y, h = (float(np.interp(tc, pt_, po[q])) for q in ("x", "y", "h")); inl = float(np.interp(tc, pt_, po["inl"]))
        z = zone_of(x, y, h, cam)
        T, _ = MT.tape_points(img, K, D); Tg = np.unique(np.round(T / 0.01), axis=0) * 0.01 if len(T) else T
        key = want[s] if want else k; stamps.append((key, s))
        for c in CONF:
            P, cl, dt = points(masks, scores, classes, K, D, c); PTS[c][key] = P; tms[c].append(dt)
            rr = dict(bag=bag, key=key, t=tc, x=x, y=y, zone=z, inl=inl, conf=c, n=len(P), v=float(np.interp(tc, te - 0.05, ve)), kap=float(np.interp(tc, pt_, kap)))
            if len(P):
                if len(T):
                    dpt, _ = cKDTree(T).query(P); off = dpt > 0.05
                else:
                    dpt = np.full(len(P), 9.0); off = np.ones(len(P), bool)
                c_ = math.cos(h); s_ = math.sin(h); W = np.c_[x + c_ * P[:, 0] - s_ * P[:, 1], y + s_ * P[:, 0] + c_ * P[:, 1]]
                nearW = TW.query(W)[0] < 0.05
                rr.update(prec2=float(np.mean(dpt < 0.02)), fake=float(off.mean()), fake_white_cls=float(np.mean(off & (cl == 1))),
                          fake_yel_on_white=float(np.mean(off & (cl == 0) & nearW)), fake_other=float(np.mean(off & (cl == 0) & ~nearW)))
            if len(Tg) >= 20:
                rr["recall3"] = float(np.mean(cKDTree(P).query(Tg)[0] < 0.03)) if len(P) else 0.0
            rows.append(rr)
        if k % 500 == 0: print(bag, k, flush=True)
    F = pd.DataFrame(rows); F.to_csv(M.HERE / f"out/conf_{bag}_frames.csv", index=False, encoding="utf-8-sig")
    # 조향 재생
    lf, veh, _ = CN.bag_params(bag); S = []
    if auto:
        st = d["steer"]; P2 = MC.pairs(bag)
        dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
        calls = [(TK[j], d["dbg"][j, 8], int(P2[round(st[j, 0], 6)]), st[j, 1], st[j, 0]) for j in range(len(st)) if round(st[j, 0], 6) in P2]
    else:
        calls = [(s + off_img + 0.076, float(np.interp(s + off_img, te - 0.05, ve)), key, np.nan, s + off_img) for key, s in stamps]
    for c in CONF:
        nd = CN.make_lane_follow(lf, veh)
        for tn, vm, key, rec, tabs in calls:
            S.append(dict(conf=c, t=tabs, rec=rec, rep=CN.step(nd, PTS[c].get(key, np.zeros((0, 2))), tn, vm)[0], v=vm,
                          kap=float(np.interp(tabs + dtf, pt_, kap)), x=float(np.interp(tabs + dtf, pt_, po["x"])), y=float(np.interp(tabs + dtf, pt_, po["y"]))))
    Sd = pd.DataFrame(S); Sd["bag"] = bag; Sd.to_csv(M.HERE / f"out/conf_{bag}_steer.csv", index=False, encoding="utf-8-sig")
    json.dump({str(c): 1.0 / max(np.mean(tms[c]), 1e-6) for c in CONF}, open(M.HERE / f"out/conf_{bag}_hz.json", "w"))
    print(bag, "done", len(F), len(Sd), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
