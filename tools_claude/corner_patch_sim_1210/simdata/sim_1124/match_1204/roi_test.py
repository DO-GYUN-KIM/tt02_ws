"""18절: 먼 선 놓침 대책을 재생 틀로 미리 확인 (학교컴 CPU, seg_v4 .pt = 차 fused 엔진과 같은 가중치).
변형 = (conf, 관심영역 시작 행 R(원본 영상), x_max(카메라 앞 m)). 기준 = (0.3, 180, 1.30) = 지금 차.
장면마다 conf 0.05 로 한 번 돌려 인스턴스별 마스크·점수를 얻고, 변형마다 점수 ≥ conf 인 마스크 합 -> R 행 아래 -> 행 순서 300점 솎음
-> 점만 왜곡 보정 -> 바닥 투영 -> x_max·y_max 자름 (lane_points_node 와 같은 순서).
지표(테이프 정답 = 색 규칙, R 140·x_max 2.0 로 넓게): 먼 테이프(뒷축 앞 1.15~1.60 m) 재현율, 1.60 m 넘는 테이프 재현율, 가짜(테이프 5 cm 밖) 비율, 정밀도.
재생: 그 bag 전체를 변형 점으로 carnode 재생 -> 17절 '입구 좌조향' 장면(마스크 탓 판정)이 고쳐지는 수(재생 조향 ≤ +0.05).
python roi_test.py BAG  -> out/roi_<bag>.csv (장면 지표), out/roi_<bag>_fix.csv"""
import os, sys, time, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, cpu_pts as CP, ex_mcap as X

VAR = [("기준 0.3/180/1.30", 0.3, 180, 1.30), ("행170", 0.3, 170, 1.30), ("행160", 0.3, 160, 1.30), ("행150", 0.3, 150, 1.30),
       ("행150+x1.6", 0.3, 150, 1.60), ("행150+x2.0", 0.3, 150, 2.00), ("conf0.2", 0.2, 180, 1.30), ("conf0.1", 0.1, 180, 1.30),
       ("conf0.1+행150+x1.6", 0.1, 150, 1.60)]


def pts_from(masks, scores, K, D, c, R, xmax):
    sel = scores >= c
    if not sel.any(): return np.zeros((0, 2)), 0.0
    t0 = time.perf_counter()
    Mk = masks[sel].any(0); Mk[:R] = False
    v, u = np.nonzero(Mk)
    if len(u) > 300:
        idx = np.linspace(0, len(u) - 1, 300).astype(int); u, v = u[idx], v[idx]
    if not len(u): return np.zeros((0, 2)), time.perf_counter() - t0
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    Xg, Yg = CP.ground(K, q[:, 0].astype(float), q[:, 1].astype(float))
    ok = np.isfinite(Xg) & (Xg - 0.30 <= xmax) & (np.abs(Yg) <= 0.60)
    return np.c_[Xg[ok], Yg[ok]], time.perf_counter() - t0


def tape_wide(img, K, D):
    old = dict(MT.HSV); MT.HSV["roi"] = 140
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv); h_ = MT.HSV
    m = ((H >= h_["h0"]) & (H <= h_["h1"]) & (S >= h_["s0"]) & (V >= h_["v0"])).astype(np.uint8); m[:140] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < h_["amin"]: m[lab == k] = 0
    MT.HSV.update(old)
    v, u = np.nonzero(m)
    if not len(u): return np.zeros((0, 2))
    q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    Xg, Yg = CP.ground(K, q[:, 0].astype(float), q[:, 1].astype(float))
    ok = np.isfinite(Xg) & (Xg - 0.30 <= 2.0) & (np.abs(Yg) <= 0.60)
    return np.c_[Xg[ok], Yg[ok]]


def main(bag):
    from ultralytics import YOLO
    seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt"))
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); K, D = d["K"], d["D"]; po = M.pose_v2(bag)
    off = np.r_[0, np.cumsum(d["pts_n"])]; tc0 = d["pts_st"] + M.capture_offset(d); dtf, _ = MC.fit_dt(d, po, tc0, off)
    want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])}
    PV = {v[0]: {} for v in VAR}; rows = []; tms = {v[0]: [] for v in VAR}; tinf = []
    for s, img in X.iter_images(bag, set(want)):
        i = want[s]
        t0 = time.perf_counter()
        r = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.05, iou=0.5, retina_masks=True, classes=[0, 1])[0]
        tinf.append(time.perf_counter() - t0)
        if r.masks is None:
            masks = np.zeros((0, 480, 640), bool); scores = np.zeros(0)
        else:
            masks = r.masks.data.cpu().numpy() > 0.5; scores = r.boxes.conf.cpu().numpy()
        x, y, h = (float(np.interp(tc0[i] + dtf, po["t"], po[k])) for k in ("x", "y", "h"))
        sp = float(MC.tr.s[MC.tr.nearest(x, y)[0][0]])
        zone = MC.zone(sp) or ("직선" if 2.5 <= sp < 6.62 else None)
        T = tape_wide(img, K, D) if zone else None
        for name, c, R, xm in VAR:
            P, dt = pts_from(masks, scores, K, D, c, R, xm); PV[name][i] = P; tms[name].append(dt)
            if zone and T is not None and len(T) >= 20:
                rr = dict(bag=bag, i=i, s=sp, zone=zone, var=name, n=len(P))
                if len(P):
                    dpt, _ = cKDTree(T).query(P); rr.update(prec2=float(np.mean(dpt < 0.02)), fake5=float(np.mean(dpt > 0.05)))
                for nm, a, b in (("far", 1.15, 1.60), ("vfar", 1.60, 2.30)):
                    Tg = T[(T[:, 0] >= a) & (T[:, 0] < b)]
                    if len(Tg) >= 10:
                        rr[f"rec_{nm}"] = float(np.mean(cKDTree(P).query(Tg)[0] < 0.03)) if len(P) else 0.0
                rows.append(rr)
        if len(PV[VAR[0][0]]) % 200 == 0: print(bag, len(PV[VAR[0][0]]), flush=True)
    F = pd.DataFrame(rows); F.to_csv(M.HERE / f"out/roi_{bag}.csv", index=False, encoding="utf-8-sig")
    # 재생
    st = d["steer"]; P2 = MC.pairs(bag)
    dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    plist = [(j, int(P2[round(st[j, 0], 6)])) for j in range(len(st)) if round(st[j, 0], 6) in P2]
    Mo = pd.concat([pd.read_csv(M.HERE / f) for f in ("out/mask_tape_moments.csv", "out/mask_tape_moments_1843.csv") if (M.HERE / f).exists()])
    A = Mo[(Mo.bag == bag) & (Mo.kind == "A 입구 좌조향") & (Mo.verdict != "재현 안 됨")]
    Aj = set(A.j.astype(int))
    fix = []
    for name, *_ in VAR:
        lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh); out = {}
        for j, i in plist:
            out[j] = CN.step(nd, PV[name].get(i, np.zeros((0, 2))), TK[j], d["dbg"][j, 8])[0]
        left = [j for j in Aj if j in out and out[j] > 0.05]
        # 전체 입구 구간(s 7.2~8.0) 좌조향 장면 수 (기록 짝 기준 위치)
        fix.append(dict(bag=bag, var=name, A장면=len(Aj), A남음=len(left), A고침=len(Aj) - len(left),
                        후처리Hz=1.0 / max(np.mean(tms[name]), 1e-6)))
    Fx = pd.DataFrame(fix); Fx.to_csv(M.HERE / f"out/roi_{bag}_fix.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(F.groupby(["zone", "var"]).agg(n=("i", "size"), 먼재현=("rec_far", "mean"), 아주먼재현=("rec_vfar", "mean"), 가짜=("fake5", "mean"), 정밀=("prec2", "mean")).round(3).to_string())
    print(Fx.round(1).to_string()); print("CPU 추론 Hz %.1f (학교컴 CPU, Jetson 아님)" % (1 / np.mean(tinf)))


if __name__ == "__main__":
    main(sys.argv[1])
