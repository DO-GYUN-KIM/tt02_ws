"""17절(고친 방법): 도면 대신 '그 영상의 실제 노란 테이프'를 정답으로.
테이프 정답 = 학습 모델과 무관한 색 규칙: 왜곡 보정 영상, H 15~40, S ≥ 35, V ≥ 120, 180행 아래, 60 px 미만 조각 버림
  (근거: 193549 영상에서 테이프 H 22~27·S 45~69·V 131~249, 바닥 매트 H 120·S 12~21 [측정]; 흰 점선·흰 바닥은 S < 30 이라 빠짐)
점 지표(장면마다, 바닥 좌표): 차 점 중 테이프 2 cm 안 비율(정밀도), 테이프 중 차 점 3 cm 안 비율(재현율), 테이프 5 cm 밖 차 점 비율(가짜), 보이는 거리 차.
판정: 같은 노드를 (1) 기록 점 (2) 테이프 점(같은 300점 솎음) 으로 처음부터 재생 -> 문제 순간이 (2) 에서 사라지면 '마스크 탓', 남으면 '추적기·제어 탓'.
python mask_tape.py BAG1,BAG2 -> out/mask_tape_frames.csv, out/mask_tape_moments.csv"""
import sys, math
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from rosbags.highlevel import AnyReader
import mcommon as M, carnode as CN, kf_dt, ex_bag as E, mask_c1 as MC, cpu_pts as CP

HSV = dict(h0=15, h1=40, s0=35, v0=120, roi=180, amin=60)


def tape_points(raw, K, D=None):
    """색 규칙은 원본(왜곡 보정 전) 영상에 -> 픽셀 점만 왜곡 보정 (차 노드와 같은 순서; 왜곡 보정 영상은 가장자리가 잘려
    차 가까운 오른쪽 선이 빠지는 문제를 1차에서 확인함)"""
    hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV); H, S, V = cv2.split(hsv)
    m = ((H >= HSV["h0"]) & (H <= HSV["h1"]) & (S >= HSV["s0"]) & (V >= HSV["v0"])).astype(np.uint8); m[:HSV["roi"]] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < HSV["amin"]: m[lab == k] = 0
    v, u = np.nonzero(m)
    if D is not None and len(u):
        q = cv2.undistortPoints(np.c_[u, v].astype(np.float32).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2); u, v = q[:, 0], q[:, 1]
    X, Y = CP.ground(K, u.astype(float), v.astype(float))
    ok = np.isfinite(X) & (X - 0.30 <= 1.30) & (np.abs(Y) <= 0.60)
    return np.c_[X[ok], Y[ok]], ok.sum()


def sub300(P):
    if len(P) > 300:
        P = P[np.linspace(0, len(P) - 1, 300).astype(int)]
    return P


def main(bags):
    FR, MOM = [], []
    for bag in bags:
        d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag)
        off = np.r_[0, np.cumsum(d["pts_n"])]; tc0 = d["pts_st"] + M.capture_offset(d)
        dtf, _ = MC.fit_dt(d, po, tc0, off)
        K = d["K"]; maps = cv2.initUndistortRectifyMap(K, d["D"], None, K, (640, 480), cv2.CV_16SC2)
        want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])}; TP = {}
        import ex_mcap as X
        for st_, img in X.iter_images(bag, set(want)):
            TP[want[st_]] = tape_points(img, K, d["D"])[0]
        print(bag, "테이프 장면", len(TP), "/", len(want), flush=True)
        cap_s = lambda i: float(MC.tr.s[MC.tr.nearest(np.interp(tc0[i] + dtf, po["t"], po["x"]), np.interp(tc0[i] + dtf, po["t"], po["y"]))[0][0]])
        for i, T in TP.items():
            s = cap_s(i); z = MC.zone(s)
            if z is None: continue
            P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
            r = dict(bag=bag, i=i, s=s, zone=z, n_car=len(P), n_tape=len(T))
            if len(T) >= 20 and len(P):
                dpt, _ = cKDTree(T).query(P); Tg = np.unique(np.round(T / 0.01), axis=0) * 0.01; dtp, _ = cKDTree(P).query(Tg)
                r.update(prec2=float(np.mean(dpt < 0.02)), fake5=float(np.mean(dpt > 0.05)), recall3=float(np.mean(dtp < 0.03)),
                         far_car=float(P[dpt < 0.02, 0].max()) if (dpt < 0.02).any() else 0.0, far_tape=float(T[:, 0].max()))
            FR.append(r)
        # 재생
        st = d["steer"]; P2 = MC.pairs(bag)
        dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
        plist = [(j, int(P2[round(st[j, 0], 6)])) for j in range(len(st)) if round(st[j, 0], 6) in P2]
        res = {}
        for src in ("rec", "tape"):
            lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh); out = {}
            for j, i in plist:
                P = d["pts_xy"][off[i]:off[i + 1]].astype(float) if src == "rec" else sub300(TP.get(i, np.zeros((0, 2))))
                out[j] = CN.step(nd, P, TK[j], d["dbg"][j, 8])[0]
            res[src] = out
        mn = 9.0; fr = {f["i"]: f for f in FR if f["bag"] == bag}
        for j, i in plist:
            s = cap_s(i); v = st[j, 1]
            if 7.0 <= s <= 9.0: mn = min(mn, v)
            kind = None
            if 7.2 <= s < 8.0 and v > 0.05: kind = "A 입구 좌조향"
            elif 7.75 <= s < 8.3 and v > -0.25: kind = "B 늦은 최대"
            elif 8.3 <= s < 8.9 and mn < -0.30 and v > -0.20: kind = "C 코너 중 풀림"
            if kind is None: continue
            test = {"A 입구 좌조향": lambda u: u > 0.05, "B 늦은 최대": lambda u: u > -0.25, "C 코너 중 풀림": lambda u: u > -0.20}[kind]
            rr, rt = res["rec"][j], res["tape"][j]; f = fr.get(i, {})
            verdict = "재현 안 됨" if not test(rr) else ("마스크 탓" if not test(rt) else "추적기·제어 탓")
            MOM.append(dict(bag=bag, j=j, s=round(s, 2), kind=kind, rec=round(v, 3), replay_rec=round(rr, 3), replay_tape=round(rt, 3), verdict=verdict,
                            prec2=f.get("prec2"), recall3=f.get("recall3"), fake5=f.get("fake5"), far_car=f.get("far_car"), far_tape=f.get("far_tape"), pidx=i))
    F = pd.DataFrame(FR); Mo = pd.DataFrame(MOM)
    F.to_csv(M.HERE / f"out/mask_tape_frames{__import__('os').environ.get('OUT_TAG', '')}.csv", index=False, encoding="utf-8-sig"); Mo.to_csv(M.HERE / f"out/mask_tape_moments{__import__('os').environ.get('OUT_TAG', '')}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(F.groupby(["bag", "zone"]).agg(n=("i", "size"), 정밀도2cm=("prec2", "mean"), 재현율3cm=("recall3", "mean"), 가짜5cm=("fake5", "mean"),
                                         차보임m=("far_car", "median"), 테이프보임m=("far_tape", "median")).round(2).to_string())
    if len(Mo):
        r = Mo[Mo.verdict != "재현 안 됨"]; print(pd.crosstab(r.kind, r.verdict, margins=True).to_string())


if __name__ == "__main__":
    main(sys.argv[1].split(","))
