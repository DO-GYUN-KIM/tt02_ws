"""17절: 첫 코너(C1)에서 차선 마스크(/lane/points) 품질 + 문제 순간이 마스크 탓인지 추적기·제어 탓인지.
구간(도면 경로 s): 진입 직선 마지막 1 m [6.62, 7.62) / 코너 진입 [7.62, 8.0) / 코너 중간 [8.0, 8.5) / 출구 [8.5, 9.1].
점 지표 (v2 위치, 도면 선): 노란 선 3 cm 안 비율, 흰 선 3 cm 안 비율(흰 점선 섞임), 아무 선에서 10 cm 밖 비율(가짜), 차로 왼/오 선 놓침(재현율 < 0.2), 보이는 거리.
문제 순간 (기록 steer_rad, 그 순간 위치 s):
  A 입구 좌조향: s 7.2~8.0, 조향 > +0.05 rad
  B 늦은 최대: s 7.75~8.3, 조향 > −0.25 rad (최대 −0.343 에 못 미침)
  C 코너 중 풀림: s 8.3~8.9, 앞에서 −0.30 아래까지 갔다가 지금 > −0.20
판정: 같은 노드(carnode, 그 bag 설정, 복원 콜백 시각, 기록 v_enc)를 (1) 기록 점, (2) 정답 점(도면 노란 선, 실제 위치·시야, 300점) 으로 처음부터 재생.
  문제 순간에 (1) 이 문제를 재현하고 (2) 에서 사라지면 '마스크 탓', (2) 에서도 남으면 '추적기·제어 탓', (1) 이 재현 못 하면 '재현 안 됨'.
python mask_c1.py -> out/mask_c1_frames.csv, out/mask_c1_zone.csv, out/mask_c1_moments.csv"""
import math
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
import mcommon as M, carnode as CN, kf_dt, detmodel as DM, json

BAGS = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_185021",
        "lane_run_1203_193549", "lane_run_1203_193800"]
FLAG = {"lane_run_1203_185021": "위치 의심(전역 어긋남)", "lane_run_1203_135732": "C1 위치 끊김(inlier 34%)", "lane_run_1203_135108_area": "영역(area) 점",
        "lane_run_1203_184353": "위치=코너 분석 스레드 것, 카메라 교차확인 이번에 함", "lane_run_1203_184500": "위치=코너 분석 스레드 것"}
ZONES = [("진입직선1m", 6.62, 7.62), ("코너진입", 7.62, 8.0), ("코너중간", 8.0, 8.5), ("출구", 8.5, 9.1)]
tr = M.Track()
yel, wht = M.map_points(0.01); TY = cKDTree(yel); TW = cKDTree(wht)
Ll = tr.xy + tr.n * tr.dL[:, None]; Rl = tr.xy - tr.n * tr.dR[:, None]
dl, _ = cKDTree(Ll).query(yel); dr, _ = cKDTree(Rl).query(yel)
YSIDE = np.where((dl < 0.05) & (dl <= dr), 1, np.where(dr < 0.05, -1, 0))


def zone(s):
    for nm, a, b in ZONES:
        if a <= s < b: return nm
    return None


def pairs(bag):
    for f in ("ol_car_bag_kf.csv", "ol_car_bag_kf_c1.csv"):
        K = pd.read_csv(M.HERE / "out" / f); K = K[K.bag == bag]
        if len(K): return dict(zip(np.round(K.t.values, 6), K.pidx.values))
    return {}


def fit_dt(d, po, tc0, off):
    best = (0.0, -1)
    for dt in np.arange(-0.15, 0.2, 0.03):
        sc = []
        for i in range(0, len(tc0), 4):
            t = tc0[i] + dt
            if t < po["t"][0] or t > po["t"][-1]: continue
            x, y, h = (np.interp(t, po["t"], po[k]) for k in ("x", "y", "h"))
            P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
            if len(P) < 10: continue
            c, s_ = math.cos(h), math.sin(h); W = np.c_[x + c * P[:, 0] - s_ * P[:, 1], y + s_ * P[:, 0] + c * P[:, 1]]
            dd = np.minimum(TY.query(W)[0], TW.query(W)[0]); sc.append(np.mean(dd < 0.03))
        if sc and np.mean(sc) > best[1]: best = (float(dt), float(np.mean(sc)))
    return best


def truth_pts(cam, x, y, h, rng):
    m = (np.abs(yel[:, 0] - x) < 2.0) & (np.abs(yel[:, 1] - y) < 2.0)
    Q = M.to_car(yel[m], x, y, h); Q = Q[cam.visible(Q[:, 0], Q[:, 1])]
    if len(Q) > 300:
        w = DM.pix_weight(cam, Q[:, 0], Q[:, 1]); Q = Q[rng.choice(len(Q), 300, replace=False, p=w / w.sum())]
    return Q


def frame_metrics(W, Pc, x, y, h, cam):
    dy, _ = TY.query(W); dw, _ = TW.query(W)
    r = dict(n=len(W), yel3=float(np.mean(dy < 0.03)), wht3=float(np.mean((dw < 0.03) & (dy >= 0.03))), far10=float(np.mean(np.minimum(dy, dw) > 0.10)))
    m = (np.abs(yel[:, 0] - x) < 2.0) & (np.abs(yel[:, 1] - y) < 2.0)
    G = M.to_car(yel[m], x, y, h); sd = YSIDE[m]; vis = cam.visible(G[:, 0], G[:, 1]); G, sd = G[vis], sd[vis]
    near = dy < 0.03
    for nm, sv in (("L", 1), ("R", -1)):
        g = G[sd == sv]
        if len(g) >= 10:
            dd, _ = cKDTree(Pc).query(g) if len(Pc) else (np.full(len(g), 9.0), None)
            r[f"rec_{nm}"] = float(np.mean(dd < 0.04)); r[f"true_far_{nm}"] = float(g[:, 0].max())
            # 이 선에 붙은 검출 점의 가장 먼 거리
            if len(Pc):
                d2, _ = cKDTree(g).query(Pc); q = d2 < 0.03
                r[f"seen_far_{nm}"] = float(Pc[q, 0].max()) if q.any() else 0.0
    return r


def replay(bag, d, src, cap_pose, cam, TK, pidx_list):
    lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh); rng = np.random.default_rng(0)
    off = np.r_[0, np.cumsum(d["pts_n"])]; out = {}
    for j, i in pidx_list:
        if src == "rec":
            P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
        else:
            x, y, h = cap_pose(i); P = truth_pts(cam, x, y, h, rng)
        dc, _, db = CN.step(nd, P, TK[j], d["dbg"][j, 8])
        out[j] = (dc, db[6])
    return out


def main():
    FR, MOM = [], []
    for bag in BAGS:
        d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag); cam = M.CamGeom(d["K"])
        off = np.r_[0, np.cumsum(d["pts_n"])]; tc0 = d["pts_st"] + M.capture_offset(d)
        dtf, prec = fit_dt(d, po, tc0, off)
        cap_pose = lambda i: tuple(float(np.interp(tc0[i] + dtf, po["t"], po[k])) for k in ("x", "y", "h"))
        # 1) 프레임 지표
        for i in range(len(tc0)):
            t = tc0[i] + dtf
            if t < po["t"][0] or t > po["t"][-1]: continue
            x, y, h = cap_pose(i); ii, _, _ = tr.nearest(x, y); s = float(tr.s[ii[0]]); z = zone(s)
            if z is None: continue
            inl = float(np.interp(t, po["t"], po["inl"]))
            Pc = d["pts_xy"][off[i]:off[i + 1]].astype(float); c, s_ = math.cos(h), math.sin(h)
            W = np.c_[x + c * Pc[:, 0] - s_ * Pc[:, 1], y + s_ * Pc[:, 0] + c * Pc[:, 1]]
            r = frame_metrics(W, Pc, x, y, h, cam) if len(W) else dict(n=0)
            r.update(bag=bag, i=i, s=s, zone=z, inl=inl); FR.append(r)
        # 2) 문제 순간 + 재생 두 가지
        st = d["steer"]; dbg = d["dbg"]; P2 = pairs(bag)
        dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
        plist = [(j, int(P2[round(st[j, 0], 6)])) for j in range(len(st)) if round(st[j, 0], 6) in P2]
        RR = replay(bag, d, "rec", cap_pose, cam, TK, plist); RT = replay(bag, d, "truth", cap_pose, cam, TK, plist)
        sj = {}
        for j, i in plist:
            x, y, h = cap_pose(i); ii, _, _ = tr.nearest(x, y); sj[j] = float(tr.s[ii[0]])
        mn = 9.0
        for j, i in plist:
            s = sj[j]; v = st[j, 1]
            if 7.0 <= s <= 9.0: mn = min(mn, v)
            kind = None
            if 7.2 <= s < 8.0 and v > 0.05: kind = "A 입구 좌조향"
            elif 7.75 <= s < 8.3 and v > -0.25: kind = "B 늦은 최대"
            elif 8.3 <= s < 8.9 and mn < -0.30 and v > -0.20: kind = "C 코너 중 풀림"
            if kind is None: continue
            rr, rt = RR[j][0], RT[j][0]
            test = {"A 입구 좌조향": lambda u: u > 0.05, "B 늦은 최대": lambda u: u > -0.25, "C 코너 중 풀림": lambda u: u > -0.20}[kind]
            k = next((k for k, f in enumerate(FR) if f["bag"] == bag and f["i"] == i), None)
            fm = FR[k] if k is not None else {}
            bad = (fm.get("yel3", 1) < 0.5) or (fm.get("far10", 0) > 0.2) or (fm.get("rec_L", 1) < 0.2) or (fm.get("rec_R", 1) < 0.2)
            verdict = "재현 안 됨" if not test(rr) else ("마스크 탓" if not test(rt) else "추적기·제어 탓")
            MOM.append(dict(bag=bag, j=j, s=round(s, 2), kind=kind, rec=round(v, 3), replay_rec=round(rr, 3), replay_truth=round(rt, 3),
                            verdict=verdict, mask_bad=bool(bad), yel3=fm.get("yel3"), far10=fm.get("far10"), rec_L=fm.get("rec_L"), rec_R=fm.get("rec_R"), pidx=i))
        print(bag, "dt", round(dtf, 2), "3cm", round(prec, 2), "문제 순간", sum(1 for m_ in MOM if m_["bag"] == bag), flush=True)
    F = pd.DataFrame(FR); F.to_csv(M.HERE / "out/mask_c1_frames.csv", index=False, encoding="utf-8-sig")
    Mo = pd.DataFrame(MOM); Mo.to_csv(M.HERE / "out/mask_c1_moments.csv", index=False, encoding="utf-8-sig")
    Z = F.groupby(["bag", "zone"]).agg(n=("i", "size"), 노랑3cm=("yel3", "mean"), 흰선=("wht3", "mean"), 가짜10cm=("far10", "mean"),
                                        왼놓침=("rec_L", lambda r: np.nanmean(r < 0.2)), 오놓침=("rec_R", lambda r: np.nanmean(r < 0.2)),
                                        왼보임m=("seen_far_L", "median"), 왼정답m=("true_far_L", "median"), 오보임m=("seen_far_R", "median"), 오정답m=("true_far_R", "median"), inl=("inl", "mean")).reset_index()
    Z.to_csv(M.HERE / "out/mask_c1_zone.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(Z.round(2).to_string())
    if len(Mo):
        print(Mo.groupby(["kind", "verdict"]).size().to_string()); print(pd.crosstab(Mo.verdict, Mo.mask_bad).to_string())


if __name__ == "__main__":
    main()
