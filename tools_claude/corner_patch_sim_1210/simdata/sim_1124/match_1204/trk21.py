"""21절: 진입 직전 왼쪽 조향(A)·늦은 최대 조향(B) 장면이 '평행·기억 폭 가정' 때문인지.
당시 차 추적기 = perline (rosout·lane_test.yaml, 8 bag 모두). perline 은 두 선을 따로 맞추지만,
한 선이 안 받아들여지면 다른 선을 '기억 폭 w'(EMA, 0.45~0.80)만큼 평행 이동한 가상 선으로 대신하고, 두 선이 함께 보이는 범위 밖 가운데선도 그 폭/2 로 만듦.
장면별: 실제 차로 폭(색 규칙 테이프, 뒷축 앞 0.5~0.9 m 에서 왼/오 무리 간격), 추적기 기억 폭 w, 추적기 두 선 간격, 가상 선 여부,
실제 안쪽(오른) 테이프 곡률 vs 추적기 오른선 곡률.
재생: 학교컴 CPU 점 conf 0.3/0.2/0.1 x 추적기 perline(당시) / old(lane_core 고정 폭 0.52, 12-02 까지) -> 문제 장면 고침 수.
python trk21.py BAG,...  -> out/trk21_<bag>.csv, out/trk21_pts_<bag>.npz(점 캐시)"""
import os, sys, math
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np, pandas as pd, cv2
import mcommon as M, carnode as CN, kf_dt, mask_c1 as MC, mask_tape as MT, conf_track as CT, ex_mcap as X

CONF = [0.3, 0.2, 0.1]


def tape_geom(T):
    """테이프 점 -> (실제 폭, 오른(안쪽) 선 곡률, 왼 선 곡률). 가까운 띠 x 0.5~0.9 에서 옆 위치 최대 간격으로 왼/오 나눔"""
    out = dict(w_true=np.nan, k_right=np.nan, k_left=np.nan)
    if len(T) < 30: return out
    near = T[(T[:, 0] > 0.5) & (T[:, 0] < 0.9)]
    if len(near) < 20: return out
    ys = np.sort(near[:, 1]); g = np.diff(ys); j = int(np.argmax(g))
    if g[j] < 0.15: return out
    cut = 0.5 * (ys[j] + ys[j + 1])
    L = T[T[:, 1] > cut]; R = T[T[:, 1] <= cut]
    nl = near[near[:, 1] > cut]; nr = near[near[:, 1] <= cut]
    out["w_true"] = float(np.median(nl[:, 1]) - np.median(nr[:, 1]))
    for nm, Q in (("k_right", R), ("k_left", L)):
        Q = Q[(Q[:, 0] > 0.4) & (Q[:, 0] < 1.5)]
        if len(Q) >= 30 and np.ptp(Q[:, 0]) > 0.3:
            c, b, a = np.polyfit(Q[:, 0], Q[:, 1], 2); out[nm] = float(2 * c / (1 + b * b) ** 1.5)
    return out


def est_state(nd):
    e = nd.F.est; r = dict(mode=e.mode)
    if hasattr(e, "L"):
        r["w_mem"] = float(e.w)
        if e.L is not None and e.R is not None:
            r["w_trk"] = float(e._width(e.L, e.R)); r["kL_trk"] = float(e.L[2]); r["kR_trk"] = float(e.R[2])
            r["virtL"] = bool(e.endL <= 0.0); r["virtR"] = bool(e.endR <= 0.0)
    else:
        r["w_mem"] = float(e.w)
    r["k_ctr"] = float(e.m.p[2])
    return r


def main(bag):
    from ultralytics import YOLO
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); K, D = d["K"], d["D"]
    want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"])}
    cache = M.HERE / f"out/trk21_pts_{bag}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); PTS = z["PTS"].item(); TG = z["TG"].item()
    else:
        seg = YOLO(str(M.P / "label_1124/runs/seg_v4_e60/weights/best.pt")); PTS = {c: {} for c in CONF}; TG = {}
        for s, img in X.iter_images(bag, set(want)):
            i = want[s]
            r = seg.predict(img, device="cpu", verbose=False, imgsz=640, conf=0.05, iou=0.5, retina_masks=True, classes=[0, 1])[0]
            if r.masks is None:
                ms = np.zeros((0, 480, 640), bool); sc = np.zeros(0); cl = np.zeros(0, int)
            else:
                ms = r.masks.data.cpu().numpy() > 0.5; sc = r.boxes.conf.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
            for c in CONF:
                PTS[c][i] = CT.points(ms, sc, cl, K, D, c)[0].astype(np.float32)
            TG[i] = tape_geom(MT.tape_points(img, K, D)[0])
        np.savez(cache, PTS=np.array(PTS, dtype=object), TG=np.array(TG, dtype=object))
    st = d["steer"]; P2 = MC.pairs(bag); dbg = d["dbg"]
    dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]; TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    plist = [(j, int(P2[round(st[j, 0], 6)])) for j in range(len(st)) if round(st[j, 0], 6) in P2]
    Mo = pd.concat([pd.read_csv(M.HERE / f) for f in ("out/mask_tape_moments.csv", "out/mask_tape_moments_1843.csv")])
    Mo = Mo[(Mo.bag == bag) & (Mo.verdict != "재현 안 됨") & Mo.kind.isin(["A 입구 좌조향", "B 늦은 최대"])]
    J = {int(j): (k, float(s_), v) for j, k, s_, v in zip(Mo.j, Mo.kind, Mo.s, Mo.verdict)}
    rows = {j: dict(bag=bag, j=j, kind=k, s=s_, verdict17=v, rec=float(st[j, 1]), **TG.get(dict(plist).get(j, -1), {})) for j, (k, s_, v) in J.items()}
    for trk in ("perline", "old"):
        for c in CONF:
            lf, veh, _ = CN.bag_params(bag); lf = dict(lf); lf["tracker"] = trk; nd = CN.make_lane_follow(lf, veh)
            for j, i in plist:
                dc = CN.step(nd, PTS[c].get(i, np.zeros((0, 2))), TK[j], dbg[j, 8])[0]
                if j in rows:
                    rows[j][f"steer_{trk}_{c}"] = float(dc)
                    if c == 0.3:
                        for kk, vv in est_state(nd).items(): rows[j][f"{trk}_{kk}"] = vv
    R = pd.DataFrame(list(rows.values())); R.to_csv(M.HERE / f"out/trk21_{bag}.csv", index=False, encoding="utf-8-sig")
    print(bag, len(R), flush=True)


if __name__ == "__main__":
    for b in sys.argv[1].split(","):
        main(b)
