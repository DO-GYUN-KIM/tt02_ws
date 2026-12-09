"""인식 오류: 차가 실제로 받은 /lane/points (fused 엔진 = 노랑 + 흰 점선, 300점 솎음) vs 도면 선, v2 위치 기준 [측정].
같은 위치·같은 지표 코드로 sim 검출 모델(옛 _detect_emp 흉내 / 새 맞춤 모델)도 계산해 비교.
python det_car.py real          -> out/det_real_frames.csv, out/det_real.json
python det_car.py sim old|new   -> out/det_sim_<m>_frames.csv
"""
import sys, math, json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import mcommon as M

BAGS = ["lane_run_1203_135732", "lane_run_1203_193549", "lane_run_1203_193800"]     # 차선 점(line) + v2 위치(fuse) 둘 다 있는 자율 녹화 (저녁 2개는 loc_run.py 로 위치 계산; 185021 은 LiDAR 위치가 전역으로 (-8, +12) cm·1.5° 어긋난 해에 붙어 제외). 134903 은 위치 맞춤이 나쁨(inlier 중앙 0.41, 검출 3 cm 정밀도 0.22 vs 135732 0.58) -> 제외
OUT = M.HERE / "out"


def truth():
    yel, wht = M.map_points(0.01)
    tr = M.Track()
    Ll = tr.xy + tr.n * tr.dL[:, None]; Rl = tr.xy - tr.n * tr.dR[:, None]
    Pw = np.r_[yel, wht]; kind = np.r_[np.zeros(len(yel), int), np.ones(len(wht), int)]
    dl, _ = cKDTree(Ll).query(Pw); dr, _ = cKDTree(Rl).query(Pw)
    side = np.where((dl < 0.05) & (dl <= dr), 1, np.where(dr < 0.05, -1, 0))
    return Pw, kind, side, tr


def blobs(P, eps=0.04):
    if len(P) == 0:
        return 0
    if len(P) == 1:
        return 1
    pr = cKDTree(P).query_pairs(eps, output_type="ndarray")
    A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))) if len(pr) else coo_matrix((len(P), len(P)))
    return int(connected_components(A, directed=False)[0])


def frame_metrics(D, G, gs, gk):
    """D 검출 점(차 기준), G 시야 안 정답 점, gs 옆(1 왼/-1 오/0 다른), gk 종류(0 노랑/1 흰). 반환 dict"""
    r = dict(ndet=len(D), ntrue=len(G))
    if len(G) == 0:
        return r
    Tg = cKDTree(G)
    if len(D):
        d, j = Tg.query(D); fk = d > 0.10
        r["fp_frac"] = float(fk.mean()); r["fp_blobs"] = blobs(D[fk])
        near = d <= 0.10
        r["err_med"] = float(np.median(d[near])) if near.any() else np.nan
        r["err_p95"] = float(np.percentile(d[near], 95)) if near.sum() >= 5 else np.nan
        r["_err"] = d[near]
        r["wht_frac"] = float((gk[j[near]] == 1).mean()) if near.any() else np.nan
    else:
        r["fp_frac"] = 0.0; r["fp_blobs"] = 0; r["_err"] = np.zeros(0)
    for nm, m in (("L", gs == 1), ("R", gs == -1), ("W", (gs == 0) & (gk == 1)), ("O", (gs == 0) & (gk == 0))):
        if m.sum() >= 10:
            if len(D):
                dd, _ = cKDTree(D).query(G[m]); r[f"rec_{nm}"] = float(np.mean(dd < 0.04))
            else:
                r[f"rec_{nm}"] = 0.0
    return r


def real_frames(bag, Pw, kind, side, tr, dt_search=True):
    d = np.load(M.HERE / "bagx" / f"{bag}.npz")
    cam = M.CamGeom(d["K"])
    po = M.pose_v2(bag)
    off = np.r_[0, np.cumsum(d["pts_n"])]
    tc0 = d["pts_st"] + M.capture_offset(d)

    def at(tq):
        return (np.interp(tq, po["t"], po["x"]), np.interp(tq, po["t"], po["y"]), np.interp(tq, po["t"], po["h"]),
                np.interp(tq, po["t"], po["inl"]), np.interp(tq, po["t"], po["v"]))

    def gt(x, y, h):
        m = (np.abs(Pw[:, 0] - x) < 2.0) & (np.abs(Pw[:, 1] - y) < 2.0)
        Q = M.to_car(Pw[m], x, y, h); vis = cam.visible(Q[:, 0], Q[:, 1])
        return Q[vis], side[m][vis], kind[m][vis]

    best = (0.0, -1)
    if dt_search:          # 촬영 시각 미세 맞춤 (보정 상수 뒤 남은 어긋남): 검출 점 중 정답 3 cm 안 비율 최대
        for dt in np.arange(-0.45, 0.451, 0.03):
            x, y, h, inl, v = at(tc0 + dt); sc = []
            for i in range(0, len(tc0), 4):
                if inl[i] < 0.45 or v[i] < 0.1: continue
                G, _, _ = gt(x[i], y[i], h[i]); D = d["pts_xy"][off[i]:off[i + 1]]
                if len(G) < 10 or len(D) < 10: continue
                dd, _ = cKDTree(G).query(D); sc.append(np.mean(dd < 0.03))
            m_ = float(np.mean(sc)) if sc else 0
            if m_ > best[1]: best = (dt, m_)
    x, y, h, inl, v = at(tc0 + best[0])
    rows = []
    for i in range(len(tc0)):
        if inl[i] < 0.45 or v[i] < 0.1:
            continue
        ii, e, dist = tr.nearest(x[i], y[i]); ii = int(ii[0])
        if dist[0] > 0.4:
            continue
        kap = float(np.mean(tr.k[ii:min(len(tr.k), ii + 40)]))
        fork = (y[i] < 1.9) and (1.5 < x[i] < 8.75)
        G, gs, gk = gt(x[i], y[i], h[i]); D = d["pts_xy"][off[i]:off[i + 1]].astype(float)
        r = frame_metrics(D, G, gs, gk)
        r.update(bag=bag, i=i, t=tc0[i], x=x[i], y=y[i], h=h[i], v=v[i], kap=kap, corner=abs(kap) > 0.4, fork=bool(fork), itr=ii)
        if len(D) >= 15 and len(G) >= 10:
            al = align(D, cKDTree(G)); r.update(al_th=al[0], al_x=al[1], al_y=al[2], al_fit=al[3])
            c_, s_ = math.cos(al[0]), math.sin(al[0]); Da = np.c_[c_ * D[:, 0] - s_ * D[:, 1] + al[1], s_ * D[:, 0] + c_ * D[:, 1] + al[2]]
            dd, jj = cKDTree(G).query(Da); nr = dd <= 0.10
            r["_res"] = dd[nr]                                   # 맞춤 뒤 점 잡음
            r["_fp"] = D[dd > 0.10]                              # 가짜 점 (차 기준, 맞춤 전)
            for nm, sv in (("L", 1), ("R", -1)):                 # 먼 끝 짧음: 그 선 검출 최대 X - 정답 최대 X
                m = gs == sv
                if m.sum() >= 10:
                    q = nr & (gs[jj] == sv)
                    if q.sum() >= 3: r[f"short_{nm}"] = float(D[q, 0].max() - G[m, 0].max())
        rows.append(r)
    return rows, best


def align(D, Gt):
    """프레임 강체 맞춤(|dθ|<=6°, |t|<=0.15 m): 프레임 전체 밀림·회전(위치 오차+카메라 흔들림)과 점 잡음 분리용"""
    Pd = D if len(D) <= 300 else D[:: len(D) // 300 + 1]
    best = (0.0, 0.0, 0.0, -1.0)
    for th in np.radians(np.arange(-6, 6.01, 1.0)):
        c, s = math.cos(th), math.sin(th); Q = np.c_[c * Pd[:, 0] - s * Pd[:, 1], s * Pd[:, 0] + c * Pd[:, 1]]
        t = np.zeros(2)
        for _ in range(6):
            d, i = Gt.query(Q + t); m = d < max(0.03, np.percentile(d, 60))
            if m.sum() < 5: break
            t = np.clip(t + np.mean(Gt.data[i[m]] - (Q[m] + t), axis=0), -0.15, 0.15)
        d, _ = Gt.query(Q + t); f = float(np.mean(d < 0.03))
        if f > best[3]: best = (th, t[0], t[1], f)
    return best


def zone_summary(F):
    out = {}
    for zone, q in (("직선", (~F.corner) & (~F.fork)), ("코너", F.corner & (~F.fork)), ("갈림", F.fork)):
        s = F[q]
        if not len(s): continue
        if zone == "코너":
            ins = np.where(s.kap > 0, s.get("rec_L"), s.get("rec_R")); outs = np.where(s.kap > 0, s.get("rec_R"), s.get("rec_L"))
            a, b = ("안쪽", ins), ("바깥", outs)
        else:
            a, b = ("왼", s.get("rec_L").values), ("오", s.get("rec_R").values)
        err = np.concatenate([e for e in s["_err"] if isinstance(e, np.ndarray) and len(e)]) if "_err" in s else np.zeros(0)
        out[zone] = {"장면": int(len(s)), "가짜점비율": float(s.fp_frac.mean()), "가짜조각/장면": float(s.fp_blobs.mean()),
                     f"놓침_{a[0]}": float(np.nanmean(np.asarray(a[1], float) < 0.2)), f"놓침_{b[0]}": float(np.nanmean(np.asarray(b[1], float) < 0.2)),
                     "놓침_평균": float(np.nanmean(np.r_[np.asarray(a[1], float) < 0.2, np.asarray(b[1], float) < 0.2][np.isfinite(np.r_[np.asarray(a[1], float), np.asarray(b[1], float)])])),
                     "위치오차_중앙cm": 100 * float(np.median(err)) if len(err) else None, "위치오차_95cm": 100 * float(np.percentile(err, 95)) if len(err) else None,
                     "흰선점비율": float(np.nanmean(s.wht_frac)) if "wht_frac" in s else None}
    return out


def main_real():
    Pw, kind, side, tr = truth()
    rows = []; info = {}
    for b in BAGS:
        r, best = real_frames(b, Pw, kind, side, tr); rows += r
        info[b] = dict(dt=best[0], prec3cm=best[1], frames=len(r)); print(b, info[b], flush=True)
    F = pd.DataFrame(rows)
    S = zone_summary(F)
    F.drop(columns=["_err"]).to_csv(OUT / "det_real_frames.csv", index=False, encoding="utf-8-sig")
    F.to_pickle(OUT / "det_real_frames.pkl")
    json.dump(dict(bags=info, zones=S), open(OUT / "det_real.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(S, ensure_ascii=False, indent=1))


def main_sim(model, seed=0, k=None, quiet=False):
    import detmodel as DM
    Pw, kind, side, tr = truth()
    R = pd.read_pickle(OUT / "det_real_frames.pkl")
    rng = np.random.default_rng(seed)
    rows = []
    for b, g in R.groupby("bag", sort=False):
        d = np.load(M.HERE / "bagx" / f"{b}.npz"); cam = M.CamGeom(d["K"])
        det = DM.make(model, cam, Pw, kind, side, tr, rng, k=k)
        tprev = None
        for _, f in g.iterrows():
            dtf = 1 / 30 if tprev is None else max(f.t - tprev, 1e-3); tprev = f.t
            D = det.detect(f.x, f.y, f.h, int(f.itr), dtf)
            m = (np.abs(Pw[:, 0] - f.x) < 2.0) & (np.abs(Pw[:, 1] - f.y) < 2.0)
            Q = M.to_car(Pw[m], f.x, f.y, f.h); vis = cam.visible(Q[:, 0], Q[:, 1])
            r = frame_metrics(D, Q[vis], side[m][vis], kind[m][vis])
            r.update(bag=b, t=f.t, kap=f.kap, corner=f.corner, fork=f.fork); rows.append(r)
    F = pd.DataFrame(rows); S = zone_summary(F)
    if quiet:
        return S
    F.drop(columns=["_err"]).to_csv(OUT / f"det_sim_{model}_frames.csv", index=False, encoding="utf-8-sig")
    json.dump(dict(zones=S), open(OUT / f"det_sim_{model}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(model, json.dumps(S, ensure_ascii=False, indent=1))
    return S


if __name__ == "__main__":
    if sys.argv[1] == "real":
        main_real()
    else:
        main_sim(sys.argv[2])
