"""12-01: 11-24 사람 경로를 시뮬에 넣어 비교 (결과는 모두 [시뮬]).
  1) 사람 경로(6회)를 도면 좌표로 옮겨 시뮬 트랙(track_H_<run>.npz)으로 만든다. 사람 경로가 도면 선 안에 있었는지도 잰다.
  2) 지도 따라가기(MAP_ALL, 위치를 정확히 안다고 가정): 사람 경로 vs 도면 차로 가운데(B) -> 길 모양만의 차이
  3) 카메라 따라가기: B(코너 안쪽 붙기)를 사람 값(안쪽 선에서 거리)으로 바꾼 것
  python human_sim.py build|map|cam
"""
import sys, os, math, json, csv, pathlib, time
from multiprocessing import Pool
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_corner as RC
import world
SIM = RC.SIM
HUM = HERE.parent / "human_1201" / "out"
AN = SIM.parent / "tt02_bags_1124" / "analysis_1124"
RUNS = ["run_lo_1_142502", "run_lo_2_142730", "run_lo_3_143031", "run_hi_1_143217", "run_hi_2_143313", "run_hi_3_143603"]
CAR_HALF = 0.105; LINE_HALF = 0.01


def track_fns():
    src = open(SIM / "scripts" / "track.py", encoding="utf-8").read().split('if __name__ == "__main__":')[0]
    src = src.replace("W = pathlib.Path(__file__).resolve().parents[1]", f"W = pathlib.Path(r'{SIM}')")
    g = {}; exec(src, g); return g


_DT = None
def _dtree():
    global _DT
    if _DT is None:
        from scipy.spatial import cKDTree
        mm = np.load(SIM / "out" / "map_masks.npz"); yel = mm["yel"]; res = float(mm["res"])
        r_, c_ = np.nonzero(yel); D = np.c_[(c_ + 0.5) * res, 6.0 - (r_ + 0.5) * res][::2]
        _DT = (D, cKDTree(D))
    return _DT


def drift_fix(P, Mr, win=1.0, half=1.0, trim=0.05, it=20):
    """경로 점마다: 근처(half) 런 노란선을 도면에 맞춘 작은 강체 변환(창 가운데 기준)을 구해 적용. 창 win 간격, 사이는 보간."""
    from scipy.spatial import cKDTree
    D, Dt = _dtree()
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    cs = np.arange(0, s[-1] + win, win)
    T = []
    for c0 in cs:
        i = int(np.argmin(np.abs(s - c0))); ctr = P[i]
        A0 = Mr[np.all(np.abs(Mr - ctr) < half, 1)] - ctr
        th, tx, ty = 0.0, 0.0, 0.0
        if len(A0) > 80:
            for _ in range(it):
                c, sn = math.cos(th), math.sin(th)
                A = np.c_[c * A0[:, 0] - sn * A0[:, 1] + tx, sn * A0[:, 0] + c * A0[:, 1] + ty] + ctr
                d, j = Dt.query(A); ok = d < trim
                if ok.sum() < 40: th, tx, ty = 0.0, 0.0, 0.0; break
                a = A0[ok]; b = D[j[ok]] - ctr; ma, mb = a.mean(0), b.mean(0)
                H = (a - ma).T @ (b - mb); U, S_, Vt = np.linalg.svd(H); Rm = Vt.T @ U.T
                if np.linalg.det(Rm) < 0: Vt[1] *= -1; Rm = Vt.T @ U.T
                th = math.atan2(Rm[1, 0], Rm[0, 0]); tx, ty = mb - Rm @ ma
            if abs(th) > math.radians(4) or math.hypot(tx, ty) > 0.15: th, tx, ty = 0.0, 0.0, 0.0   # 미끄러진 맞춤은 버림
        T.append((ctr, th, tx, ty))
    # 각 경로 점: 창 변환 두 개 사이 선형 보간
    ths = np.interp(s, cs, [x[1] for x in T]); txs = np.interp(s, cs, [x[2] for x in T]); tys = np.interp(s, cs, [x[3] for x in T])
    cx = np.interp(s, cs, [x[0][0] for x in T]); cy = np.interp(s, cs, [x[0][1] for x in T])
    Q = P - np.c_[cx, cy]
    out = np.c_[np.cos(ths) * Q[:, 0] - np.sin(ths) * Q[:, 1] + txs, np.sin(ths) * Q[:, 0] + np.cos(ths) * Q[:, 1] + tys] + np.c_[cx, cy]
    shift = np.hypot(*(out - P).T)
    print("   drift fix: median shift %.1f cm, p95 %.1f cm, windows %d" % (np.median(shift) * 100, np.percentile(shift, 95) * 100, len(T)), flush=True)
    return out


def corner_masks(P):
    """도면 네 코너(TR, BR, BL, TL) 둘레 1 m 사각"""
    C = [(9.4, 5.3), (9.3, 1.1), (1.0, 1.2), (1.1, 4.7)]
    return [np.all(np.abs(P - c) < 0.9, 1) for c in C]


def build():
    g = track_fns()
    from scipy.ndimage import gaussian_filter1d
    reg = json.load(open(HUM / "register.json"))["rigid"]
    th0, tx0, ty0 = reg[:3]
    c, s = math.cos(-th0), math.sin(-th0); ith = (-th0, -(c * tx0 - s * ty0), -(s * tx0 + c * ty0))
    rows = list(csv.DictReader(open(AN / "코너표.csv", encoding="utf-8-sig")))
    info = {}
    for run in RUNS:
        z = np.load(AN / "results" / f"{run}_series.npz")
        t = z["t"]; yaw = np.unwrap(z["yaw"])
        t_end = float([r for r in rows if r["run"] == run and r["corner"] == "5"][0]["t_in_s"]) - 0.3
        k_ = (t <= t_end) & (z["v"] > 0.05)
        xr = z["x"] - 0.283 * np.cos(yaw); yr = z["y"] - 0.283 * np.sin(yaw)
        cth, sth = math.cos(ith[0]), math.sin(ith[0])
        P = np.c_[cth * xr - sth * yr + ith[1], sth * xr + cth * yr + ith[2]][k_]
        # 구간별 드리프트 보정: 이 런이 카메라로 본 노란선(같은 ICP 위치로 쌓음)을 1 m 창마다 도면에 다시 맞추고 그 변환을 경로에 적용
        Zm = np.load(HUM / "mosaic_1124.npz")[run]
        kk, nn = np.unique(np.round(Zm / 0.02).astype(np.int32), axis=0, return_counts=True)
        Mr = kk[nn >= 3] * 0.02
        Mr = np.c_[cth * Mr[:, 0] - sth * Mr[:, 1] + ith[1], sth * Mr[:, 0] + cth * Mr[:, 1] + ith[2]]
        P = drift_fix(P, Mr)
        P, th, k, s_ = g["resample"](P, smooth=len(P) * 0.02 ** 2)
        k = gaussian_filter1d(k, 5)
        dL, dR = g["ray_lines"](P, th, rmin=0.02, rmax=0.8)
        np.savez_compressed(SIM / "out" / f"track_H_{run[4:8]}.npz", xy=P, th=th, k=k, s=s_, dL=dL, dR=dR)
        # 갈림 구역(비스듬한 선·섬)과 오른쪽 지그재그 구역은 선 거리 재기가 맞지 않아 따로 봄
        plain = ~(((P[:, 1] < 1.9) & (P[:, 0] > 1.5) & (P[:, 0] < 8.75)) | ((P[:, 0] > 9.0) & (P[:, 1] > 1.6) & (P[:, 1] < 4.6)))
        mg = np.fmin(dL, dR) - CAR_HALF          # 차 몸 가장자리 ~ 선 가운데 여유 (뒷축 가운데 기준, 근사)
        Rr = 1 / np.maximum(np.abs(k), 1e-6)
        info[run[4:8]] = dict(len_m=round(float(s_[-1]), 2), start=np.round(P[0], 2).tolist(), end=np.round(P[-1], 2).tolist(),
                             R_min=round(float(Rr.min()), 3), margin_min_cm=round(float(np.nanmin(mg)) * 100, 1),
                             margin_p5_cm=round(float(np.nanpercentile(mg, 5)) * 100, 1),
                             over_line_pct=round(float(np.nanmean(mg < 0)) * 100, 1),
                             over_line_pct_plain=round(float(np.nanmean((mg < 0)[plain])) * 100, 1),
                             over_corner=[round(float(np.nanmean((mg < 0)[cz])) * 100, 1) for cz in corner_masks(P)], lines_found_pct=round(float(np.mean(np.isfinite(dL) & np.isfinite(dR))) * 100, 1))
        print(run[4:8], info[run[4:8]], flush=True)
    json.dump(info, open(HUM / "human_tracks.json", "w"), indent=1)


_TRB = None
def dep_vs_B(rows):
    """모든 경로를 같은 기준(도면 차로 B의 선)으로 이탈 판정. 갈림 구역(아래 x 1.5~8.75)은 경로가 달라 뺌. 같은 판정식(world)."""
    global _TRB
    if _TRB is None: _TRB = world.Track("B")
    tr = _TRB; cp = world.CarParams(); i0 = 0; ev = 0; last = -9; in_dep = False; mg_min = 9; ncorner = [0, 0, 0, 0]
    CZ = [(9.4, 5.3), (9.3, 1.1), (1.0, 1.2), (1.1, 4.7)]
    for r in rows:
        x, y, th = r["x"], r["y"], r["th"]
        if (y < 1.9) and (1.5 < x < 8.75): in_dep = False; continue
        i0, _ = tr.project(np.array([x + cp.L / 2 * math.cos(th), y + cp.L / 2 * math.sin(th)]), i0)
        wh = world.wheels(x, y, th, cp); mg = {}
        for k_, pw in wh.items():
            iw, ew = tr.project(pw, i0)
            mg[k_] = tr.dL[iw] - ew if k_[1] == "L" else tr.dR[iw] + ew
        mg_min = min(mg_min, min(mg.values()))
        dep = (mg["FL"] < 0 and mg["RL"] < 0) or (mg["FR"] < 0 and mg["RR"] < 0)
        if dep and not in_dep and r["t"] - last > 0.3:
            ev += 1
            for ci, c in enumerate(CZ):
                if abs(x - c[0]) < 0.9 and abs(y - c[1]) < 0.9: ncorner[ci] += 1
        if dep: last = r["t"]
        in_dep = dep
    return ev, round(mg_min * 100, 1), ncorner


def job_map(a):
    route, ctrl, v = a
    world.MAP_ALL = True
    r = world.run(route, ctrl, v, "A_고전", 0, log=True, det_over=RC.CFG["noise_levels"]["none"])
    S = r["summary"]
    ev, mgm, nc = dep_vs_B(r["rows"])
    sat = np.mean([abs(abs(x["delta"]) - world.CarParams().delta_max) < 1e-3 for x in r["rows"]])
    return dict(route=route, ctrl=ctrl, v=v, done=S["done"], dep_own=S["dep_events"], dep_B_nofork=ev, dep_corners_TR_BR_BL_TL=nc,
                margin_min_cm_B=mgm, time_s=S["time_s"], v_mean=S["v_mean"], sat_pct=round(float(sat) * 100, 1), status=S["status"])


_OVER = {}
def _init(over):
    RC.CFG["corner"].update(over)

def job_cam(a):
    opt, v, seed, noise, tag = a
    r = RC.job((opt, v, seed, True, "A_고전", noise, True))
    r["tag"] = tag
    return r


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "build":
        build()
    elif what == "map":
        J = [(f"H_{r[4:8]}", c, v) for r in RUNS for c in ("PP1", "PP2") for v in (0.6, 0.9, 1.2)]
        J += [("B", c, v) for c in ("PP1", "PP2") for v in (0.6, 0.9, 1.2)]
        with Pool(max(1, os.cpu_count() - 2)) as p:
            rows = p.map(job_map, J, chunksize=1)
        # 사람이 실제로 지난 경로 자체를 같은 기준으로 판정 (기준이 맞는지 확인용)
        for r in RUNS:
            T = np.load(SIM / "out" / f"track_H_{r[4:8]}.npz")
            hr = [dict(x=float(p_[0]), y=float(p_[1]), th=float(a_), t=float(s_) / 0.5) for p_, a_, s_ in zip(T["xy"], T["th"], T["s"])]
            ev, mgm, nc = dep_vs_B(hr)
            rows.append(dict(route=f"사람실제_{r[4:8]}", ctrl="-", v="-", done=True, dep_own="-", dep_B_nofork=ev, dep_corners_TR_BR_BL_TL=nc,
                             margin_min_cm_B=mgm, time_s="-", v_mean="-", sat_pct="-", status="녹화"))
        with open(HUM / "map_follow.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        for r in rows: print(r)
    elif what == "cam":
        dmax = float(sys.argv[2]); tag = f"B_dmax{dmax}"
        J = [("B_통로안쪽", v, sd, nz, tag) for v in (0.6, 0.9, 1.2) for nz, ns in (("none", 1), ("half", 5)) for sd in range(ns)]
        t0 = time.time()
        with Pool(max(1, os.cpu_count() - 2), initializer=_init, initargs=(dict(dmax=dmax),)) as p:
            rows = p.map(job_cam, J, chunksize=1)
        out = HUM / f"cam_{tag}.csv"
        with open(out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(tag, "rows", len(rows), "sec", round(time.time() - t0))
