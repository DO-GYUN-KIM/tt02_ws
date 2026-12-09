"""공식 이탈 판정(15절): 타이어 하나라도 전체가 노란 선 밖으로 나가면 이탈 (닿기만은 OK).
타이어 폭 25.7 mm, 테이프 반폭 10 mm [가정: 도면 선폭 2 cm] -> 타이어 중심이 선 중심에서 바깥으로 10 + 12.85 = 22.85 mm 넘으면 그 타이어 이탈.
선 위치 = 경로 B 의 dL/dR (도면 노란 선 중심까지 거리, world.Track 과 같은 표). 바퀴 = 뒷축 중심 기준 앞 0.257 m, 앞 윤거 0.1738, 뒤 0.1829.
real(): 실제 궤적 판정 (위치 두 가지: 이 폴더 v2 / corner_classic lat_1204 v2), 위치 품질(지도 맞춤 inlier < 0.45) 구간 표시.
sim 판정은 cl_eval.departures 를 이 기준으로 바꿈 (official=True)."""
import math, sys, pathlib
import numpy as np
import mcommon as M

TIRE_W = 0.0257; TAPE_HALF = 0.010
THR = TAPE_HALF + TIRE_W / 2           # 0.02285
WB, TRF, TRR = 0.257, 0.1738, 0.1829
W1 = (7.4, 9.6)


def tire_margins(tr, x, y, h, i0=None):
    """각 타이어의 '선 중심까지 남은 거리' (양수 = 안쪽). 반환 dict, 진행 s"""
    c, s = math.cos(h), math.sin(h); n = np.array([-s, c]); f = np.array([c, s]); r = np.array([x, y])
    W = {"FL": r + WB * f + n * TRF / 2, "FR": r + WB * f - n * TRF / 2, "RL": r + n * TRR / 2, "RR": r - n * TRR / 2}
    pc = r + WB / 2 * f
    ic, _, _ = tr.nearest(*pc); sc = float(tr.s[ic[0]])
    mg = {}
    for k, p in W.items():
        i, e, _ = tr.nearest(*p); i = i[0]; e = e[0]
        mg[k] = tr.dL[i] - e if k[1] == "L" else tr.dR[i] + e
    return mg, sc


def judge_track(tr, X, Y, H, inl=None):
    """궤적 -> 장면별 (s, 최소 여유, 공식 이탈(아무 타이어), 옛 기준(한쪽 앞·뒤 모두), 위치 품질)"""
    out = []
    for k in range(len(X)):
        mg, s = tire_margins(tr, X[k], Y[k], H[k])
        fork = (Y[k] < 1.9) and (1.5 < X[k] < 8.75)
        anyout = min(mg.values()) < -THR
        old = (mg["FL"] < -0.0225 and mg["RL"] < -0.0225) or (mg["FR"] < -0.0225 and mg["RR"] < -0.0225)
        out.append((s, min(mg.values()), min(mg["FL"], mg["RL"]), anyout and not fork, old and not fork, True if inl is None else inl[k] >= 0.45, fork))
    return np.array(out, dtype=object)


def pose_lat(bag):
    """corner_classic lat_1204 (또는 corner_hva) fuse -> 같은 v2 변환"""
    for d in ("corner_classic_1203/lat_1204", "corner_hva_1203"):
        f = M.P / d / f"{bag}_fuse.npy"
        if f.exists():
            F = np.load(f); D = M.tf(F[:, 1:3], *M.V.ITH_V2); yaw = np.unwrap(F[:, 3] + M.V.ITH_V2[0])
            hd = yaw + M.V.heading_offset_v2(D[:, 0], D[:, 1], yaw)
            return dict(t=F[:, 0], x=D[:, 0] - M.LX * np.cos(hd), y=D[:, 1] - M.LX * np.sin(hd), h=hd, inl=F[:, 4], src=d)
    return None


def real():
    tr = M.Track()
    bags = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_184934_area",
            "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]
    rows = []
    for b in bags:
        for src in ("이폴더", "lat_1204"):
            try:
                po = M.pose_v2(b) if src == "이폴더" else pose_lat(b)
            except Exception:
                po = None
            if po is None: continue
            mv = po["v"] > 0.05 if "v" in po else np.ones(len(po["t"]), bool)
            J = judge_track(tr, po["x"], po["y"], po["h"], po["inl"])
            s = J[:, 0].astype(float); q = (s >= W1[0]) & (s <= W1[1])
            if q.sum() < 5:
                rows.append(dict(bag=b, 위치=src, C1도달=False)); continue
            mins = J[q, 1].astype(float); good = J[q, 5].astype(bool)
            dep = J[q, 3].astype(bool); old = J[q, 4].astype(bool)
            i_min = int(np.argmin(mins))
            rows.append(dict(bag=b, 위치=src, C1도달=True, 장면=int(q.sum()), 위치품질좋음=f"{100 * good.mean():.0f}%",
                             최소여유_cm=round(100 * mins[i_min], 1), 최소여유_s=round(float(s[q][i_min]), 2),
                             공식이탈=bool(dep.any()), 공식이탈_품질좋은곳=bool((dep & good).any()), 이탈시작_s=round(float(s[q][dep][0]), 2) if dep.any() else None,
                             옛기준이탈=bool(old.any())))
    import pandas as pd
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/judge_real.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(D.to_string())


if __name__ == "__main__":
    real()


WEXIT = (8.2, 9.6)     # C1 출구 (곡률 최대 8.0~8.4 뒤 ~ 출구 뒤)
WIN = (7.0, 8.2)       # C1 입구 앞 직선~입구 (안쪽 오른선 쪽)


def split(tr, X, Y, H, inl=None):
    """C1 출구 바깥(왼쪽) 타이어 최소 여유·공식 이탈, 입구 안쪽(오른쪽) 타이어 최소 여유·공식 이탈"""
    r = dict(exit_min=np.nan, exit_dep=False, exit_s=None, in_min=np.nan, in_dep=False, exit_good=np.nan)
    sL, mL, mR, gd = [], [], [], []
    for k in range(len(X)):
        mg, s = tire_margins(tr, X[k], Y[k], H[k])
        sL.append(s); mL.append(min(mg["FL"], mg["RL"])); mR.append(min(mg["FR"], mg["RR"])); gd.append(True if inl is None else inl[k] >= 0.45)
    s = np.array(sL); mL = np.array(mL); mR = np.array(mR); gd = np.array(gd)
    qe = (s >= WEXIT[0]) & (s <= WEXIT[1]); qi = (s >= WIN[0]) & (s < WIN[1])
    if qe.sum() >= 3:
        r["exit_min"] = float(mL[qe].min()); d = qe & (mL < -THR); r["exit_dep"] = bool(d.any())
        r["exit_s"] = float(s[d][0]) if d.any() else None; r["exit_good"] = float(gd[qe].mean())
    if qi.sum() >= 3:
        r["in_min"] = float(mR[qi].min()); r["in_dep"] = bool((qi & (mR < -THR)).any())
    return r


def real_split():
    import pandas as pd
    tr = M.Track(); rows = []
    for b in ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500",
              "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]:
        for src in ("이폴더", "lat_1204"):
            try:
                po = M.pose_v2(b) if src == "이폴더" else pose_lat(b)
            except Exception:
                po = None
            if po is None: continue
            r = split(tr, po["x"], po["y"], po["h"], po["inl"]); r.update(bag=b, 위치=src); rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/judge_real_split.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(D.round(3).to_string())


def sim_files(pats, out="judge_sim.csv"):
    import glob, re, pandas as pd
    tr = M.Track(); rows = []
    for f in sorted(set(sum([glob.glob(p) for p in pats], []))):
        z = np.load(f); p = z["path"][::5]
        st = pathlib.Path(f).stem
        m = re.match(r"cl(_[^l][^_]*(?:_[0-9.]+)?)?_?(lane_run_\d+_\d+(?:_area)?)_([a-z0-9]+)_(\d+)", st)
        r = split(tr, p[:, 1], p[:, 2], p[:, 3]); r.update(file=st, group=(m.group(3) + ("@" + m.group(1).lstrip("_") if m.group(1) else "")), bag=m.group(2), seed=int(m.group(4)))
        rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out" / out, index=False, encoding="utf-8-sig")
    return D
