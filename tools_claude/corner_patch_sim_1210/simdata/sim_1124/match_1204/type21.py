"""21절: 다른 분석이 본 두 유형을 영상 테이프만으로 확인하고 센다 (LiDAR+도면 각도는 정답으로 안 씀; 위치는 코너 구간 고르기에만).
기록된 차 추적기 출력(/lane_follow/debug: e0, psi0, k0, k1, 모드)과 그 장면 영상의 색 규칙 테이프를 비교.
 ① 시작 방향 오판: 추적기 가운데선의 가까운 방향(0.45~0.9 m 앞) − 테이프 방향 > 기준(직선 장면의 같은 차이 분포로 정한 3σ, 최소 10°), 오른쪽 코너에서 왼쪽으로 틀린 경우
 ② 한 선 좌우 착각: 가까운 띠에 테이프 선이 하나만 보일 때, 추적기 가운데선(0.7 m 앞)이 그 선의 '바깥'쪽(선이 차 왼쪽에 있는데 가운데를 그보다 왼쪽에, 또는 반대)에 놓인 경우
python type21.py -> out/type21_frames.csv, out/type21_counts.csv"""
import os, math, sys
import numpy as np, pandas as pd, cv2
import mcommon as M, mask_tape as MT, ex_mcap as X
from tt02_lane_follow import lane_core as LC

BAGS = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500",
        "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]
tr = M.Track()
_k = np.abs(tr.k) > 0.4; _e = np.nonzero(np.diff(_k.astype(int)) != 0)[0]
CORN = [(tr.s[a], tr.s[b]) for a, b in zip(_e[::2], _e[1::2]) if tr.s[b] - tr.s[a] > 0.2]


def tape_dir(T):
    """가까운 띠 테이프: (방향[rad], 보이는 선 수, 한 선일 때 그 선 옆 위치 0.7 m)"""
    near = T[(T[:, 0] > 0.45) & (T[:, 0] < 0.95)] if len(T) else T
    if len(near) < 25: return np.nan, 0, np.nan
    best = None
    for a in np.radians(np.arange(-80, 80.01, 0.5)):
        yr = -near[:, 0] * math.sin(a) + near[:, 1] * math.cos(a); h, _ = np.histogram(yr, bins=np.arange(-0.7, 0.71, 0.01))
        sc = float((h.astype(float) ** 2).sum())
        if best is None or sc > best[0]: best = (sc, a)
    a = best[1]; yr = np.sort(-near[:, 0] * math.sin(a) + near[:, 1] * math.cos(a))
    g = np.diff(yr); nl = 1 + int(np.sum(g > 0.12))
    yl = float(np.median(near[np.abs(near[:, 0] - 0.7) < 0.12, 1])) if nl == 1 and (np.abs(near[:, 0] - 0.7) < 0.12).sum() >= 5 else np.nan
    return a, nl, yl


def main():
    rows = []
    for bag in BAGS:
        d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag); K, D = d["K"], d["D"]
        tc0 = d["pts_st"] + M.capture_offset(d)
        ii, _, _ = tr.nearest(np.interp(tc0, po["t"], po["x"]), np.interp(tc0, po["t"], po["y"])); s_cap = tr.s[ii]
        corner = np.array([next((k for k, (a, b) in enumerate(CORN) if a - 0.6 <= s <= b + 0.3), -1) for s in s_cap])
        straight = (corner < 0) & (np.abs(np.array([np.mean(tr.k[i:i + 40]) for i in ii])) < 0.1)
        sel = (corner >= 0) | (straight & (np.arange(len(tc0)) % 4 == 0))
        want = {round(float(s), 6): i for i, s in enumerate(d["pts_st"]) if sel[i]}
        dbg = d["dbg"]; dt = dbg[:, 0]
        t0 = float(d["steer"][0, 0]) if len(d["steer"]) else tc0[0]
        for s, img in X.iter_images(bag, set(want)):
            i = want[s]; T, _ = MT.tape_points(img, K, D); a, nl, yl = tape_dir(T)
            j = int(np.searchsorted(dt, d["pts_t"][i] + 0.02))          # 그 점을 처리한 뒤 첫 debug
            if j >= len(dbg): continue
            lp = dbg[j, 1:5].astype(float); C, psi = LC.LaneModel.samples(lp, np.linspace(0, 1.0, 21))
            m = (C[:, 0] > 0.45) & (C[:, 0] < 0.95)
            a_trk = math.atan2(C[m][-1, 1] - C[m][0, 1], C[m][-1, 0] - C[m][0, 0]) if m.sum() >= 2 else np.nan
            yc07 = float(np.interp(0.7, C[:, 0], C[:, 1]))
            rows.append(dict(bag=bag, i=i, t_rel=float(d["pts_t"][i] - t0), s=float(s_cap[i]), corner=int(corner[i]), straight=bool(straight[i]),
                             tape_deg=math.degrees(a) if np.isfinite(a) else np.nan, trk_deg=math.degrees(a_trk), lines=nl, y_line07=yl, yc07=yc07,
                             mode=int(dbg[j, 7]), steer=float(np.interp(d["pts_t"][i] + 0.03, d["steer"][:, 0], d["steer"][:, 1]))))
        print(bag, flush=True)
    F = pd.DataFrame(rows); F["diff_deg"] = F.trk_deg - F.tape_deg
    sd = float(F[F.straight].diff_deg.std()); med = float(F[F.straight].diff_deg.median()); thr = max(10.0, 3 * sd)
    F["type1"] = (F.corner >= 0) & ((F.diff_deg - med) > thr)
    F["type2"] = (F.corner >= 0) & (F.lines == 1) & (((F.y_line07 > 0.05) & (F.yc07 > F.y_line07 + 0.05)) | ((F.y_line07 < -0.05) & (F.yc07 < F.y_line07 - 0.05)))
    F.to_csv(M.HERE / "out/type21_frames.csv", index=False, encoding="utf-8-sig")
    print("직선 기준: (추적기−테이프) 방향 차 중앙 %.1f°, sd %.1f° -> 기준 %.1f°" % (med, sd, thr))
    C = F[F.corner >= 0].groupby(["bag", "corner"]).agg(장면=("i", "size"), 유형1=("type1", "sum"), 유형2=("type2", "sum"), 한선장면=("lines", lambda x: int((x == 1).sum()))).reset_index()
    C["corner"] = "C" + (C.corner + 1).astype(str); C.to_csv(M.HERE / "out/type21_counts.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220); print(C.to_string())
    w = F[(F.bag == "lane_run_1203_135732") & (F.t_rel >= 32) & (F.t_rel <= 41)]
    print(w[["t_rel", "s", "tape_deg", "trk_deg", "lines", "y_line07", "yc07", "mode", "steer", "type1", "type2"]].round(2).to_string())


if __name__ == "__main__":
    main()
