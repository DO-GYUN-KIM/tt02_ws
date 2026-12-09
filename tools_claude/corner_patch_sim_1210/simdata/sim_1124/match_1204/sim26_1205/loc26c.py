"""12-04 LiDAR 위치 (최종판): 스캔마다 지도 ICP(등속 외삽 초기값). inlier < 0.45 이면 예측 주변 격자(±0.25 m, ±12°)에서 다시 찾아 가장 좋은 것.
그래도 < 0.45 면 위치 품질 나쁨으로 표시(inlier 그대로 기록 -> 판정에서 뺌). 결과 loc/<bag>_fuse.npy [t, x, y, yaw, inlier]"""
import sys, json, math, pathlib, itertools
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import loc_run as LR, loc26 as L0
GRID = list(itertools.product((-0.25, 0, 0.25), (-0.25, 0, 0.25), np.radians([-12, -6, 0, 6, 12])))
def glob_init(Pl, best):
    """트랙 전체(도면 lo_1 좌표 범위) 격자 0.5 m x 8 방향에서 가장 좋은 지도 맞춤"""
    xs = np.arange(LR.M[:, 0].min() + 0.5, LR.M[:, 0].max() - 0.5, 0.5); ys = np.arange(LR.M[:, 1].min() + 0.5, LR.M[:, 1].max() - 0.5, 0.5)
    for x0 in xs:
        for y0 in ys:
            if LR.tree.query([x0, y0])[0] < 0.25: continue          # 벽 위는 뺌
            for th in np.radians(np.arange(0, 360, 45)):
                x, med, inl = LR.icp(Pl, np.array([x0, y0, th]), it=12)
                if inl > best[2]: best = (x, med, inl)
    return best


def run(bag):
    z = np.load(HERE / "bagx" / f"{bag}_scan.npz"); T = z["scan_t"][:, 0]; R = z["scan_r"]; a0, ai = float(z["amin"]), float(z["ainc"])
    P0 = L0.pts(R[0], a0, ai); best = None
    for f in sorted(LR.CH.glob("lane_run_1203_*_reg.json")):
        g = json.load(open(f))
        for dx, dy, dth in GRID:
            x, med, inl = LR.icp(P0, np.array([g["tx"] + dx, g["ty"] + dy, g["th"] + dth]))
            if best is None or inl > best[2]: best = (x, med, inl)
    if best[2] < 0.45: best = glob_init(P0, best)
    out = [[T[0], *best[0], best[2]]]; good = [best[0]]; tg = [T[0]]; nre = 0; lost = 0; ng = 0
    for i in range(1, len(T)):
        Pl = L0.pts(R[i], a0, ai)
        if len(good) > 1:
            dt0 = max(tg[-1] - tg[-2], 1e-3); pred = good[-1] + (good[-1] - good[-2]) * min(3.0, (T[i] - tg[-1]) / dt0)
        else: pred = good[-1]
        x, med, inl = LR.icp(Pl, pred.copy())
        if inl < 0.45:
            nre += 1
            for dx, dy, dth in GRID:
                x2, m2, i2 = LR.icp(Pl, pred + [dx, dy, dth])
                if i2 > inl: x, med, inl = x2, m2, i2
        lost = 0 if inl >= 0.45 else lost + 1
        if lost >= 30 and lost % 30 == 0:      # 3 s 넘게 놓침(차를 들어 옮긴 경우 등): 트랙 전체 격자에서 다시 찾음
            g2 = glob_init(Pl, (x, med, inl)); ng += 1
            if g2[2] >= 0.55: x, med, inl = g2; lost = 0; good = [x]; tg = [T[i]]
        out.append([T[i], *x, inl])
        if inl >= 0.45: good.append(x); tg.append(T[i])
    F = np.array(out); F[:, 3] = np.unwrap(F[:, 3]); np.save(HERE / "loc" / f"{bag}_fuse.npy", F)
    print(bag, "inlier>=0.45 비율", round(float((F[:, 4] >= 0.45).mean()), 2), "다시 찾음", nre, "전체 다시 찾음", ng, flush=True)
if __name__ == "__main__":
    for b in sys.argv[1].split(","): run(b)
