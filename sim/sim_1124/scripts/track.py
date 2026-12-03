# 1단계: 대회 맵 PDF 래스터(map_masks.npz) -> 주행 경로(차선 가운데) + 좌/우 노란 선 위치
# 좌표: 검은 바탕 왼쪽 아래 = (0,0), x 오른쪽, y 위쪽 [m]. 시계방향 코스(오늘 bag과 같은 순서).
#   출발(위쪽 1차로, 오른쪽으로) -> TR -> 오른쪽 세로(지그재그) -> BR -> 아래쪽(A 또는 B 갈림) -> BL -> 왼쪽 세로 -> TL
#   -> 위쪽 2차로(횡단보도) -> 주차칸 앞 직선 끝(x=6.0)에서 끝. 주차는 범위 밖.
# 방법: 손으로 만든 거친 경로(seed) -> 경로 법선 방향으로 양쪽 노란 선을 찾아 가운데로 당김 -> 매끄럽게.
import numpy as np, pathlib, json, sys
from scipy.ndimage import binary_dilation, gaussian_filter1d, median_filter
from scipy.interpolate import splprep, splev
W = pathlib.Path(__file__).resolve().parents[1]
m = np.load(W / "out" / "map_masks.npz"); YEL = m["yel"]; RES = float(m["res"]); H, Wd = YEL.shape
YELd = binary_dilation(YEL, iterations=1)

# 도면에서 잰 차로 가운데 좌표 (선 중심 사이 중간) [측정: 도면 래스터 단면]
Y_T1 = 6 - (0.1575 + 0.6775) / 2      # 위쪽 1차로 5.5825
Y_T2 = 6 - (0.8975 + 1.4175) / 2      # 위쪽 2차로 4.8425
X_R = (9.2525 + 9.855) / 2            # 오른쪽 세로 9.554
X_L = (0.4575 + 0.9775) / 2           # 왼쪽 세로 0.7175
Y_MID = 6 - (4.7975 + 5.3175) / 2     # 아래 가운데 0.9425
Y_B = 6 - (4.2775 + 4.7975) / 2       # B 1.4625
Y_A = 6 - (5.3175 + 5.8375) / 2       # A 0.4225
# 11-30: 코너 둥글림. 도면 PDF 벡터에서 바깥 노란 선 R 0.66, 안쪽 R 0.60(중심 다름) -> 차선 가운데 R 약 0.63 [측정+계산,
# lane_eval_1130/sim3/pdf_corners.py]. 예전 값 0.55 + 선분 45% 제한 때문에 아래 두 코너가 R 0.33~0.40 으로 너무 급했음.
FILLET_R = 0.63
FILLET_MAXFRAC = 0.95     # 둥글림이 선분 길이의 이 비율까지 쓸 수 있음 (예전 0.45). 아래 코너 뒤 선분이 0.9 m 정도라 필요

def ypix(x, y):
    c = np.floor(np.asarray(x) / RES).astype(int); r = np.floor(H - np.asarray(y) / RES).astype(int)
    ok = (c >= 0) & (c < Wd) & (r >= 0) & (r < H)
    out = np.zeros(np.shape(x), bool); out[ok] = YELd[r[ok], c[ok]]; return out

def seg(p0, p1, ds=0.02):
    p0, p1 = np.array(p0, float), np.array(p1, float); n = max(2, int(np.linalg.norm(p1 - p0) / ds))
    return [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n, endpoint=False)]

def fillet_poly(pts, r, ds=0.02):
    """꺾인 선을 반경 r 원호로 둥글린 점열 (seed용)"""
    pts = [np.array(p, float) for p in pts]; out = []; cur = pts[0]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u = (b - a) / np.linalg.norm(b - a); v = (c - b) / np.linalg.norm(c - b)
        th = np.arccos(np.clip(u @ v, -1, 1))
        if th < 1e-6:
            continue
        t = min(r * np.tan(th / 2), FILLET_MAXFRAC * np.linalg.norm(b - a), FILLET_MAXFRAC * np.linalg.norm(c - b)); r_i = t / np.tan(th / 2)
        p_in = b - u * t; p_out = b + v * t
        out += seg(cur, p_in, ds)
        # 원호
        nrm = np.array([-u[1], u[0]]) * np.sign(u[0] * v[1] - u[1] * v[0]); ctr = p_in + nrm * r_i
        a0 = np.arctan2(*(p_in - ctr)[::-1]); a1 = np.arctan2(*(p_out - ctr)[::-1])
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi; k = max(2, int(abs(da) * r_i / ds))
        out += [ctr + r_i * np.array([np.cos(a0 + da * s), np.sin(a0 + da * s)]) for s in np.linspace(0, 1, k, endpoint=False)]
        cur = p_out
    out += seg(cur, pts[-1], ds) + [pts[-1]]
    return np.array(out)

def seed(route):
    yb = Y_A if route == "A" else Y_B
    # 갈림(오른쪽 x 8.6->6.4)과 합류(x 3.0->1.6)는 코사인 S자. 점선(흰색)은 넘어가도 되는 선으로 봄 [가정]
    def scurve(x0, x1, y0, y1, n=12):
        t = np.linspace(0, 1, n + 1)[1:-1]
        return [(x0 + (x1 - x0) * tt, y0 + (y1 - y0) * (1 - np.cos(np.pi * tt)) / 2) for tt in t]
    if route == "C":   # 장애물 구간용: 가운데 차로로 상자 구간을 지나 x 4.9~3.1에서 B로 (차로 바꾸기는 피하기 로직 몫)
        pts = [(1.2, Y_T1), (X_R, Y_T1), (X_R, Y_MID), (4.9, Y_MID)] + scurve(4.9, 3.1, Y_MID, yb) + \
              [(3.1, yb), (3.0, yb)] + scurve(3.0, 1.6, yb, Y_MID) + [(1.6, Y_MID), (X_L, Y_MID), (X_L, Y_T2), (6.0, Y_T2)]
        return fillet_poly(pts, FILLET_R)
    pts = [(1.2, Y_T1), (X_R, Y_T1), (X_R, Y_MID), (8.6, Y_MID)] + scurve(8.6, 6.4, Y_MID, yb) + \
          [(6.4, yb), (3.0, yb)] + scurve(3.0, 1.6, yb, Y_MID) + [(1.6, Y_MID), (X_L, Y_MID), (X_L, Y_T2), (6.0, Y_T2)]
    return fillet_poly(pts, FILLET_R)

def resample(P, ds=0.02, smooth=0.0):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    keep = np.r_[True, np.diff(d) > 1e-6]; P, d = P[keep], d[keep]
    tck, _ = splprep([P[:, 0], P[:, 1]], u=d / d[-1], s=smooth, k=3)
    L = d[-1]; u = np.linspace(0, 1, int(L / ds) + 1)
    x, y = splev(u, tck); dx, dy = splev(u, tck, der=1); ddx, ddy = splev(u, tck, der=2)
    k = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
    return np.c_[x, y], np.arctan2(dy, dx), k, np.linspace(0, L, len(u))

def ray_lines(P, th, rmin=0.12, rmax=0.48, step=0.004):
    """경로 각 점에서 왼쪽(+n)/오른쪽(-n)으로 첫 노란 픽셀 무리의 가운데 거리"""
    n = np.c_[-np.sin(th), np.cos(th)]; rr = np.arange(rmin, rmax, step)
    res = []
    for sgn in (+1, -1):
        X = P[:, 0:1] + sgn * n[:, 0:1] * rr; Y = P[:, 1:2] + sgn * n[:, 1:2] * rr
        hit = ypix(X, Y); d = np.full(len(P), np.nan)
        for i in range(len(P)):
            idx = np.nonzero(hit[i])[0]
            if len(idx):
                j0 = idx[0]; j1 = j0
                while j1 + 1 < len(rr) and hit[i, j1 + 1]: j1 += 1
                d[i] = (rr[j0] + rr[j1]) / 2
        res.append(d)
    return res  # dL, dR (선 중심까지 거리)

def build(route):
    P, th, k, s = resample(seed(route), smooth=0.0)
    for it in range(3):
        dL, dR = ray_lines(P, th)
        w = dL + dR; ok = np.isfinite(w) & (w > 0.46) & (w < 0.66)
        # 아래쪽 갈림·합류 구역은 비스듬한 선을 잘못 잡으므로 seed(도면에서 잰 차로 가운데) 그대로 둠
        ok &= ~((P[:, 1] < 1.8) & (P[:, 0] > 1.4) & (P[:, 0] < 8.75))
        off = np.where(ok, (dL - dR) / 2, 0.0)   # +면 왼쪽으로 옮김
        off = median_filter(off, 15); off = gaussian_filter1d(off, 12)
        n = np.c_[-np.sin(th), np.cos(th)]
        P, th, k, s = resample(P + n * off[:, None], smooth=len(P) * 2e-6)
    dL, dR = ray_lines(P, th)
    k = gaussian_filter1d(k, 5)
    return dict(xy=P, th=th, k=k, s=s, dL=dL, dR=dR)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
    info = {}
    fig, axs = plt.subplots(2, 1, figsize=(12, 12), gridspec_kw=dict(height_ratios=[3, 1.4]))
    ax = axs[0]
    ax.imshow(np.where(YEL, 1.0, np.nan), extent=[0, Wd * RES, 0, H * RES], cmap="autumn_r", vmin=0, vmax=1, interpolation="nearest")
    ax.set_facecolor("#222")
    for route, col in (("A", "#4fc3f7"), ("B", "#ff4081"), ("C", "#76ff03")):
        T = build(route); np.savez_compressed(W / "out" / f"track_{route}.npz", **T)
        P = T["xy"]; ax.plot(P[:, 0], P[:, 1], color=col, lw=1.4, label=f"경로 {route} ({T['s'][-1]:.1f} m)")
        R = 1 / np.maximum(np.abs(T["k"]), 1e-6)
        found = np.isfinite(T["dL"]) & np.isfinite(T["dR"])
        w = (T["dL"] + T["dR"])[found]
        info[route] = dict(length_m=round(float(T["s"][-1]), 2), min_R_m=round(float(R.min()), 3),
                           both_lines_found_pct=round(100 * found.mean(), 1),
                           width_med_m=round(float(np.median(w)), 3), width_p5_p95=[round(float(np.percentile(w, 5)), 3), round(float(np.percentile(w, 95)), 3)])
        axs[1].plot(T["s"], T["k"], color=col, lw=1, label=f"곡률 {route}")
    ax.plot(*T["xy"][0], "go", ms=8); ax.plot(*T["xy"][-1], "rs", ms=8)
    ax.text(T["xy"][0, 0], T["xy"][0, 1] + 0.15, "출발", color="w"); ax.text(T["xy"][-1, 0], T["xy"][-1, 1] + 0.15, "끝(주차 전)", color="w")
    ax.set_aspect("equal"); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.legend(loc="center"); ax.grid(alpha=.2)
    ax.set_title("대회 맵 노란 선(도면) + 시뮬레이션 주행 경로 (차선 가운데)")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    axs[1].set_xlabel("경로 길이 s [m]"); axs[1].set_ylabel("곡률 [1/m] (-: 우회전)"); axs[1].grid(alpha=.3); axs[1].legend()
    axs[1].axhline(-1 / 0.72, color="k", ls="--", lw=.8); axs[1].text(0.2, -1 / 0.72 - 0.12, "TT-02 최소 회전반경 0.72 m(뒷축, 추정)", fontsize=8)
    fig.tight_layout(); fig.savefig(W / "out" / "fig1_track.png", dpi=110)
    json.dump(info, open(W / "out" / "track_info.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False, indent=1))
