"""area model (seg_area_v2p, 1 class drivable_area) -> 주행 영역 경계 픽셀 = 노란 선 안쪽 가장자리.
lane_points_node 의 lane_source: area / hybrid 에서 씀. 12-03 drivable thread.

입력: TrtSeg.infer 가 돌려준 영역 픽셀 좌표 (U, V) (원본 = 왜곡 보정 전 픽셀). 출력도 원본 픽셀 좌표.
  - 영역 픽셀을 cell px 격자에 다시 찍어 작은 mask 를 만든 뒤, 가장자리(mask - erode)만 남김
  - 화면 좌우 끝, ROI 행(seg_roi_row) 근처, 화면 맨 아래는 "선"이 아니라 시야 끝이므로 버림
  - 가장 큰 덩어리 하나만 씀 (떨어진 작은 조각 = 오검출)
검증: 학교컴 lo_3 원본 frame 에서 v2p 로 확인 (raw 입력 vs 보정 입력 mask IoU 0.996, n=9) [측정]
"""
import math
import numpy as np
import cv2


def area_mask_small(U, V, w=640, h=480, cell=2, prefer=""):
    W, H = w // cell, h // cell
    m = np.zeros((H, W), np.uint8)
    if len(U):
        m[np.clip((V / cell).astype(int), 0, H - 1), np.clip((U / cell).astype(int), 0, W - 1)] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))       # proto 업샘플 틈 메우기
        n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:                                                                  # 가장 큰 덩어리 (갈림길 prefer 면 좌/우 가지)
            areas = st[1:, cv2.CC_STAT_AREA]
            pick = 1 + int(np.argmax(areas))
            if prefer in ("L", "R"):
                sig = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.15 * float(areas.max())]
                if len(sig) >= 2:
                    pick = min(sig, key=lambda i: cent[i, 0]) if prefer == "L" else max(sig, key=lambda i: cent[i, 0])
            m = (lab == pick).astype(np.uint8)
    return m


def area_edges(U, V, roi_row=180, w=640, h=480, cell=2, border_px=4, prefer=""):
    """-> (u, v) 원본 픽셀 좌표의 경계점, 그리고 작은 mask (hybrid 용)"""
    m = area_mask_small(U, V, w, h, cell, prefer=prefer)
    e = m & (1 - cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0))
    b = max(1, border_px // cell)
    e[:, :b] = 0; e[:, -b:] = 0; e[-b:, :] = 0                                     # 화면 좌우·아래 끝
    e[: roi_row // cell + b + 1, :] = 0                                            # ROI 행 바로 아래 (시야 위 끝)
    v, u = np.nonzero(e)
    return (u * cell + cell / 2.0, v * cell + cell / 2.0), m


def keep_inside(U, V, m, cell=2, band_px=10):
    """hybrid: 노란 선 점(U, V) 가운데 area 를 band_px 만큼 넓힌 안에 있는 것만 (= 우리 차로의 선만)"""
    if not len(U):
        return U, V
    k = 2 * max(1, band_px // cell) + 1
    md = cv2.dilate(m, np.ones((k, k), np.uint8))
    H, W = m.shape
    ok = md[np.clip((V / cell).astype(int), 0, H - 1), np.clip((U / cell).astype(int), 0, W - 1)] > 0
    return U[ok], V[ok]


def width_ok(X, Y, x_lo=0.45, x_hi=0.95, w_min=0.35, w_max=0.85, bin_m=0.1):
    """area 가 정상인지 (센서 근거로 판단): 0.45~0.95 m 앞, 0.1 m 구간마다 경계 점의 좌우 끝 사이 폭의 중앙값.
    양쪽 경계가 함께 보이는 구간(폭 > 0.2 m)이 2개 미만이거나 폭이 범위 밖이면 False
    -> 이번 frame 은 line 점을 씀 (3차선·갈림길·주차장에서 area 가 번지면 폭이 커짐)"""
    ws = []
    for x0 in np.arange(x_lo, x_hi, bin_m):
        s = (X >= x0) & (X < x0 + bin_m)
        if s.sum() >= 2:
            d = float(Y[s].max() - Y[s].min())
            if d > 0.2:
                ws.append(d)
    if len(ws) < 2:
        return False, float("nan")
    wd = float(np.median(ws))
    return (w_min <= wd <= w_max), wd


# ---- 12-04 song3: 영역 경계 -> 깔끔한 곡선 (도균 요청) ----
def row_extremes(m, roi_row=180, cell=2, edge_px=2):
    """작은 mask 의 줄마다 영역 왼쪽 끝·오른쪽 끝 (원본 픽셀). 화면 좌우 끝에 닿은 점(시야 끝)은 버림.
    줄마다 양 끝만 쓰므로 아래·위 가로 경계, 영역 안 구멍(상자 등)은 자연히 빠짐."""
    H, W = m.shape
    r0 = roi_row // cell + 2
    rows = np.arange(r0, H - 1)
    sub = m[r0:H - 1] > 0
    has = sub.any(1)
    rows, sub = rows[has], sub[has]
    if not len(rows):
        z = np.zeros(0)
        return (z, z), (z, z)
    lc = sub.argmax(1); rc = W - 1 - sub[:, ::-1].argmax(1)
    lk = lc > edge_px; rk = rc < W - 1 - edge_px
    def connected_near_run(valid, cols):
        # Follow only the first visible run from the bumper toward the horizon.
        # A boundary beyond a border exit or an occlusion has unknown identity.
        # Ignore the ragged bottom edge of the ROI. A handful of mask cells
        # there can look like a second boundary on the vehicle body.
        ids = np.flatnonzero(valid & (rows < H - max(3, 16 // cell)))[::-1]
        breaks = (np.diff(rows[ids]) < -2) | (np.abs(np.diff(cols[ids])) > 14)
        for run in np.split(ids, np.flatnonzero(breaks) + 1):
            if len(run) >= max(6, 20 // cell):
                return run[::-1]
        return ids[:0]

    lk = connected_near_run(lk, lc)
    rk = connected_near_run(rk, rc)
    to = lambda c: c * cell + cell / 2.0
    return (to(lc[lk]), to(rows[lk])), (to(rc[rk]), to(rows[rk]))


def _circle3(P):
    (x1, y1), (x2, y2), (x3, y3) = P
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return np.array([cx, cy, math.hypot(x1 - cx, y1 - cy)])


def _resid(mdl, P):
    if mdl[0] == "line":
        _, q, n = mdl
        return np.abs((P - q) @ n)
    c = mdl[1]
    return np.abs(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]) - c[2])


def _refine(mdl, P):
    if mdl[0] == "line":
        q = P.mean(0); _, _, vt = np.linalg.svd(P - q); d = vt[0]
        return ("line", q, np.array([-d[1], d[0]]))
    A = np.c_[2 * P, np.ones(len(P))]; b = (P * P).sum(1)              # Kasa 원 맞춤
    cx, cy, k = np.linalg.lstsq(A, b, rcond=None)[0]
    r2 = k + cx * cx + cy * cy
    return ("circle", np.array([cx, cy, math.sqrt(r2)])) if r2 > 0 else mdl


def fit_curve(X, Y, tol=0.025, iters=80, min_inl=10, min_len=0.25, r_min=0.35, rng=None):
    """원호 또는 직선 RANSAC (트랙 선 = 직선 + 원호). 차 앞을 옆으로 가로지르는 90도 코너도 표현됨.
    가설 iters 개(절반 직선, 절반 원)를 한 번에 행렬로 계산. 반환 (모델, inlier mask) 또는 (None, None).
    모델 = ("line", 점, 법선) / ("circle", [cx, cy, R])"""
    P = np.c_[X, Y]; n = len(P)
    if n < min_inl:
        return None, None
    rng = rng or np.random.default_rng(0)
    h = iters // 2
    # 직선 가설
    s2 = np.argsort(rng.random((h, n)), 1)[:, :2]                                    # 겹치지 않는 표본
    q = P[s2[:, 0]]; d = P[s2[:, 1]] - q; L = np.hypot(d[:, 0], d[:, 1]); okl = L > 1e-6
    nrm = np.c_[-d[:, 1], d[:, 0]] / np.maximum(L, 1e-6)[:, None]
    rl = np.abs(((P[None, :, :] - q[:, None, :]) * nrm[:, None, :]).sum(-1))            # (h, n)
    cl = np.where(okl, (rl < tol).sum(1), -1)
    # 원 가설
    s3 = np.argsort(rng.random((h, n)), 1)[:, :3]
    A, B, C = P[s3[:, 0]], P[s3[:, 1]], P[s3[:, 2]]
    dd = 2 * (A[:, 0] * (B[:, 1] - C[:, 1]) + B[:, 0] * (C[:, 1] - A[:, 1]) + C[:, 0] * (A[:, 1] - B[:, 1]))
    sa, sb, sc = (A * A).sum(1), (B * B).sum(1), (C * C).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = (sa * (B[:, 1] - C[:, 1]) + sb * (C[:, 1] - A[:, 1]) + sc * (A[:, 1] - B[:, 1])) / dd
        cy = (sa * (C[:, 0] - B[:, 0]) + sb * (A[:, 0] - C[:, 0]) + sc * (B[:, 0] - A[:, 0])) / dd
        R = np.hypot(A[:, 0] - cx, A[:, 1] - cy)
    okc = (np.abs(dd) > 1e-9) & np.isfinite(R) & (R >= r_min) & (R <= 50)
    with np.errstate(invalid="ignore"):
        rc = np.abs(np.hypot(P[None, :, 0] - cx[:, None], P[None, :, 1] - cy[:, None]) - R[:, None])
    cc = np.where(okc, (rc < tol).sum(1), -1)
    il, ic = int(np.argmax(cl)), int(np.argmax(cc))
    if cl[il] >= cc[ic]:
        best_n, best, best_m = int(cl[il]), rl[il] < tol, ("line", q[il], nrm[il])
    else:
        best_n, best, best_m = int(cc[ic]), rc[ic] < tol, ("circle", np.array([cx[ic], cy[ic], R[ic]]))
    if best_n < min_inl:
        return None, None
    for _ in range(2):
        m2 = _refine(best_m, P[best])
        if m2[0] == "circle" and m2[1][2] < r_min:
            break
        nb = _resid(m2, P) < tol
        if nb.sum() < min_inl:
            break
        best_m, best = m2, nb
    Q = P[best]
    if np.hypot(*(Q.max(0) - Q.min(0))) < min_len:
        return None, None
    return best_m, best


def sample_curve(mdl, Q, step=0.02):
    """inlier 점 Q 가 덮는 범위만 모델 위에서 step 간격 점으로"""
    if mdl[0] == "line":
        _, q, nrm = mdl; d = np.array([nrm[1], -nrm[0]])
        t = (Q - q) @ d; ts = np.arange(t.min(), t.max() + 1e-9, step)
        return q + np.outer(ts, d)
    cx, cy, R = mdl[1]
    a = np.arctan2(Q[:, 1] - cy, Q[:, 0] - cx)
    a0 = np.angle(np.mean(np.exp(1j * a)))                               # 가운데 각도 기준으로 펴기
    da = np.angle(np.exp(1j * (a - a0)))
    angs = a0 + np.arange(da.min(), da.max() + 1e-9, step / R)
    return np.c_[cx + R * np.cos(angs), cy + R * np.sin(angs)]


def fit_area_lines(m, undist_ground, roi_row=180, cell=2, x_max=1.6, step=0.02, w_min=0.35, w_max=0.85, tol=0.025,
                   lshift=0.0, lshift_rmax=2.0, par_tol=0.0, prefer="", w_split=0.62,
                   geo_opp_k=0.30, geo_close_frac=0.65, geo_par=0.20, geo_keep_k=0.35):
    """area mask -> 왼쪽·오른쪽 곡선(원호/직선) 바닥 점 (X 앞, Y 왼쪽, 뒷축 기준 m).
    undist_ground(u, v) = 원본 픽셀 -> 바닥 (왜곡 보정 포함). 반환 (X, Y), info"""
    (lu, lv), (ru, rv) = row_extremes(m, roi_row, cell)
    info = dict(L=None, R=None, nL=0, nR=0, wd=float("nan"), pts_L=None, pts_R=None, lshift=False, par=float("nan"), ldrop="")
    for side, (u, v) in (("L", (lu, lv)), ("R", (ru, rv))):
        if not len(u):
            continue
        X, Y = undist_ground(u, v)
        f = np.isfinite(X) & np.isfinite(Y) & (X > 0) & (X < x_max)
        mdl, inl = fit_curve(X[f], Y[f], tol=tol)
        if mdl is None:
            continue
        Q = np.c_[X[f], Y[f]][inl]
        # 12-04 도균: 왼쪽 곡선이 우회전 모양(원 중심이 곡선 오른쪽, R <= lshift_rmax)이면 안쪽(오른쪽)으로 lshift 만큼
        #   = 반지름을 lshift 줄임 (중심 쪽으로 평행 이동)
        if side == "L" and lshift > 0 and mdl[0] == "circle" and mdl[1][2] <= lshift_rmax and mdl[1][1] < Q[:, 1].mean():
            mdl = ("circle", np.array([mdl[1][0], mdl[1][1], mdl[1][2] - lshift])); info["lshift"] = True
        info[side] = mdl; info["n" + side] = int(inl.sum()); info["pts_" + side] = sample_curve(mdl, Q, step)
    if info["L"] is not None and info["R"] is not None:   # 두 곡선 사이 거리(중앙값)가 이상하면 점이 많은 쪽만
        A, B = info["pts_L"], info["pts_R"]
        dmin = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
        info["wd"] = float(np.median(dmin))
        # 12-04 도균: 두 곡선이 평행한지 = 겹치는 앞뒤 구간에서 거리 (최대 - 최소). 평행 아니면 오른쪽 기준 (왼쪽 버림)
        ov = (A[:, 0] >= B[:, 0].min()) & (A[:, 0] <= B[:, 0].max())
        if ov.sum() >= 5:
            info["par"] = float(dmin[ov].max() - dmin[ov].min())
        def bend(side):
            model = info[side]
            if model[0] == "line":
                return 0.0
            _, cy, radius = model[1]
            near = info["pts_" + side]
            return np.sign(cy - near[np.argmin(near[:, 0]), 1]) / radius

        kL, kR = bend("L"), bend("R")
        opposing = kL * kR < 0 and min(abs(kL), abs(kR)) > geo_opp_k
        closes = dmin.min() < w_min * geo_close_frac
        nonparallel = np.isfinite(info["par"]) and info["par"] > (par_tol or geo_par)
        bad_width = not w_min <= info["wd"] <= w_max
        fork = prefer in ("L", "R")
        if opposing or closes or nonparallel or bad_width or (fork and info["wd"] > w_split):
            if fork:
                keep = prefer
            elif kL < -geo_keep_k and (kR >= 0 or abs(kR) >= abs(kL)):
                keep = "L"  # outside of a right bend
            elif kR > geo_keep_k and (kL <= 0 or abs(kL) >= abs(kR)):
                keep = "R"
            else:
                keep = "L" if info["nL"] >= info["nR"] else "R"
            drop = "R" if keep == "L" else "L"
            info[drop] = info["pts_" + drop] = None
            info["ldrop"] = ("prefer_" + keep if fork else "geometry") if drop == "L" else ""
    out = [info["pts_" + s] for s in ("L", "R") if info["pts_" + s] is not None]
    Pts = np.vstack(out) if out else np.zeros((0, 2))
    return (Pts[:, 0], Pts[:, 1]), info
