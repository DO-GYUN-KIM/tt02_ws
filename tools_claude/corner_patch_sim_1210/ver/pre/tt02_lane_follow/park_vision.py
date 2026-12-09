"""주차용 카메라 계산 (ROS 없음, lane_points_node 와 오프라인 재생이 같은 함수를 씀). 2026-12-04.

1) stop_line_cands: 학습 모델 stop_line 상자를 '버리지 않고' 모두 바닥(뒷축 기준)으로 투영해서 넘김.
   예전에는 가장 아래 상자 하나의 가운데 거리만 냈다. 12-03 저녁 bag 에서는 그 상자가 트랙 밖 왼쪽 흰 줄
   (차 왼쪽 0.66~1.13 m) 이었다 [측정, 결과_주차_1203저녁.md 9절]. 옆 위치를 같이 넘겨 주차 노드가 차로 안인지 본다.
2) entry_line: 원본 영상의 밝은 선 픽셀(주변보다 밝음)을 바닥에 투영해서, 차 오른쪽에 차로와 거의 나란한
   가장 가까운 직선 = 칸 입구선을 RANSAC 으로 찾음. 이 트랙은 칸 입구 쪽 차로 경계가 노란 선이라 색으로 거르지 않음
   (s_max 기본 255 = 끔. 흰 선만 쓰려면 s_max 35: 흰 테이프 S 4~16, 노란 S 50~79 [측정 12-01·12-03 영상]). 카메라 깊이를 차선 추정 psi0 로 2~3 m 늘려 계산하지 않고
   이 선에서 바로 잰다 (psi0 는 +5~+12° 치우침 [측정 9.3 절]).
좌표: 뒷축 가운데, X 앞, Y 왼쪽 [m]. ground(u, v) 는 왜곡 보정된 픽셀 -> (X, Y) (lane_points_node.ground 와 같은 식).
"""
import math
import numpy as np
import cv2


def ground_xy(K, veh, u, v):
    """왜곡 보정된 픽셀 (u, v) -> 바닥 (X 앞, Y 왼쪽) [m], 뒷축 기준. 카메라 장착값은 vehicle.yaml (veh).
    lane_points_node 와 entry_line_node 가 같이 씀."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p = math.radians(veh.cam_pitch_deg); yaw = math.radians(veh.cam_yaw_deg)
    xo = (u - cx) / fx; yo = (v - cy) / fy            # 광학 좌표 (오른쪽, 아래, 앞=1)
    fwd = math.cos(p) - yo * math.sin(p)               # 차 기준 앞 성분
    down = math.sin(p) + yo * math.cos(p)              # 아래 성분
    left = -xo
    t = np.where(down > 1e-3, veh.cam_h / np.maximum(down, 1e-3), np.nan)
    Xc, Yc = t * fwd, t * left
    cs, sn = math.cos(yaw), math.sin(yaw)
    return veh.cam_x + Xc * cs - Yc * sn, veh.cam_y + Xc * sn + Yc * cs


def stop_line_cands(boxes, scores, classes, K, D, ground, cls_id=2, conf=0.4):
    """반환 list of [X 가운데, Y 가운데, X 아래끝(가까운 쪽), X 위끝(먼 쪽), 점수]. 투영이 안 되는 상자는 뺌."""
    out = []
    if boxes is None or len(boxes) == 0:
        return out
    ok = (np.asarray(classes) == cls_id) & (np.asarray(scores) >= conf)
    for (x1, y1, x2, y2), s in zip(np.asarray(boxes, float)[ok], np.asarray(scores, float)[ok]):
        uc = (x1 + x2) / 2
        q = cv2.undistortPoints(np.array([[[uc, (y1 + y2) / 2]], [[uc, y2]], [[uc, y1]]], np.float32), K, D, P=K).reshape(-1, 2)
        X, Y = ground(q[:, 0].astype(float), q[:, 1].astype(float))
        if not np.all(np.isfinite(X[:2])):
            continue
        xf = float(X[2]) if np.isfinite(X[2]) else float('inf')
        out.append([float(X[0]), float(Y[0]), float(X[1]), xf, float(s)])
    return out


def white_ground_points(bgr, K, D, ground, roi_row, contrast=35.0, v_min=150, s_max=255, blur=31, max_pts=4000, step=2):
    """밝은 선 바닥 픽셀 -> 바닥 점 (X, Y). contrast: 주변 평균보다 이만큼 밝아야, v_min: 밝기 하한, s_max: 채도 상한(255 = 끔).
    step 픽셀 간격으로 성기게 봄 (Jetson 부하)."""
    sub = bgr[roi_row::step, ::step]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    loc = cv2.blur(v, (max(3, blur // step) | 1, max(3, blur // step) | 1))
    m = (v - loc > contrast) & (v >= v_min) & (hsv[:, :, 1] <= s_max)
    r, c = np.nonzero(m)
    if len(r) == 0:
        return np.zeros((0, 2))
    if len(r) > max_pts:
        i = np.linspace(0, len(r) - 1, max_pts).astype(int); r, c = r[i], c[i]
    px = np.c_[c * step, roi_row + r * step].astype(np.float32).reshape(-1, 1, 2)
    q = cv2.undistortPoints(px, K, D, P=K).reshape(-1, 2)
    X, Y = ground(q[:, 0].astype(float), q[:, 1].astype(float))
    f = np.isfinite(X)
    return np.c_[X[f], Y[f]]


def entry_line(P, x_lo, x_hi, y_lo, y_hi, max_angle_deg, tol, min_inliers, iters=300, seed=0):
    """P: 바닥 흰 점. 차 오른쪽 띠(y_lo..y_hi, X x_lo..x_hi) 안에서 기울기 |b| <= tan(max_angle) 인 직선 Y = a + b X 들을
    차례로 찾고(찾은 점은 빼고 다시), 그중 차에 가장 가까운(a 가 가장 큰 = 가장 왼쪽) 선을 입구선으로 고름.
    반환 None 또는 dict(a, b, x_lo, x_hi, n, rms)."""
    m = (P[:, 0] >= x_lo) & (P[:, 0] <= x_hi) & (P[:, 1] >= y_lo) & (P[:, 1] <= y_hi)
    Q = P[m]
    if len(Q) < min_inliers:
        return None
    rng = np.random.default_rng(seed); tb = math.tan(math.radians(max_angle_deg)); lines = []
    for _ in range(3):                                   # 나란한 선 최대 3개 (입구선, 칸 뒷선, 다른 선)
        if len(Q) < min_inliers:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(Q), 2, replace=False)
            dx = Q[j, 0] - Q[i, 0]
            if abs(dx) < 0.05:
                continue
            b = (Q[j, 1] - Q[i, 1]) / dx
            if abs(b) > tb:
                continue
            a = Q[i, 1] - b * Q[i, 0]
            d = np.abs(Q[:, 1] - (a + b * Q[:, 0])) / math.sqrt(1 + b * b)
            n = int((d < tol).sum())
            if best is None or n > best[0]:
                best = (n, a, b)
        if best is None or best[0] < min_inliers:
            break
        _, a, b = best
        d = np.abs(Q[:, 1] - (a + b * Q[:, 0])) / math.sqrt(1 + b * b); inl = d < tol
        b, a = np.polyfit(Q[inl, 0], Q[inl, 1], 1)       # 최소제곱으로 다듬기
        if abs(b) <= tb:
            r = Q[inl, 1] - (a + b * Q[inl, 0])
            lines.append(dict(a=float(a), b=float(b), x_lo=float(Q[inl, 0].min()), x_hi=float(Q[inl, 0].max()),
                              n=int(inl.sum()), rms=float(np.sqrt(np.mean(r ** 2)))))
        Q = Q[~inl]
    if not lines:
        return None
    return max(lines, key=lambda L: L['a'])
