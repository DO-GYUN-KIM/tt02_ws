"""area model (seg_area_v2p, 1 class drivable_area) -> 주행 영역 경계 픽셀 = 노란 선 안쪽 가장자리.
lane_points_node 의 lane_source: area / hybrid 에서 씀. 12-03 drivable thread.

입력: TrtSeg.infer 가 돌려준 영역 픽셀 좌표 (U, V) (원본 = 왜곡 보정 전 픽셀). 출력도 원본 픽셀 좌표.
  - 영역 픽셀을 cell px 격자에 다시 찍어 작은 mask 를 만든 뒤, 가장자리(mask - erode)만 남김
  - 화면 좌우 끝, ROI 행(seg_roi_row) 근처, 화면 맨 아래는 "선"이 아니라 시야 끝이므로 버림
  - 가장 큰 덩어리 하나만 씀 (떨어진 작은 조각 = 오검출)
검증: 학교컴 lo_3 원본 frame 에서 v2p 로 확인 (raw 입력 vs 보정 입력 mask IoU 0.996, n=9) [측정]
"""
import numpy as np
import cv2


def area_mask_small(U, V, w=640, h=480, cell=2):
    W, H = w // cell, h // cell
    m = np.zeros((H, W), np.uint8)
    if len(U):
        m[np.clip((V / cell).astype(int), 0, H - 1), np.clip((U / cell).astype(int), 0, W - 1)] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))       # proto 업샘플 틈 메우기
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:                                                                  # 가장 큰 덩어리만
            m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return m


def area_edges(U, V, roi_row=180, w=640, h=480, cell=2, border_px=4):
    """-> (u, v) 원본 픽셀 좌표의 경계점, 그리고 작은 mask (hybrid 용)"""
    m = area_mask_small(U, V, w, h, cell)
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
