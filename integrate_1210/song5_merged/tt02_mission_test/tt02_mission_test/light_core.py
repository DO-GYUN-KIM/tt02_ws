"""신호등 앞면 색 판단 (ROS 없음).

문제 (도균 12-09): 이 신호등은 옆면에도 불이 있음. 정지선 가까이 가면 앞면·옆면이 YOLO 상자 하나에 같이 들어가서
옆면 불 색으로 go / stop 이 나옴 (12-08 녹화 174016 8.0~8.4 s: 앞면 초록, 옆면 빨강, 상자 하나).
방법: YOLO 상자는 "신호등이 여기 있다" 로만 쓰고, 색은 상자 안 픽셀로 직접 봄.
  1) 켜진 불 픽셀 = 밝고(V) 색이 진한(S) 픽셀, 색상(H)으로 빨강·노랑·초록
  2) 같은 색 픽셀을 덩어리로 묶음 (불 하나 = 덩어리 하나)
  3) 신호등은 늘 차 오른쪽 -> 앞면은 상자 오른쪽, 옆면은 왼쪽에 보임 -> 가장 오른쪽 덩어리 = 앞면 불
값은 모두 cfg (mission.yaml light: 아래).
"""
import numpy as np
import cv2

COLORS = ('red', 'yellow', 'green')
CODE = {None: 0, 'red': 1, 'yellow': 2, 'green': 3}


def default_cfg():
    return dict(s_min=30, v_min=180, lit_v90=230,   # 12-10 방법1: 켜진 불 가운데는 하얗게 날아가 채도가 낮음 -> s_min 낮추고, 덩어리 밝기 상위 10%(p90) >= lit_v90 인 것만 켜진 불
                pick='right',                    # 'right' = 켜진 불 중 가장 오른쪽 (앞면). 'bright' = 예전 (앞면 줄 안 평균 밝기 최대). 되돌리기: s_min 90, v_min 150, lit_v90 0, pick bright
                h_red_lo=10, h_red_hi=160,        # 빨강 = H <= h_red_lo 또는 H >= h_red_hi (OpenCV H 0~179)
                h_yel=(11, 35), h_grn=(40, 95),
                min_area_frac=0.004, min_px=4,   # 덩어리 최소 크기 (상자 넓이 비율, 픽셀)
                col_tol=0.25,                    # 앞면 줄 = 가장 오른쪽 덩어리에서 상자 폭의 이 비율 안
                pad_frac=0.0, side='right')      # pad 0: 상자 밖 물체(뒤의 콘 등)가 잡히지 않게 (12-08 182507)      # side: 앞면이 상자 어느 쪽인지 (신호등이 차 오른쪽 -> right)


def lamp_blobs(crop_bgr, c):
    """crop 안 불 덩어리 목록 [(색, 중심 u, 중심 v, 넓이, 평균 밝기 V)]"""
    if crop_bgr is None or crop_bgr.size == 0:
        return []
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    lit = (S >= c['s_min']) & (V >= c['v_min'])
    masks = {'red': lit & ((H <= c['h_red_lo']) | (H >= c['h_red_hi'])),
             'yellow': lit & (H >= c['h_yel'][0]) & (H <= c['h_yel'][1]),
             'green': lit & (H >= c['h_grn'][0]) & (H <= c['h_grn'][1])}
    amin = max(c['min_px'], c['min_area_frac'] * crop_bgr.shape[0] * crop_bgr.shape[1])
    out = []
    for col, m in masks.items():
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x0, wk = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_WIDTH]
            # 상자 좌우 끝에 닿는 덩어리 = 상자 밖에서 걸친 물체 (불은 신호등 몸통 안에 있어 끝에 안 닿음)
            if st[k, cv2.CC_STAT_AREA] >= amin and x0 > 0 and x0 + wk < crop_bgr.shape[1]:
                vv = V[lab == k]
                out.append((col, float(cen[k][0]), float(cen[k][1]), int(st[k, cv2.CC_STAT_AREA]), float(vv.mean()), float(np.percentile(vv, 90))))
    return out


def front_color(img_bgr, box, c=None):
    """img 전체 + YOLO 상자 (u1, v1, u2, v2) -> (앞면 색 또는 None, 덩어리 목록 (상자 기준 좌표))"""
    c = {**default_cfg(), **(c or {})}     # 노드가 안 넘긴 값(lit_v90, pick 등)은 기본값
    h, w = img_bgr.shape[:2]
    u1, v1, u2, v2 = box
    p = c['pad_frac'] * (u2 - u1)
    a, b = int(max(0, u1 - p)), int(min(w, u2 + p))
    cr = img_bgr[int(max(0, v1)):int(min(h, v2)), a:b]
    bl = lamp_blobs(cr, c)
    if c.get('lit_v90', 0) > 0:
        bl = [x for x in bl if x[5] >= c['lit_v90']]     # 꺼진 렌즈(어두움)·옆면 불 빠짐
    if not bl:
        return None, bl
    if c.get('pick', 'bright') == 'right':
        pick = max(bl, key=lambda x: x[1]) if c['side'] == 'right' else min(bl, key=lambda x: x[1])
        return pick[0], bl
    # 꺼진 불도 렌즈 색이 보임 (12-08 녹화: 초록 켜짐인데 노랑 렌즈가 잡힘) -> 앞면 줄 안에서 가장 밝은 덩어리 = 켜진 불
    tol = c.get('col_tol', 0.25) * cr.shape[1]
    if c['side'] == 'right':
        edge = max(x[1] for x in bl); col_bl = [x for x in bl if x[1] >= edge - tol]
    else:
        edge = min(x[1] for x in bl); col_bl = [x for x in bl if x[1] <= edge + tol]
    pick = max(col_bl, key=lambda x: x[4])
    return pick[0], bl
