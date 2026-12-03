# 주차(11번) 기하 검토: 대회 맵 PDF 치수 + CAD 차체 치수로, 전진/후진 주차가 한 번에 칸 안에 들어가는지 계산
# 좌표: 맵 왼쪽 아래 (0,0), x 오른쪽, y 위 [m]. 차 기준점 = 뒷차축 가운데.
import numpy as np, json, sys
# ---- 맵 [측정: map.pdf 벡터, 78.87 pt/m] ----
LANE_Y = 4.8425            # 위쪽 2차로 가운데 (차 진행 +x)
LANE_TOP = 5.0925          # 2차로 위쪽 노란 선 안쪽 끝 (선 5.0925~5.1125)
LANE_END_X = 8.13          # 2차로 막힌 끝 노란 선 안쪽
SLOT = dict(x0=6.626, x1=7.126, y0=3.970, y1=4.570)   # 1행 2열 선 안쪽 빈 공간 0.50 x 0.60
NEIGH = [dict(x0=6.106, x1=6.606), dict(x0=7.146, x1=7.646)]  # 1행 1열, 3열 (장애물)
# ---- 차 [CAD Assy3] ----
FRONT, REAR, HW = 0.3225, 0.053, 0.2086 / 2
WB = 0.257

def corners(x, y, th):
    c, s = np.cos(th), np.sin(th)
    pts = np.array([[FRONT, HW], [FRONT, -HW], [-REAR, -HW], [-REAR, HW]])
    return np.c_[x + pts[:, 0] * c - pts[:, 1] * s, y + pts[:, 0] * s + pts[:, 1] * c]

def slot_margin(x, y, th):
    """차체 네 모서리가 칸 안쪽에서 선까지 남는 최소 거리 (음수면 선 침범)"""
    P = corners(x, y, th)
    return min((P[:, 0] - SLOT['x0']).min(), (SLOT['x1'] - P[:, 0]).min(),
               (P[:, 1] - SLOT['y0']).min(), (SLOT['y1'] - P[:, 1]).min())

def box_hit(P, box_half):
    """옆 칸 장애물(칸 가운데 정사각형, 한 변 2*box_half) 과 겹침 여부 - 모서리 포함 근사(선분 샘플)"""
    if box_half <= 0: return False
    T = np.linspace(0, 1, 7)[:, None]; seg = np.vstack([P[i] + (P[(i + 1) % 4] - P[i]) * T for i in range(4)])
    for n in NEIGH:
        cx = (n['x0'] + n['x1']) / 2; cy = (SLOT['y0'] + SLOT['y1']) / 2
        if np.any((abs(seg[:, 0] - cx) < box_half) & (abs(seg[:, 1] - cy) < box_half)): return True
        # 상자 모서리가 차 안에 들어오는 경우는 상자가 차보다 작아 위 샘플로 대부분 잡힘 [근사]
    return False


def simulate(x0, y0, th0, segs, R_scale=1.0, box_half=0.15, ds=0.004, stop_err=0.0):
    """segs: ('arc', 방향 +1전진/-1후진, 반경 R_cmd(+좌,-우), 목표 헤딩 deg) 헤딩 도달까지 / ('line', 방향, 길이)
    R_scale: 실제 반경 = R_cmd * R_scale (조향 오차). stop_err: 마지막 구간 끝 거리 오차 [m]
    반환 dict: margin(칸 여유, 음수=선 침범), out(차로/끝선 넘음), hit(옆 칸 장애물), end"""
    x, y, th = x0, y0, th0; out = hit = False; path = [(x, y, th)]
    for i, sg in enumerate(segs):
        last = i == len(segs) - 1
        if sg[0] == 'line':
            _, d, L = sg; L = max(0.0, L + (stop_err if last else 0)); n = max(1, int(L / ds)); h = L / n; k = 0.0
            steps = [h] * n
        else:
            _, d, Rc, tgt = sg; Rt = Rc * R_scale; k = 1.0 / Rt
            dth = np.radians(tgt) - th; L = abs(dth * Rt); 
            if last: L = max(0.0, L + stop_err)
            n = max(1, int(L / ds)); steps = [L / n] * n
        for h in steps:
            th += d * h * k; x += d * h * np.cos(th); y += d * h * np.sin(th)
            P = corners(x, y, th)
            if P[:, 1].max() > LANE_TOP or P[:, 0].max() > LANE_END_X: out = True
            if P[:, 1].min() < SLOT['y1'] + 0.02 and box_hit(P, box_half): hit = True
            path.append((x, y, th))
    return dict(margin=slot_margin(x, y, th), out=out, hit=hit, end=(x, y, np.degrees(th)), path=np.array(path))
