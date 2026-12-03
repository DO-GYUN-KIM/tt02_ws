# 코너 노란 선 원호 맞춤: 박스 안 노란 픽셀을 원점 후보로부터의 반경으로 두 무리(안/바깥)로 나눠 원 맞춤
import numpy as np, pathlib
W = pathlib.Path(__file__).resolve().parents[1]
m = np.load(W / "out" / "map_masks.npz"); Y = m["yel"]; R = float(m["res"]); H = Y.shape[0]
iy, ix = np.nonzero(Y); X = (ix + 0.5) * R; Yu = (H - iy - 0.5) * R

def kasa(x, y):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]; b = x**2 + y**2
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]; return cx, cy, np.sqrt(c + cx**2 + cy**2)

# 각 코너: (이름, 사분면 선택 함수: 안쪽 선이 휘는 영역)
boxes = {
 "TR": lambda x, y: (x > 8.6) & (y > 4.4),
 "BR": lambda x, y: (x > 8.6) & (y < 1.6) & (x > 8.95),
 "BL": lambda x, y: (x < 1.8) & (y < 1.6) & (x < 1.5),
 "TL": lambda x, y: (x < 1.8) & (y > 4.4) & (y < 5.4),
}
out = {}
for k, f in boxes.items():
    s = f(X, Yu); x, y = X[s], Yu[s]
    # 곡선 부분만: 직선 좌표(정수 근처 반복)를 피하려면 두 방향 모두에서 변하는 점 -> 반복 맞춤
    cx, cy, r = kasa(x, y)
    for it in range(6):
        d = np.hypot(x - cx, y - cy)
        ang = np.arctan2(y - cy, x - cx)
        # 원 중심 기준 사분면 방향만 남김
        q = {"TR": (ang > 0) & (ang < np.pi/2), "BR": (ang < 0) & (ang > -np.pi/2),
             "BL": (ang < -np.pi/2), "TL": (ang > np.pi/2)}[k]
        dd = d[q]
        thr = np.median(dd)
        res = []
        for sel in (dd < thr, dd >= thr):
            xs, ys = x[q][sel], y[q][sel]
            res.append(kasa(xs, ys) + (len(xs),))
        cx = np.mean([res[0][0], res[1][0]]); cy = np.mean([res[0][1], res[1][1]])
    out[k] = dict(inner=[round(v, 3) for v in res[0][:3]], outer=[round(v, 3) for v in res[1][:3]], n=[res[0][3], res[1][3]])
    print(k, out[k])
