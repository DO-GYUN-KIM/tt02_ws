# 대회 맵 PDF -> 노란 선 / 흰 선 마스크 (1 px = 5 mm), 좌표계: 원점 = 검은 바탕 왼쪽 아래, x 오른쪽, y 위쪽 [m]
import sys, numpy as np, pymupdf, cv2, json, pathlib
W = pathlib.Path(__file__).resolve().parents[1]
RES = 0.005  # m/px
d = pymupdf.open(W / "input" / "map.pdf"); p = d[0]
dr = p.get_drawings()
bg = [g for g in dr if g.get("fill") and round(g["fill"][0], 2) == 0.13][0]["rect"]
S = 10.0 / bg.width  # m/pt
print("bg pt", bg, "m/pt", S, "height m", bg.height * S)
zoom = S / RES  # px/pt
def mask_for(pred):
    sh = pymupdf.Shape(p)  # unused
    pix_w = int(round(bg.width * zoom)); pix_h = int(round(bg.height * zoom))
    # 색으로 분리: 페이지 렌더 후 색 문턱
    return pix_w, pix_h
mat = pymupdf.Matrix(zoom, zoom)
pix = p.get_pixmap(matrix=mat, clip=bg, alpha=False)
img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3]
r, g, b = [img[:, :, i].astype(int) for i in range(3)]
yel = (r > 180) & (g > 140) & (b < 90)
wht = (r > 200) & (g > 200) & (b > 200)
np.savez_compressed(W / "out" / "map_masks.npz", yel=yel, wht=wht, res=RES)
cv2.imwrite(str(W / "out" / "map_yel.png"), (yel * 255).astype(np.uint8))
print("img", img.shape, "yellow px", yel.sum(), "white px", wht.sum())
