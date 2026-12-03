"""지정 (run, 시각) 근처 카메라 프레임(왜곡 보정본)을 모아 한 장으로. 프레임은 label_1124/frames (검출 스레드 산출물)."""
import sys, csv, pathlib, numpy as np, cv2
L = pathlib.Path(r"D:\도균\2026-2 공부\모빌리티응용설계2\TT-02 SECOND PROJECT\label_1124\frames")
W = pathlib.Path(__file__).resolve().parents[1]; O = W / "out" / "obstacles"
idx = list(csv.DictReader(open(L / "index.csv", encoding="utf-8")))
def imread(p): return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
def near(run, t):
    rs = [r for r in idx if r["run"] == run]
    r = min(rs, key=lambda r: abs(float(r["t_rel"]) - t))
    return r, imread(L / run / "undist" / r["file"])
req = [a.split("@") for a in sys.argv[2:]]
tiles = []
for run, t in req:
    r, im = near(run, float(t))
    im = cv2.resize(im, (400, 300))
    cv2.putText(im, f"{run[4:8]} t={float(r['t_rel']):.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    tiles.append(im)
while len(tiles) % 3: tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(O / (sys.argv[1] + ".jpg")))
