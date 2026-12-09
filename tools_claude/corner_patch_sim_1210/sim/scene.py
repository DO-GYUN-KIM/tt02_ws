import sys, math, pickle, numpy as np, pandas as pd, cv2
from mcap_ros2.reader import read_ros2_messages
from PIL import Image, ImageDraw, ImageFont
FONT = ImageFont.truetype('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 22)
U = '/mnt/user-data/uploads/TT-02/tt02_ws_song4/run_snapshot_1208/'
BAG = {'143933': U + 'bags_1209/bags_song5/race_run_1209_143933/race_run_1209_143933_0.mcap',
       'm141201': U + 'manual_1203_141201/manual_1203_141201_0.mcap'}
tag = sys.argv[1]; times = [float(x) for x in sys.argv[2].split(',')]; outp = sys.argv[3]; notes = sys.argv[4].split('|')
a = pd.read_csv(f'/tmp/ev/out/{tag}_pre.csv'); b = pd.read_csv(f'/tmp/ev/out/{tag}_post.csv')
Pa = pickle.load(open(f'/tmp/ev/out/{tag}_pre_pts.pkl', 'rb')); Pb = pickle.load(open(f'/tmp/ev/out/{tag}_post_pts.pkl', 'rb'))
d = pickle.load(open(f'/tmp/ev/data/{tag}.pkl', 'rb')); K, D = d['K'], d['D']
from mcap.reader import make_reader
st = make_reader(open(BAG[tag], 'rb')).get_summary().statistics.message_start_time / 1e9
abs0 = Pa[0][0]
want = [st + t for t in times]
cams = {}
for m in read_ros2_messages(BAG[tag], topics=['/camera/image_raw/compressed']):
    tt = m.log_time_ns / 1e9
    for w in want:
        if abs(tt - w) < 0.04 and (w not in cams or abs(tt - w) < abs(cams[w][0] - w)):
            cams[w] = (tt, bytes(m.ros_msg.data))
    if tt > max(want) + 1: break
H, P_, CX = 0.218, math.radians(20.7), 0.30
def proj(X, Y):
    fwd = X - CX; z = fwd * math.cos(P_) + H * math.sin(P_); yo = -fwd * math.sin(P_) + H * math.cos(P_)
    pts = np.c_[-Y, yo, z].astype(np.float64); ok = z > 0.05
    uv, _ = cv2.projectPoints(pts[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2)
def arc(delta, L=1.2):
    s = np.linspace(0, L, 60); k = math.tan(delta) / 0.257
    if abs(k) < 1e-4: return s, 0 * s
    return np.sin(k * s) / k, (1 - np.cos(k * s)) / k
rows = []
for t, w, note in zip(times, want, notes):
    i = int(np.argmin(np.abs(np.array([p[0] for p in Pa]) - w)))
    sa, sb = math.radians(a.steer[i]), math.radians(b.steer[i]); rec = a.rec[i]
    img = cv2.imdecode(np.frombuffer(cams[w][1], np.uint8), cv2.IMREAD_COLOR)
    lines = [(sa, (0, 0, 255)), (sb, (0, 200, 0))] + ([] if np.isnan(rec) else [(math.radians(rec), (255, 255, 255))])
    for dl, c in lines:
        X, Y = arc(dl); uv = proj(X, Y).astype(np.int32); cv2.polylines(img, [uv], False, c, 4)
    # BEV 480x480: x fwd 0..1.6 m up, y -0.8..0.8
    bev = np.full((480, 480, 3), 30, np.uint8); sc = 480 / 1.6
    tp = lambda X, Y: np.c_[240 - Y * sc, 480 - X * sc].astype(np.int32)
    for gx in np.arange(0, 1.7, 0.5): cv2.line(bev, (0, int(480 - gx * sc)), (479, int(480 - gx * sc)), (70, 70, 70), 1)
    for pts, c in ((Pa[i][1], (80, 80, 255)), (Pb[i][1], (80, 220, 80))):
        for q in tp(pts[:, 0], pts[:, 1]): cv2.circle(bev, tuple(int(v) for v in q), 3, c, -1)
    for dl, c in lines:
        X, Y = arc(dl, 1.6); cv2.polylines(bev, [tp(X, Y)], False, c, 3)
    cv2.rectangle(bev, (240 - 26, 480 - int(0.3 * sc)), (240 + 26, 479), (200, 200, 200), 2)
    row = np.hstack([cv2.resize(img, (640, 480)), bev])
    im = Image.fromarray(cv2.cvtColor(np.vstack([np.zeros((70, 1120, 3), np.uint8), row]), cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
    carx = '' if np.isnan(rec) else f'   실제 차 {rec:+.1f}°'
    dr.text((10, 5), f'{tag} {t:.1f} s   패치 전(빨강) {a.steer[i]:+.1f}°   패치 후(초록) {b.steer[i]:+.1f}°{carx}   (+ = 왼쪽)', font=FONT, fill=(255, 255, 255))
    dr.text((10, 38), note, font=FONT, fill=(255, 230, 120))
    rows.append(np.array(im))
cv2.imwrite(outp, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(outp)
