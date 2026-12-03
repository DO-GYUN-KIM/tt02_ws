"""위에서 본 애니메이션 (GIF). 사용: python animate.py 경로 제어기 속도 검출 [seed]
왼쪽: 트랙 전체 + 차 궤적. 오른쪽: 차 주변 확대 (점 = 이번 영상에서 검출된 노란 점, 빨간 + = pure pursuit 목표점).
[시뮬레이션] 화면이다. 실측 아님.
"""
import sys, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
import world
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False

route, ctrl, v, det = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
import os; world.MAP_ALL = os.environ.get("MAP_ALL") == "1"
LAY = os.environ.get("LAYOUT")
from obstacles_sim import load_layout
OB = load_layout(LAY, cones=True) if LAY else None
r = world.run(route, ctrl, v, det, seed, log=True, obs=OB, avoid=bool(LAY), cone_mode=bool(LAY))
S = r["summary"]; tr = r["track"]; cp = r["car"]; R = r["rows"][::6]
print(S)
NAMES = {"S": "Stanley(1차 설정 비슷)", "PP0": "PP 기본", "PP1": "PP+지연보상+LPF", "PP2": "PP1+(가) 미리 꺾기·감속", "PP2f": "PP1+(가) 미리 꺾기"}

fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
for a in (a0, a1):
    a.set_facecolor("#1b1b1b"); a.plot(tr.yel[:, 0], tr.yel[:, 1], ",", color="#e8c100")
    a.plot(tr.xy[:, 0], tr.xy[:, 1], "--", color="#888", lw=.6); a.set_aspect("equal")
a0.set_xlim(0, 10); a0.set_ylim(0, 6); a0.set_xticks([]); a0.set_yticks([])
if OB is not None:
    for a in (a0, a1):
        for cx, cy, sx, sy in OB.B:
            a.add_patch(plt.Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, fc="#ff6d00", ec="k", alpha=.9))
        if len(OB.C): a.plot(OB.C[:, 0], OB.C[:, 1], "^", color="#ff3d00", ms=4)
lid1, = a1.plot([], [], ".", color="#e040fb", ms=2)
trail, = a0.plot([], [], "-", color="#00e5ff", lw=1.2)
trail1, = a1.plot([], [], "-", color="#00e5ff", lw=1.2)
car0 = Polygon(np.zeros((4, 2)), closed=True, fc="#ff4081", ec="w", lw=.5); a0.add_patch(car0)
car1 = Polygon(np.zeros((4, 2)), closed=True, fc="none", ec="#ff4081", lw=1.5); a1.add_patch(car1)
pts1, = a1.plot([], [], ".", color="#76ff03", ms=3)
tgt1, = a1.plot([], [], "+", color="red", ms=12, mew=2)
txt = a0.text(2.0, 3.0, "", color="w", fontsize=9, va="center", family="Malgun Gothic")
fig.suptitle(f"[시뮬레이션] 경로 {route} · {NAMES.get(ctrl, ctrl)} · 설정 {v} m/s · {'인식 대신 지도 경로' if world.MAP_ALL else '검출 흉내 ' + det}  →  {S['status']}, 이탈 {S['dep_events']}회", fontsize=10)

def body(x, y, th):
    cs, sn = math.cos(th), math.sin(th)
    loc = np.array([[-0.06, 0.10], [0.37, 0.10], [0.37, -0.10], [-0.06, -0.10]])   # 뒷축 기준 차체 대략 (길이 ~0.43 m, 폭 ~0.2 m) [가정]
    return np.c_[x + loc[:, 0] * cs - loc[:, 1] * sn, y + loc[:, 0] * sn + loc[:, 1] * cs]

xs, ys = [q["x"] for q in R], [q["y"] for q in R]
def upd(i):
    q = R[i]
    trail.set_data(xs[:i + 1], ys[:i + 1]); trail1.set_data(xs[:i + 1], ys[:i + 1])
    b = body(q["x"], q["y"], q["th"]); car0.set_xy(b); car1.set_xy(b)
    L_ = q.get("lid", np.zeros((0, 2))); lid1.set_data(L_[:, 0], L_[:, 1])
    pts1.set_data(q["pts"][:, 0], q["pts"][:, 1]); tgt1.set_data([q["tgx"]], [q["tgy"]])
    a1.set_xlim(q["x"] - 1.2, q["x"] + 1.2); a1.set_ylim(q["y"] - 1.2, q["y"] + 1.2)
    txt.set_text(f"t {q['t']:5.1f} s\n속도 {q['v']:.2f} m/s\n조향 {math.degrees(q['delta']):+5.1f}°\n가운데 오차 {100*q['e']:+5.1f} cm\n인식 {q['mode']}\n옆 이동 {q.get('offset', 0):+.2f} m")
    return trail, trail1, car0, car1, pts1, tgt1, txt

ani = FuncAnimation(fig, upd, frames=len(R), blit=False)
out = world.W / "out" / f"anim_{route}_{ctrl}_{v}_{det}{'_지도' if world.MAP_ALL else ''}_s{seed}{('_' + LAY) if LAY else ''}.gif"
ani.save(out, writer=PillowWriter(fps=10), dpi=72)
print(out)
