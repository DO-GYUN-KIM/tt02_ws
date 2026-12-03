"""한 번 주행을 위에서 본 그림/GIF로. python viz.py"""
import math, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from matplotlib.animation import FuncAnimation, PillowWriter
try:
    import koreanize_matplotlib  # noqa
except ImportError:
    pass
import avoid_sim as A

COL = {"A": "#00b894", "E": "#257de0", "C": "#f47230"}
NAME = {"A": "A 1차 방식(고정 차선변경)", "E": "E 격자 동적계획", "C": "C Frenet 후보"}


def track(ax, B):
    for y in (-A.YELLOW, A.YELLOW):
        ax.axhline(y, color="#e0b000", lw=2)
    for y in (-0.26, 0.26):
        for s in np.arange(-2, 6.5, 0.35):
            ax.plot([s, s + 0.2], [y, y], color="#bbbbbb", lw=1.5)
    for s, d in B:
        ax.add_patch(Rectangle((s - A.BOX / 2, d - A.BOX / 2), A.BOX, A.BOX, color="#8b5a2b", alpha=0.85))
    ax.set_xlim(-2.1, 6.1); ax.set_ylim(-0.9, 0.9); ax.set_aspect("equal")
    ax.set_xlabel("진행 거리 s [m]"); ax.set_ylabel("옆 위치 d [m]")


def body(x, y, th):
    c, s = math.cos(th), math.sin(th); P = []
    for u, v in ((A.BODY[0], -A.BODY[2]), (A.BODY[1], -A.BODY[2]), (A.BODY[1], A.BODY[2]), (A.BODY[0], A.BODY[2])):
        P.append((x + u * c - v * s, y + u * s + v * c))
    return P


def static(B, runs, title, fn):
    fig, ax = plt.subplots(figsize=(11, 3.2)); track(ax, B)
    for p, r in runs.items():
        T = r["traj"]; ax.plot(T[:, 1], T[:, 2], color=COL[p], lw=2, label=f"{NAME[p]}: 충돌 {r['n_coll']}회")
        if len(r.get("mem", [])) and p != "A":
            ax.scatter(r["mem"][:, 0], r["mem"][:, 1], s=2, color=COL[p], alpha=0.5)
        x, y, th = T[-1, 1:4]; ax.add_patch(Polygon(body(x, y, th), fill=False, ec=COL[p], lw=1.5))
    ax.legend(loc="upper left", fontsize=8, ncol=3); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(fn, dpi=130); plt.close(fig)


def gif(B, r, p, fn, every=10):
    T = r["traj"]; plans = r["plans"]
    fig, ax = plt.subplots(figsize=(10, 2.9)); track(ax, B)
    line, = ax.plot([], [], color=COL[p], lw=2); plan_l, = ax.plot([], [], "--", color=COL[p], lw=1)
    car = Polygon(body(*T[0, 1:4]), fill=False, ec="k", lw=1.5); ax.add_patch(car)
    txt = ax.text(-2.0, 0.8, "", fontsize=8, va="top")
    ax.set_title(f"{NAME[p]} — 점선 = 그 순간 계획한 경로, 결과 {r['result']}", fontsize=9)
    idx = list(range(0, len(T), every)) + [len(T) - 1] * 10

    def up(i):
        t = T[i, 0]; line.set_data(T[:i + 1, 1], T[:i + 1, 2]); car.set_xy(body(*T[i, 1:4]))
        pl = [q for q in plans if q[0] <= t + 1e-9]
        if pl and pl[-1][1] is not None:
            S, D = pl[-1][1]; m = S < A.S_FINISH; plan_l.set_data(S[m], D[m])
        txt.set_text(f"t={t:4.1f} s  v={T[i, 4]:.2f} m/s")
        return line, plan_l, car, txt
    an = FuncAnimation(fig, up, frames=idx, blit=False)
    an.save(fn, writer=PillowWriter(fps=10)); plt.close(fig)
