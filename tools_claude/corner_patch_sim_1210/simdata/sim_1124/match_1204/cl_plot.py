"""닫힌 루프 그림: 도면 선 + 실제 v2 궤적 + sim 궤적(들) + 이탈 위치. python cl_plot.py OUT.png f1.npz [f2.npz ...]"""
import sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mcommon as M
import cl_eval as CE

plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False


def main(out, files):
    yel, wht = M.map_points(0.02); tr = M.Track()
    fig, ax = plt.subplots(figsize=(11, 6.8))
    ax.scatter(yel[:, 0], yel[:, 1], s=0.3, c="#d4a017", label="도면 노란 선")
    ax.scatter(wht[:, 0], wht[:, 1], s=0.3, c="#9aa0a6", label="도면 흰 선")
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    bag = None
    for k, f in enumerate(files):
        o, lat, kap, p = CE.evaluate(f, tr); bag = o["bag"]
        z = np.load(f); t0, t1 = float(z["t0"]), float(z["t_end"])
        if k == 0:
            po = M.pose_v2(bag); m = (po["t"] >= t0) & (po["t"] <= t1)
            ax.plot(po["x"][m], po["y"][m], "k-", lw=2.2, label="실제 궤적 (v2 위치)")
            for s in o["dep_real"]:
                i = int(np.argmin(np.abs(tr.s - s))); ax.plot(*tr.xy[i], "kx", ms=12, mew=3)
        nm = pathlib.Path(f).stem.split("_")[-2]
        ax.plot(p[:, 1], p[:, 2], "-", c=cols[k % 4], lw=1.4,
                label=f"sim ({nm}) 직선 RMS {o['rms_직선_cm']:.1f} / 코너 {o['rms_코너_cm']:.1f} cm, 이탈 {o['n_dep_sim']}")
        for s in o["dep_sim"]:
            i = int(np.argmin(np.abs(tr.s - s))); ax.plot(*tr.xy[i], "o", mfc="none", mec=cols[k % 4], ms=12, mew=2)
    ax.set_aspect("equal"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.set_title(f"{bag}: 같은 출발 위치·녹화 속도 닫힌 루프 (x = 실제 이탈, o = sim 이탈)")
    ax.legend(loc="upper right", fontsize=8, markerscale=8); ax.set_xlabel("x [m] (도면)"); ax.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(out, dpi=130); print(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
