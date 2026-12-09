"""열린 루프 그림: 기록 조향 vs (1) 제어기만 재생 (2) 추적기 포함 재생. bag 하나."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mcommon as M
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
bag = sys.argv[1] if len(sys.argv) > 1 else "lane_run_1203_193549"
A = pd.read_csv(M.HERE / "out/ol_car_bag_kf.csv"); A = A[A.bag == bag]
C = pd.read_csv(M.HERE / f"out/ctrl_only_{bag}.csv")
t0 = C.t.min()
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(C.t - t0, C.rec, "k-", lw=2, label="차 기록 /lane_follow/steer_rad")
ax[0].plot(C.t - t0, C.rep, "c--", lw=1.2, label="제어기만 재생 (기록 추적기 출력 lp 입력)")
ax[0].set_ylabel("조향 [rad]"); ax[0].legend(fontsize=8, loc="lower left"); ax[0].set_title(f"{bag} 열린 루프: 같은 코드·같은 입력")
ax[1].plot(A.t - t0, A.rec, "k-", lw=2, label="차 기록")
ax[1].plot(A.t - t0, A.rep, "r-", lw=1, label="추적기 포함 재생 (기록 /lane/points 입력)")
cor = A.kap < -0.6
ax[1].scatter(A.t[cor] - t0, np.full(cor.sum(), -0.36), s=4, c="#d4a017", label="코너 장면 (ICP 곡률 < -0.6)")
ax[1].set_ylabel("조향 [rad]"); ax[1].set_xlabel("시간 [s]"); ax[1].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(M.HERE / f"fig/ol_{bag[-6:]}.png", dpi=130); print("ok")
