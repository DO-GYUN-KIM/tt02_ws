import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import world
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
route, ctrl, v, det = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
r = world.run(route, ctrl, v, det, 0, log=True)
print(r["summary"])
tr = r["track"]; R = r["rows"]
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
for a in ax:
    a.plot(tr.yel[:, 0], tr.yel[:, 1], ",", color="gold")
    a.plot(tr.xy[:, 0], tr.xy[:, 1], "w--", lw=.6)
    a.plot([q["x"] for q in R], [q["y"] for q in R], "c-", lw=1)
    a.set_facecolor("#222"); a.set_aspect("equal")
import os; tz = float(os.environ.get("TZ_T", R[-1]["t"])); Rz = [q for q in R if q["t"] <= tz]; xe, ye = Rz[-1]["x"], Rz[-1]["y"]
ax[1].set_xlim(xe - 1.5, xe + 1.5); ax[1].set_ylim(ye - 1.5, ye + 1.5)
for q in Rz[-60::6]:
    ax[1].plot(q["pts"][:, 0], q["pts"][:, 1], ".", ms=2)
    ax[1].plot(q["tgx"], q["tgy"], "r+")
fig.savefig(world.W / "out" / "dbg.png", dpi=90)
for q in Rz[-80::5]:
    print(round(q["t"], 2), q["mode"], q["npts"], round(q["d_cmd"], 3), round(q["delta"], 3), round(q["e"], 3), round(q["v"], 2))
