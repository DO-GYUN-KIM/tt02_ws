"""제어기만 재생: 기록 debug 의 lp(추적기 출력) -> 노드 corner() + PurePursuit (song2 코드) -> 조향, 기록 steer 와 비교.
추적기를 빼고 '제어기·시간' 만 맞는지 본다. 시간 = kf_dt 복원 간격 (못 구하면 steer 기록 간격)."""
import sys, numpy as np, pandas as pd
import carnode as CN, kf_dt
import ol_car as O


def run(bag, tmode="kf"):
    d = np.load(CN.HERE / "bagx" / f"{bag}.npz"); st = d["steer"]; dbg = d["dbg"]
    lf, veh, _ = CN.bag_params(bag)
    nd = CN.make_lane_follow(lf, veh)
    dtk = kf_dt.kf_dt(bag, d); dr = np.r_[0.0, np.diff(st[:, 0])]
    T = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr)) if tmode == "kf" else st[:, 0]
    rows = []
    for j in range(len(st)):
        CN.RN.CLOCK[0] = T[j]
        lp = dbg[j, 1:5].astype(float); mode = int(dbg[j, 7]); v = dbg[j, 8]; vset = 0.4
        if mode == 5:     # lost: 노드는 직전 조향 유지
            dd = nd.F.last[0]; nd.F.ctrl.hist.add(T[j], dd); rows.append((st[j, 0], v, st[j, 1], dd)); continue
        dmax = nd.veh.max_left if nd.F.last[0] > 0 else nd.veh.max_right
        if abs(nd.F.last[0]) > 0.7 * dmax: vset = min(vset, 0.45)
        lpc = nd.corner(lp, None)
        dd, vv, info = nd.F.ctrl.step(lpc, T[j] - 0.1, T[j], v, vset); nd.F.last = (dd, vv)
        rows.append((st[j, 0], v, st[j, 1], dd))
    D = pd.DataFrame(rows, columns=["t", "v", "rec", "rep"]); D["bag"] = bag
    return D


if __name__ == "__main__":
    out = []
    for b in (sys.argv[1].split(",") if len(sys.argv) > 1 else O.BAGS):
        for tm in ("kf", "rec"):
            D = run(b, tm); g = D[D.v > 0.12]; e = (g.rep - g.rec).abs()
            out.append(dict(bag=b, tmode=tm, n=len(g), corr=np.corrcoef(g.rep, g.rec)[0, 1], med=e.median(), p95=e.quantile(.95), p99=e.quantile(.99)))
            if tm == "kf": D.to_csv(CN.HERE / "out" / f"ctrl_only_{b}.csv", index=False)
    S = pd.DataFrame(out); print(S.round(4).to_string()); S.to_csv(CN.HERE / "out/ctrl_only_summary.csv", index=False)
