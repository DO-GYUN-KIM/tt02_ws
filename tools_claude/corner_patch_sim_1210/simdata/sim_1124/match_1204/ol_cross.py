"""열린 루프 교차 확인: '현재 방식 sim 복제본'(corner_classic ol_auto 의 B_오늘) 이 실차 기록보다 코너 반대 조향이 많았던 원인 분리.
  A) 차 코드 + 기록 점            (ol_car.py kf 결과 재사용)
  B) 차 코드 + CPU B_v4 점        (sim 복제본이 쓴 입력: 학교컴 CPU, 왜곡 보정 영상, 노랑만, 2 cm BEV)  -> 입력 차이 몫
  C) sim 복제본 + 기록 점          (sim3 multihyp 추적기, ICP 움직임, 지연 보상 끔)                  -> 코드 차이 몫
  D) sim 복제본 + CPU B_v4 점      (= 예전 ol_auto 조건)
모두 같은 장면(steer 기록 시각), 같은 지표. python ol_cross.py -> out/ol_cross.csv, out/ol_cross_summary.csv"""
import sys, pathlib
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
P = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(1, str(P / "bc_1203"))
import carnode as CN  # noqa
import ol_car as O  # noqa


def cpu_pts(cache, k):
    import importlib
    bev = importlib.import_module("bev")
    ii, jj = np.nonzero(cache["bev"][k]); return np.c_[bev.X0 + (ii + .5) * bev.RES, bev.Y0 + (jj + .5) * bev.RES]


def run(bag):
    d = np.load(HERE / "bagx" / f"{bag}.npz"); st = d["steer"]; dbg = d["dbg"]
    off = np.r_[0, np.cumsum(d["pts_n"])]; pt = d["pts_t"]
    cache = dict(np.load(O.CC / f"{bag}_in.npz"))
    ct = cache["cam_t"]
    rows = {}
    # --- 차 코드 (A 는 ol_car kf 결과에서)
    for src in ("cpu",):
        lf, veh, _ = CN.bag_params(bag); nd = CN.make_lane_follow(lf, veh)
        last_k = -1
        for j in range(len(st)):
            k = int(np.searchsorted(ct, st[j, 0] - 0.05, side="right") - 1)   # 그 시각 직전 카메라 장면 (노드 처리 ~50 ms 가정)
            if k < 0 or k == last_k: continue
            last_k = k
            dd, _, _ = CN.step(nd, cpu_pts(cache, k), st[j, 0], dbg[j, 8])
            rows.setdefault("B_차코드+CPU점", {})[j] = dd
    # --- sim 복제본
    sys.path.insert(0, str(P / "corner_classic_1203")); sys.path.insert(0, str(P / "bc_1203"))
    sys.path.insert(0, str(P / "tt02_bags_1124/analysis_1124/scripts"))
    import openloop as OL, cc, world
    from run5 import B as BV
    SLC = cc.SLC; SLC.predict_motion = OL.truth_motion
    O_ = cache["icp"]; t = O_[:, 0]; h, rx, ry = OL.rear_traj(t, O_[:, 1], O_[:, 2], O_[:, 3]); OL.TRAJ.update(t=t, x=rx, y=ry, h=h)
    ic = O.icp_curv(bag); vI = np.interp(st[:, 0], ic[0], ic[2])
    for name, src in (("C_복제본+기록점", "rec"), ("D_복제본+CPU점", "cpu")):
        ctrl = world.make_ctrl("PP2", tau_cam_assumed=0.0, tau_act_assumed=0.05, **{**BV.get("ctrl_kw", {}), "delay_comp": False})
        Fo = cc.make_follower(BV)(ctrl, SLC.LaneParams(), tau_act=0.05)
        last = -1
        for j in range(len(st)):
            tk = st[j, 0]
            if tk < t[0] or tk > t[-1]: continue
            if src == "rec":
                i = int(np.searchsorted(pt, tk, side="right") - 1)
                if i < 0 or i == last: continue
                last = i; pts = d["pts_xy"][off[i]:off[i + 1]].astype(float); tim = d["pts_st"][i] + M_off(d)
            else:
                k = int(np.searchsorted(ct, tk - 0.05, side="right") - 1)
                if k < 0 or k == last: continue
                last = k; pts = cpu_pts(cache, k); tim = ct[k]
            dc, _, _ = Fo.on_frame(pts, tim, tim, float(vI[j]), 0.6)
            rows.setdefault(name, {})[j] = dc
    A = pd.read_csv(HERE / "out/ol_car_bag_kf.csv"); A = A[A.bag == bag]
    out = []
    kap = np.interp(st[:, 0], ic[0], ic[1], left=np.nan, right=np.nan)
    base = pd.DataFrame(dict(bag=bag, t=st[:, 0], rec=st[:, 1], v=dbg[:, 8], kap=kap))
    for name, r in rows.items():
        b = base.copy(); b["name"] = name; b["rep"] = b.index.map(r); out.append(b.dropna(subset=["rep"]))
    a = base.merge(A[["t", "rep"]], on="t", how="inner"); a["name"] = "A_차코드+기록점"; out.append(a)
    return pd.concat(out)


def M_off(d):
    it = d["img_t"]; return float(np.median(it[:, 0] - it[:, 1]) - 0.0526)


def summ(D):
    out = []
    for (bag, name), g in D.groupby(["bag", "name"], sort=False):
        g = g[g.v > 0.12]; cor = g[g.kap < -0.6]; stt = g[g.kap.abs() < 0.2]
        out.append(dict(bag=bag, name=name, n=len(g), corr=np.corrcoef(g.rep, g.rec)[0, 1], err_med=(g.rep - g.rec).abs().median(),
                        opp_rec=100 * (cor.rec > 0.05).mean(), opp_rep=100 * (cor.rep > 0.05).mean(),
                        st10_rec=100 * (stt.rec.abs() > np.radians(10)).mean(), st10_rep=100 * (stt.rep.abs() > np.radians(10)).mean()))
    return pd.DataFrame(out)


if __name__ == "__main__":
    bags = sys.argv[1].split(",") if len(sys.argv) > 1 else O.BAGS
    D = pd.concat([run(b) for b in bags]); D.to_csv(HERE / "out/ol_cross.csv", index=False, encoding="utf-8-sig")
    S = summ(D); S.to_csv(HERE / "out/ol_cross_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220); print(S.round(3).to_string())
    print(S.groupby("name")[["corr", "opp_rec", "opp_rep", "st10_rec", "st10_rep"]].mean().round(2).to_string())
