"""열린 루프 1단: bag 에 기록된 /lane/points (차가 실제로 받은 점) + 기록 v_enc -> '현재 차 방식' 노드 그대로 -> 조향.
녹화 /lane_follow/steer_rad, /drive 와 같은 장면끼리 비교. 인식은 빼고 '코드·파라미터·시간' 만 본다.
python ol_car.py [bag,...] [--cfg bag|song2]
출력 out/ol_car_<cfg>.csv (장면별), out/ol_car_<cfg>_summary.csv"""
import sys, pathlib, argparse
import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carnode as CN  # noqa
OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
CC = HERE.parent.parent / "corner_classic_1203" / "ol_auto"
BAGS = ["lane_run_1203_134903", "lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184934_area",
        "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"]
L = 0.257; LX = 0.283


def icp_curv(bag):
    """ICP(LiDAR) 뒷축 경로 곡률 (지도 무관). ol_auto 캐시 재사용. 반환 t, kappa, v"""
    from scipy.ndimage import gaussian_filter1d as gf
    f = CC / f"{bag}_in.npz"
    if not f.exists():
        return None
    O = np.load(f)["icp"]; t = O[:, 0]; x, y, yaw = O[:, 1], O[:, 2], np.unwrap(O[:, 3])
    hx, hy = np.gradient(x), np.gradient(y); mv = np.hypot(hx, hy) > 0.005
    kk = np.abs(gf(np.gradient(yaw), 2) / np.maximum(np.hypot(hx, hy), 1e-4)); mv &= kk < 0.3
    off = np.angle(np.mean(np.exp(1j * (np.arctan2(hy, hx) - yaw))[mv])); h = yaw + off
    rx, ry = x - LX * np.cos(h), y - LX * np.sin(h)
    xs, ys = gf(rx, 3), gf(ry, 3)
    ds = np.hypot(np.gradient(xs), np.gradient(ys)); spd = ds / np.maximum(np.gradient(t), 1e-3)
    hh = np.unwrap(np.arctan2(np.gradient(ys), np.gradient(xs))); kap = np.gradient(hh) / np.maximum(ds, 1e-3)
    kap = gf(np.nan_to_num(np.where(ds > 0.003, kap, np.nan)), 2)
    return t, kap, gf(spd, 2)


def pairs(d):
    """각 steer 출력 -> 그 직전에 받은 /lane/points (깊이 1 BEST_EFFORT: 마지막 것만 처리). 같은 점을 두 번 쓰지 않음"""
    st = d["steer"]; pt = d["pts_t"]; dbg = d["dbg"]
    idx = np.searchsorted(pt, st[:, 0], side="right") - 1
    out = []; used = -1
    for j, i in enumerate(idx):
        if i < 0 or i == used:
            continue
        used = i; out.append((j, i))
    return out, dbg


import os
NSKIP = int(os.environ.get("NSKIP", "2"))   # 후보 = 다음 점 메시지부터 NSKIP 개 (건너뜀은 한 번에 NSKIP-1 개까지)
JSD = float(os.environ.get("JIT_SD", "0")); JSEED = int(os.environ.get("JIT_SEED", "0"))
TMODE = "rec"   # rec = steer 기록 시각 / hdr = 점 header stamp + bag별 상수 (기록기 지연 흔들림 제거)


def run(bag, cfg):
    d = np.load(HERE / "bagx" / f"{bag}.npz")
    if cfg == "bag":
        lf, veh, note = CN.bag_params(bag)
        if os.environ.get("NODE_TAU_ACT"): lf["tau_act"] = float(os.environ["NODE_TAU_ACT"]); note.append(f"tau_act {lf['tau_act']}")
        if os.environ.get("NODE_TAU_CAM"): lf["tau_cam"] = float(os.environ["NODE_TAU_CAM"]); note.append(f"tau_cam {lf['tau_cam']}")
    else:
        lf, veh = CN.song2_params(); note = ["song2 현재 설정"]
    nd = CN.make_lane_follow(lf, veh)
    off = np.r_[0, np.cumsum(d["pts_n"])]
    st = d["steer"]; dr = d["drive"]; dbg = d["dbg"]; pt = d["pts_t"]
    rows = []; used = -1; nalt = 0
    FIX = None
    if os.environ.get("PIDX_FROM"):
        _F = pd.read_csv(HERE / "out" / os.environ["PIDX_FROM"]); _F = _F[_F.bag == bag]
        FIX = dict(zip(np.round(_F.t.values, 6), _F.pidx.values))
    JIT = np.random.default_rng(JSEED).normal(0, JSD, len(st))   # 시간 흔들기 시험 (기본 0)
    ii = np.searchsorted(pt, st[:, 0], side="right") - 1
    pf = HERE / "bagx" / f"{bag}_proc.npy"
    proc = np.load(pf)[:, 1] / 1000.0 if (pf.exists() and len(np.load(pf)) == len(pt)) else np.zeros(len(pt))   # lane_points 처리 시간 (점 메시지와 같은 순서)
    c_hdr = float(np.percentile((st[:, 0] - d["pts_st"][ii] - (proc[ii] if TMODE == "proc" else 0.0))[ii >= 0], 10))
    import copy
    # 기록기가 steer_rad 를 늦게 받기 시작함(토픽 발견 지연): 첫 steer 전에 받은 점은 노드가 이미 처리했으므로 먼저 넣음(비교 안 함)
    if TMODE == "kf":   # 노드 콜백 간격을 기록 k_far 저역통과에서 복원 (kf_dt.py), 못 구한 장면은 steer 기록 간격
        import kf_dt
        dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]
        TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    pre = np.nonzero(pt < st[0, 0] - 0.15)[0]
    for i in pre:
        CN.step(nd, d["pts_xy"][off[i]:off[i + 1]], pt[i] if TMODE == "rec" else d["pts_st"][i] + c_hdr + (proc[i] if TMODE == "proc" else 0.0), dbg[0, 8]); used = i
    for j in range(len(st)):
        t_now = st[j, 0]; v_meas = dbg[j, 8]
        # 기록 순서가 어긋남(bag 기록 지연 0~150 ms): 아직 안 쓴 점 메시지 중 수신 시각 t_now+0.2 s 안 후보 최대 4개를
        # 각각 넣어 보고, 기록된 추적 상태(debug e0·psi0·k0)와 가장 맞는 것을 그 장면 입력으로 고른다.
        dflt_j = int(np.searchsorted(pt, t_now, side="right") - 1)
        # 후보는 기록 시각 기준 기본값 ±1 안에서만 (넓게 두면 정적 장면에서 고르기가 앞으로 밀려 재생이 0.2 s 앞서 감 - 확인함)
        cand = [i for i in range(max(used + 1, dflt_j - 1), min(dflt_j + 2, len(pt)))]
        if FIX is not None:     # 짝을 기준 실행(현재 설정)에서 고른 것으로 고정 (설정 비교를 짝 차이와 섞지 않음)
            fi = FIX.get(round(float(st[j, 0]), 6))
            cand = [int(fi)] if fi is not None and fi > used else []
        if not cand:
            continue
        best = None
        for i in cand:
            n2 = copy.deepcopy(nd) if len(cand) > 1 else nd
            P = d["pts_xy"][off[i]:off[i + 1]]
            if TMODE == "kf":
                tn = TK[j] + JIT[j]
            else:
                tn = (t_now if TMODE == "rec" else d["pts_st"][i] + c_hdr + (proc[i] if TMODE == "proc" else 0.0)) + JIT[j]
            dcmd, v, db = CN.step(n2, P, tn, v_meas)
            sc = abs(db[0] - dbg[j, 1]) + abs(db[1] - dbg[j, 2]) + 0.1 * abs(db[2] - dbg[j, 3]) + abs(dcmd - st[j, 1])
            if best is None or sc < best[0] - 1e-9:
                best = (sc, i, n2, dcmd, db, len(P))
        sc, i, nd, dcmd, db, n = best
        dflt = int(np.searchsorted(pt, t_now, side="right") - 1)
        nalt += int(i != dflt); used = i
        k = np.searchsorted(dr[:, 0], t_now, side="right")
        rows.append(dict(bag=bag, t=t_now, npts=n, pidx=i, v_enc=v_meas, rec=st[j, 1], rep=dcmd,
                         drv=dr[k, 1] if k < len(dr) else np.nan, mode_rec=dbg[j, 7], mode_rep=db[6],
                         e0_rec=dbg[j, 1], e0_rep=db[0], k0_rec=dbg[j, 3], k0_rep=db[2]))
    note.append(f"시간순과 다른 점 메시지 고른 장면 {nalt}/{len(rows)}")
    D = pd.DataFrame(rows)
    ic = icp_curv(bag)
    if ic is not None:
        D["kap"] = np.interp(D.t, ic[0], ic[1], left=np.nan, right=np.nan)
    else:
        D["kap"] = np.nan
    return D, note


def summ(D):
    out = []
    for bag, g in D.groupby("bag", sort=False):
        g = g[g.v_enc > 0.12]
        e = (g.rep - g.rec).abs()
        cor = g[g.kap < -0.6]; stt = g[g.kap.abs() < 0.2]
        r = dict(bag=bag, frames=len(g), corr=np.corrcoef(g.rep, g.rec)[0, 1] if len(g) > 5 else np.nan,
                 err_med=e.median(), err_p95=e.quantile(0.95), corner_frames=len(cor),
                 opp_rec=100 * (cor.rec > 0.05).mean() if len(cor) else np.nan,
                 opp_rep=100 * (cor.rep > 0.05).mean() if len(cor) else np.nan,
                 st_rec=100 * (stt.rec.abs() > np.radians(10)).mean() if len(stt) else np.nan,
                 st_rep=100 * (stt.rep.abs() > np.radians(10)).mean() if len(stt) else np.nan,
                 mode_same=100 * (g.mode_rec == g.mode_rep).mean())
        r["opp_diff"] = abs(r["opp_rep"] - r["opp_rec"]) if len(cor) else np.nan
        r["pass"] = bool(r["corr"] >= 0.95 and r["err_med"] <= 0.02 and r["err_p95"] <= 0.06 and (not len(cor) or r["opp_diff"] <= 2))
        out.append(r)
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("bags", nargs="?", default=",".join(BAGS)); ap.add_argument("--cfg", default="bag"); ap.add_argument("--tmode", default="rec")
    a = ap.parse_args(); TMODE = a.tmode
    allD = []
    for b in a.bags.split(","):
        D, note = run(b, a.cfg); allD.append(D); print(b, len(D), note, flush=True)
    D = pd.concat(allD); D.to_csv(OUT / f"ol_car_{a.cfg}_{a.tmode}{os.environ.get('TAG', '')}.csv", index=False, encoding="utf-8-sig")
    S = summ(D); S.to_csv(OUT / f"ol_car_{a.cfg}_{a.tmode}{os.environ.get('TAG', '')}_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(S.round(3).to_string())
