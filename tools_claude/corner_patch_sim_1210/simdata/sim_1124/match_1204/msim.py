"""닫힌 루프: 실제 bag 과 같은 출발 위치·같은 속도(녹화값)에서 '현재 차 방식' 노드(그대로)로 sim 을 돌려 실제 궤적과 비교.
좌표 = 도면(v2 위치). 시간축 = LiDAR 위치 시각(pose_v2 t).
  - 장면 시각: 실제 노드 콜백(kf 복원 간격, steer 기록에 맞춤) / 촬영 시각 = 짝 지은 점 header stamp + bag 상수 + det_car 시각 맞춤 dt
  - 조향: 노드 명령 -> (12-03 drive 표, bag 의 /drive vs /drive/output_us 에서 맞춤) µs -> vehicle.yaml 실측 표(µs->실제 바퀴 각)
          -> 지연: 명령->µs 기록 지연 중앙값 + µs->곡률 0.18 s (steer_map_1204, LiDAR 수신 지연 포함) 순수 지연
  - 속도: 실제 v2 경로 속도(시간 함수) 그대로. 노드 v_meas = 기록 v_enc
  - 인식: rec = 그 장면 실제 /lane/points 를 실제 위치에서 도면으로 옮긴 뒤 sim 위치에서 다시 차 기준으로 (재투영)
          new = detmodel.New (실측 맞춤 검출 모델) / old = detmodel.Old (옛 _detect_emp 흉내)
python msim.py BAG [rec|new|old] [seed]  -> out/cl_<bag>_<det>_<seed>.npz"""
import sys, math, json
import numpy as np
import pandas as pd
import mcommon as M
import carnode as CN
import kf_dt

DT_FIT = {"lane_run_1203_135732": 0.12}      # det_car 시각 맞춤 결과 (out/det_real.json 에서 읽음, 없으면 0)
import os
STEER_DELAY = float(os.environ.get("STEER_D", "0.08"))   # µs -> 바퀴 순수 지연 [s]. 12-04 저녁부터 기본 0.08 (LiDAR 지연 0.07~0.15 s 를 뺀 실측 순수값, 12절). 예전 기본 0.18 은 LiDAR 지연 포함
NODE_TAU_ACT = os.environ.get("NODE_TAU_ACT"); NODE_TAU_CAM = os.environ.get("NODE_TAU_CAM")   # 노드 파라미터 덮기 (지연 조합 시험)
TAG = os.environ.get("CL_TAG", "")
STEER_TAU = 0.15                              # 그 뒤 1차 지연 [s] [측정: 193549·193800 µs vs v2 곡률 맞춤 지연 0.16~0.18 + 1차 0.15, 이득 0.92~0.97]
WB = 0.257


def us_map(d):
    """12-03 drive 노드의 각도 -> µs (bag 기록에서): 좌우 따로 1차식, 기록 범위로 자름"""
    us = d["us"]; dr = d["drive"]; i = np.searchsorted(dr[:, 0], us[:, 0]) - 1; ok = i >= 0
    s = dr[i[ok], 1]; u = us[ok, 1]; lat = us[ok, 0] - dr[i[ok], 0]
    pl = np.polyfit(s[s > 0.01], u[s > 0.01], 1) if (s > 0.01).sum() > 5 else [740, 1603]
    pr = np.polyfit(s[s < -0.01], u[s < -0.01], 1) if (s < -0.01).sum() > 5 else [740, 1603]
    lo, hi = u.min(), u.max()
    c0 = np.median(u[np.abs(s) < 0.005]) if (np.abs(s) < 0.005).any() else 1603
    def f(a):
        v = np.polyval(pl, a) if a > 0.005 else (np.polyval(pr, a) if a < -0.005 else c0)
        return float(np.clip(v, lo, hi))
    return f, float(np.median(lat))


def wheel_from_us():
    V = CN.VEH_SONG2; a = np.array(V["steer_angle_rad"]); u = np.array(V["steer_us"])
    return lambda us: float(np.interp(us, u, a))


class Reproj:
    """실제 장면 점 -> 도면 -> sim 차 기준"""
    def __init__(self, d, po, dtf):
        self.d = d; self.po = po; self.off = np.r_[0, np.cumsum(d["pts_n"])]; self.c = M.capture_offset(d) + dtf

    def pts(self, i, sx, sy, sh):
        po = self.po; tc = self.d["pts_st"][i] + self.c
        rx, ry, rh = (np.interp(tc, po["t"], po[k]) for k in ("x", "y", "h"))
        Pc = self.d["pts_xy"][self.off[i]:self.off[i + 1]].astype(float)
        c, s = math.cos(rh), math.sin(rh)
        W = np.c_[rx + c * Pc[:, 0] - s * Pc[:, 1], ry + s * Pc[:, 0] + c * Pc[:, 1]]
        Q = M.to_car(W, sx, sy, sh)
        return Q[((Q[:, 0] - 0.30) <= 1.30) & (np.abs(Q[:, 1]) <= 0.60) & (Q[:, 0] > 0.3)]


def run(bag, det="rec", seed=0, t_max=None):
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); st = d["steer"]; dbg = d["dbg"]
    rj = json.load(open(M.HERE / "out/det_real.json", encoding="utf-8")).get("bags", {})
    dtf = float(rj.get(bag, {}).get("dt", DT_FIT.get(bag, 0.0)))
    po = M.pose_v2(bag)
    K = pd.read_csv(M.HERE / "out/ol_car_bag_kf.csv"); K = K[K.bag == bag]
    pidx = dict(zip(np.round(K.t.values, 6), K.pidx.values))
    dtk = kf_dt.kf_dt(bag, d); dr_ = np.r_[0.0, np.diff(st[:, 0])]
    TK = st[0, 0] + np.cumsum(np.where(np.isfinite(dtk), dtk, dr_))
    fus, cmd_lat = us_map(d); u2a = wheel_from_us()
    # 출발: 실제 차가 움직이기 시작하기 0.5 s 전 위치
    mv = np.nonzero(po["v"] > 0.05)[0]; t0 = po["t"][max(mv[0] - 5, 0)]
    t_end = po["t"][mv[-1]] if t_max is None else min(po["t"][mv[-1]], t0 + t_max)
    x, y, h = (float(np.interp(t0, po["t"], po[k])) for k in ("x", "y", "h"))
    if seed > 0:   # 출발 흔들기 (위치 sd 2 cm, 방향 sd 1°): 결과가 출발 오차에 얼마나 민감한지
        r0 = np.random.default_rng(1000 + seed); x += r0.normal(0, 0.02); y += r0.normal(0, 0.02); h += math.radians(r0.normal(0, 1.0))
    lf, veh, _ = CN.bag_params(bag)
    if NODE_TAU_ACT: lf["tau_act"] = float(NODE_TAU_ACT)
    if NODE_TAU_CAM: lf["tau_cam"] = float(NODE_TAU_CAM)
    nd = CN.make_lane_follow(lf, veh)
    rng = np.random.default_rng(seed)
    if det == "rec":
        RP = Reproj(d, po, dtf)
    else:
        import detmodel as DM
        Pw, kind, side, tr = __import__("det_car").truth()
        cam = M.CamGeom(d["K"]); D = DM.make(det, cam, Pw, kind, side, tr, rng)
    trk = M.Track()
    # 장면 목록 (실제 콜백), 촬영 시각
    off_c = M.capture_offset(d) + dtf
    ev = []
    for j in range(len(st)):
        i = pidx.get(round(st[j, 0], 6))
        if i is None: continue
        tc = d["pts_st"][int(i)] + off_c                     # 촬영 (위치 시간축)
        tcb = st[j, 0] + dtf                                 # 콜백 (위치 시간축)
        if t0 - 1.0 <= tcb <= t_end: ev.append((tc, tcb, j, int(i)))
    hist = []                                                # (적용 시각, 바퀴 각)
    DTs = 0.005; t = t0; ei = 0; delta = 0.0
    caps = {}                                                # 촬영 순간 sim 위치
    path = []; cmds = []
    ev.sort(key=lambda e: e[1])
    capq = sorted(ev, key=lambda e: e[0]); ci = 0
    while t < t_end:
        while ci < len(capq) and capq[ci][0] <= t:
            caps[capq[ci][2]] = (x, y, h); ci += 1
        while ei < len(ev) and ev[ei][1] <= t:
            tc, tcb, j, i = ev[ei]; ei += 1
            sx, sy, sh = caps.get(j, (x, y, h))
            if det == "rec":
                P = RP.pts(i, sx, sy, sh)
            else:
                ii, _, _ = trk.nearest(sx, sy)
                P = D.detect(sx, sy, sh, int(ii[0]), 1 / 30)
            dc, _, db = CN.step(nd, P, TK[j], dbg[j, 8])
            a = u2a(fus(dc))
            hist.append((tcb + cmd_lat + STEER_DELAY, a)); cmds.append((tcb, dc, st[j, 1], a))
        while len(hist) > 1 and hist[1][0] <= t:
            hist.pop(0)
        if hist and hist[0][0] <= t:
            delta += min(1.0, DTs / STEER_TAU) * (hist[0][1] - delta)
        v = float(np.interp(t, po["t"], po["v"]))
        x += v * math.cos(h) * DTs; y += v * math.sin(h) * DTs; h += v * math.tan(delta) / WB * DTs
        t += DTs
        if int(round(t / DTs)) % 4 == 0:
            path.append((t, x, y, h, delta, v))
    path = np.array(path); cmds = np.array(cmds)
    np.savez(M.HERE / "out" / f"cl{TAG}_{bag}_{det}_{seed}.npz", path=path, cmds=cmds, t0=t0, t_end=t_end)
    return path, cmds


if __name__ == "__main__":
    bag = sys.argv[1]; det = sys.argv[2] if len(sys.argv) > 2 else "rec"; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    p, c = run(bag, det, seed)
    print(bag, det, seed, "sim 길이", round(float(np.sum(np.hypot(np.diff(p[:, 1]), np.diff(p[:, 2])))), 2), "m, 장면", len(c))
