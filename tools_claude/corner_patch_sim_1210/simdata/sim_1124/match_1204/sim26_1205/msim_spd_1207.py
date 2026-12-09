"""26절 닫힌 루프 sim (코너 구간별). msim.py 와 같은 차 모델·조향 사슬, 다른 점:
 - 코너 통과마다 따로: 실제 위치(코너 입구 2.0 s 전)에서 출발(흔들기 sd 2 cm·1°), 입구 후 4.0 s 까지. 앞 코너 이탈이 뒤로 번지지 않음.
 - 장면 = 실제 노드 조향 기록 시각, 짝 = 그 시각 전 마지막 /lane/points (ol_car 짝 표 없이 같은 규칙으로 모든 bag).
 - 차 코드: 12-03 bag = carnode(song2 스냅샷), 12-04 bag = carnode3(song3 zip). 설정은 bag 옆 yaml 사본.
 - 인식: rec(자기 bag 점 재투영, 예측 아님) / replay(실제 조향 µs 그대로, 차 모델 확인) / lib(맞춤용 bag 점 표본, 위치별 최근접) / ideal(보이는 도면 선) / new3(잡음 v3)
python msim26.py BAG DET SEEDS -> out26/<bag>_<det>.pkl (코너 통과별 결과)"""
import sys, os, math, json, pathlib, pickle
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; MH = HERE.parent
sys.path.insert(0, str(MH)); sys.path.insert(0, str(MH / "sim25_1205")); sys.path.insert(0, str(HERE))
bag = sys.argv[1]; DET = sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, 11))
IS04 = "_1204_" in bag
import carnode3 as CN; sys.modules["carnode"] = CN   # 12-07 Stanley 검토: 모든 녹화에 song3 코드
OVR = json.loads(os.environ.get("OVR", "{}")); CQ = json.loads(os.environ.get("CQ", "{}")); WIN = os.environ.get("WIN", "corner")
if "135732" in bag: os.environ["POSE_REALIGN"] = "1"
import mcommon as M, judge as J, msim as MS
OUT = pathlib.Path(os.environ.get("OUTDIR", str(HERE / "out26"))); OUT.mkdir(exist_ok=True)
SPD = os.environ.get("SPD", "pose")            # 27절: enc = 엔코더 속도
CARFIT = os.environ.get("CARFIT")              # 27절: 녹화 하나 빼고 맞춘 차 모델 json {bag: {Ku, d0}}
LIBALL = os.environ.get("LIBALL") == "1"
NODE = os.environ.get("NODE", "car")           # sim2real_1206: car = 현재 차 방식, lmt = 선 기억 추적(lmt_final.py)
if NODE == "lmt":
    sys.path.insert(0, str(HERE.parents[2] / "sim2real_1206" / "lmt_src")); import lmt_final as LMTM
DR = os.environ.get("DR") == "1"               # sim2real_1206: 모르는 값 흔들기 (seed 마다 뽑음)
VERR = float(os.environ.get("VERR", 0))       # sim2real_1206 30절: 노드가 받는 엔코더 속도 오차 U(-VERR, VERR) (DR 일 때 seed 마다)
SRULE = os.environ.get("SRULE")                 # 30절: "trig,bias_cm,jit_cm,hdeg" 남은 거리 규칙 (sim 전용, 차 코드 아님)
DR2 = os.environ.get("DR2")                     # 12-07: 조향반응_1207 측정 범위 흔들기 ("1"). DR2_TAU/DR2_SLEW="lo,hi", DR2_NOBB=1 이면 치우침·유격 0
ONLYC = os.environ.get("ONLYC")                 # sim2real_1206: 이 코너 번호(0부터)만
CAM_H, CAM_X, PITCH0 = 0.234, 0.30, 22.4        # 카메라 높이·뒷축에서 거리·차가 쓰는 pitch [12-04 align_1204 추정값]
SLEW = float(os.environ.get("SLEW", 0))         # 28절: 0 = 제한 없음       # 27절: 표본 = 같은 날 묶음의 다른 녹화 전부 (하나 빼기)
ENC_K = 0.000887                               # m/count (avoid_1203/code/CLAUDE.md, 12-03·12-04 위치 좋은 bag 에서 위치 속도와 일치 확인)


def enc_speed(d):
    e = d["enc"]; e = e[e[:, 3] >= 0]; t = e[:, 0]; c = e[:, 3] * ENC_K
    tg = np.arange(t[0] + 0.3, t[-1] - 0.3, 0.02)
    return tg, np.abs(np.interp(tg + 0.3, t, c) - np.interp(tg - 0.3, t, c)) / 0.6
STEER_DELAY, STEER_TAU, WB = float(os.environ.get("SDLY", MS.STEER_DELAY)), float(os.environ.get("STAU", MS.STEER_TAU)), 0.257
LEAD, TAIL = float(os.environ.get("LEAD", 2.0)), 5.0
SPDV = float(os.environ.get("SPDV", 0.4)); VCAP = float(os.environ.get("VCAP", 0.8)); VTAU = 0.3


def load(b):
    f = (HERE / "bagx" / f"{b}.npz") if (HERE / "bagx" / f"{b}.npz").exists() else (MH / "bagx" / f"{b}.npz")
    return dict(np.load(f))


def pose26(b):
    po = _pose26(b)
    if os.environ.get("POSECAM") == "1": po = camfix(b, po)
    return po


def camfix(b, po):
    """28절: 카메라 선 점을 도면에 맞춰 고친 위치(sim28_1206/cam). 카메라 장면 0.3 s 안에 없으면 LiDAR 그대로, camok=False"""
    from scipy.ndimage import median_filter
    O = np.load(HERE.parent / "sim28_1206" / "cam" / f"{b}.npz")["O"]; O = O[O[:, 10] > 0]
    po = dict(po); t = po["t"]
    if len(O) < 5: po["camok"] = np.zeros(len(t), bool); return po
    dx, dy, dh = median_filter(O[:, 5] - O[:, 1], 5), median_filter(O[:, 6] - O[:, 2], 5), median_filter(O[:, 7] - O[:, 3], 5)
    j = np.clip(np.searchsorted(O[:, 0], t), 1, len(O) - 1); near = np.minimum(np.abs(O[j, 0] - t), np.abs(O[j - 1, 0] - t)) < 0.3
    for k, dv in (("x", dx), ("y", dy), ("h", dh)): po[k] = np.where(near, po[k] + np.interp(t, O[:, 0], dv), po[k])
    po["camok"] = near; return po


def _pose26(b):
    f = HERE / "loc" / f"{b}_fuse.npy"
    if not f.exists(): return M.pose_v2(b)
    F = np.load(f); V = M.V
    D = M.tf(F[:, 1:3], *V.ITH_V2); yaw = np.unwrap(F[:, 3] + V.ITH_V2[0]); good = F[:, 4] >= 0.45
    hd = yaw + V.heading_offset_v2(D[good, 0], D[good, 1], yaw[good])
    rx, ry = D[:, 0] - M.LX * np.cos(hd), D[:, 1] - M.LX * np.sin(hd)
    v = np.r_[0, np.hypot(np.diff(rx), np.diff(ry)) / np.maximum(np.diff(F[:, 0]), 1e-3)]
    from scipy.ndimage import median_filter
    v = median_filter(v, 5)
    return dict(t=F[:, 0], x=rx, y=ry, h=hd, inl=F[:, 4], v=v)


def corners(tr, thr=0.8):
    from scipy.ndimage import uniform_filter1d
    k = uniform_filter1d(np.abs(tr.k), 15); on = k > thr; segs = []; i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]: j += 1
            if tr.s[j - 1] - tr.s[i] > 0.15: segs.append((float(tr.s[i]), float(tr.s[j - 1])))
            i = j
        else: i += 1
    return segs


def passages(po, tr, segs):
    """실제 궤적에서 코너 통과(입구 시각, 출구 시각, 코너 번호). 갈림 구역·위치 나쁜 곳 표시."""
    ii, _, _ = tr.nearest(po["x"], po["y"]); s = tr.s[ii]; out = []
    for ci, (a, b) in enumerate(segs):
        inside = (s >= a - 0.2) & (s <= b + 0.6) & (po["v"] > 0.05)
        idx = np.nonzero(inside)[0]
        if not len(idx): continue
        grp = np.split(idx, np.nonzero(np.diff(idx) > 5)[0] + 1)
        for g in grp:
            if len(g) < 5 or s[g[-1]] - s[g[0]] < 0.5 * (b - a): continue
            out.append(dict(corner=ci, s0=a, s1=b, t_in=float(po["t"][g[0]]), t_out=float(po["t"][g[-1]]), good=float((po["inl"][g] >= 0.45).mean())))
    return out


def margins(tr, X, Y, H, a, b):
    """코너 창 [a-0.2, b+0.9] (첫 코너면 s 7.56~9.62, 15절 출구 창 8.2~9.6 포함) 안의 최소 타이어 여유(아무 타이어), 공식 이탈"""
    Jt = J.judge_track(tr, X, Y, H); s = Jt[:, 0].astype(float); q = (s >= a - 0.2) & (s <= b + 0.9) & ~Jt[:, 6].astype(bool)
    if q.sum() < 3: return np.nan, False
    m = Jt[q, 1].astype(float); return float(m.min()), bool((m < -J.THR).any())


class Lib:
    """위치별 실제 보임 표본: 맞춤용 bag 장면의 (위치, 도면 좌표 점). sim 위치에서 가장 가까운 k 장면 중 하나를 뽑아 sim 차 기준으로."""
    def __init__(self, bags, rng, k=5, wh=0.3):
        from scipy.spatial import cKDTree
        X, W = [], []
        for b in bags:
            d = load(b); po = pose26(b) if (HERE / "loc" / f"{b}_fuse.npy").exists() else M.pose_v2(b)
            off = np.r_[0, np.cumsum(d["pts_n"])]; tc = d["pts_st"] + M.capture_offset(d)
            for i in range(len(tc)):
                if not (po["t"][0] <= tc[i] <= po["t"][-1]): continue
                x, y, h, q, v = (float(np.interp(tc[i], po["t"], po[kk])) for kk in ("x", "y", "h", "inl", "v"))
                if q < 0.45 or v < 0.05: continue
                Pc = d["pts_xy"][off[i]:off[i + 1]].astype(float)
                c, s_ = math.cos(h), math.sin(h); W.append(np.c_[x + c * Pc[:, 0] - s_ * Pc[:, 1], y + s_ * Pc[:, 0] + c * Pc[:, 1]].astype(np.float32))
                X.append([x, y, wh * math.cos(h), wh * math.sin(h)])
        self.X = np.array(X); self.W = W; self.T = cKDTree(self.X); self.k = k; self.rng = rng
        print("표본 장면", len(W), "from", bags, flush=True)

    def pts(self, sx, sy, sh):
        d, j = self.T.query([sx, sy, 0.3 * math.cos(sh), 0.3 * math.sin(sh)], k=self.k)
        jj = int(self.rng.choice(np.atleast_1d(j)))
        Q = M.to_car(self.W[jj].astype(float), sx, sy, sh)
        dp = getattr(self, "dpitch", 0.0)
        if dp:   # 실제 pitch 가 차가 쓰는 값과 dp 만큼 다를 때 차가 계산하는 거리 (평지 가정)
            dd = np.maximum(Q[:, 0] - CAM_X, 0.05); th = np.arctan(CAM_H / dd) - dp; th = np.maximum(th, 0.02)
            d2 = CAM_H / np.tan(th); Q = np.c_[CAM_X + d2, Q[:, 1] * d2 / dd]
        return Q[((Q[:, 0] - 0.30) <= 1.30) & (np.abs(Q[:, 1]) <= 0.60) & (Q[:, 0] > 0.3)], float(np.atleast_1d(d)[0])


# 26절 기준의 맞춤용 중 실제로 쓸 수 있는 것만 (뺀 이유: 수동 bag 은 /lane/points 녹화 없음, dry·steer bag 은 트랙 전체 다시 찾기로도 지도 맞춤 실패)
FIT = {"fused": ["lane_run_1203_135732", "lane_run_1203_193800"], "area3": ["lane_run_1204_152709"]}
ALL = {"fused": ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800"],
       "area3": ["lane_run_1204_152535", "lane_run_1204_152709", "lane_run_1204_154819", "lane_run_1204_163118", "lane_run_1204_163341", "lane_run_1204_164103", "lane_run_1204_171644"]}


def vcor(tr, path, a, b):
    ii, _, _ = tr.nearest(path[:, 1], path[:, 2]); s = tr.s[ii]; q = (s >= a) & (s <= b)
    if q.sum() < 2: return dict(vcor=np.nan, vmax=np.nan)
    return dict(vcor=float(path[q, 4].mean()), vmax=float(path[q, 4].max()))


def run():
    d = load(bag); st = d["steer"]; dbg = d["dbg"]; po = pose26(bag); tr = M.Track()
    fus, cmd_lat = MS.us_map(d)
    if IS04:
        V = CN.bag_params(bag)[1]; a = np.array(V["steer_angle_rad"]); u = np.array(V["steer_us"]); u2a = lambda us: float(np.interp(us, u, a))
    else:
        u2a = MS.wheel_from_us()
    off_c = M.capture_offset(d); pidx = np.searchsorted(d["pts_t"], st[:, 0]) - 1
    segs = corners(tr); PS = passages(po, tr, segs)
    if SPD == "enc": te, ve = enc_speed(d)
    Ku, d0 = (0.0, 0.0)
    global STEER_DELAY, STEER_TAU
    if CARFIT:
        cf = json.load(open(CARFIT, encoding="utf-8"))[bag]; Ku, d0 = cf["Ku"], cf["d0"]
        STEER_DELAY, STEER_TAU = cf.get("sdly", STEER_DELAY), cf.get("stau", STEER_TAU)
    lf0, veh = CN.song2_params(); lf0.update(OVR)    # 오늘(song3) 설정 + 비교할 값만 덮음
    if WIN == "straight": PS = straights(po, tr, segs)
    res = []
    u2a0 = u2a
    UG_ = np.linspace(1300, 1900, 601); AG_ = np.array([u2a0(x) for x in UG_]); OG_ = np.argsort(AG_)   # 각 -> µs (차의 조향 표)
    for sd in SEEDS:
        rng = np.random.default_rng(sd); drp = {}
        if DR:
            rd = np.random.default_rng(5000 + sd)
            if DR2:   # 같은 순서로 뽑아 pitch·보임 표본은 12-06 과 같은 값
                tl_, th_ = (float(v_) for v_ in os.environ.get("DR2_TAU", "0.02,0.05").split(",")); sl0_, sl1_ = (float(v_) for v_ in os.environ.get("DR2_SLEW", "0.8,1.5").split(","))
                drp = dict(sdly=rd.uniform(0.04, 0.10), stau=rd.uniform(tl_, th_), slew=float(np.exp(rd.uniform(np.log(sl0_), np.log(sl1_)))),
                           midg=float(np.exp(rd.uniform(np.log(1.0), np.log(1.10)))), pitch=rd.uniform(21.0, 23.0), libfrac=1.0)
            else:
                drp = dict(sdly=rd.uniform(0.04, 0.11), stau=rd.uniform(0.10, 0.30), slew=float(np.exp(rd.uniform(np.log(0.5), np.log(4.0)))),
                           midg=float(np.exp(rd.uniform(np.log(0.5), np.log(2.0)))), pitch=rd.uniform(21.0, 23.0), libfrac=1.0)
            STEER_DELAY, STEER_TAU = drp["sdly"], drp["stau"]
            def u2a(us, _g=drp["midg"]):
                w = max(0.0, min(1.0, 1 - max(0.0, abs(us - 1500) - 50) / 50, )) + max(0.0, min(1.0, 1 - max(0.0, abs(us - 1700) - 50) / 50))
                return u2a0(us) * (1 + (_g - 1) * min(1.0, w))
        if DET == "lib":
            typ = "area3" if IS04 else "fused"; lb = [b for b in (ALL if LIBALL else FIT)[typ] if b != bag]
            if not lb: print("자기 자신만 표본이라 lib 건너뜀", bag); return
            if DR and len(lb) > 2:
                n_ = len(lb); k_ = int(rd.integers(2, n_ + 1)); lb = list(rd.choice(lb, k_, replace=False)); drp["libfrac"] = k_ / n_   # 보임 표본: 같은 날 녹화 중 일부만
            LIB = Lib(lb, rng)
            if DR: LIB.dpitch = math.radians(drp["pitch"] - PITCH0)
        if DR and VERR > 0: drp["verr"] = rd.uniform(-VERR, VERR)   # 앞선 뽑기 뒤에 뽑아서 기존 값은 그대로
        if DR and DR2:   # 왼쪽 치우침(+ = 왼쪽, rad), 유격 폭(rad, 되돌아갈 때 이만큼 덜 따라감)
            drp["bias"], drp["bl"] = rd.uniform(0.015, 0.03), rd.uniform(0.03, 0.05)
            if os.environ.get("DR2_NOBB") == "1": drp["bias"], drp["bl"] = 0.0, 0.0
            if os.environ.get("DR2_BIAS0") == "1": drp["bias"] = 0.0   # 유격만 (치우침은 조향 표에 이미 들어 있을 때)
        if os.environ.get("BB_FIX"): drp["bias"], drp["bl"] = (float(v_) for v_ in os.environ["BB_FIX"].split(","))   # 12-07: 치우침·유격 고정 (replay 확인용)
        elif DET in ("ideal", "new3"):
            import detmodel as DM, det_car as DC, detv4
            Pw, kind, side, trd = DC.truth(); cam = M.CamGeom(d["K"])
            DD = detv4.make(cam, Pw, kind, side, trd, rng, HERE.parent / "sim25_1205/detk_ideal.json") if DET == "ideal" else DM.make("new3", cam, Pw, kind, side, trd, rng)
        for P in PS:
            if ONLYC is not None and P["corner"] != int(ONLYC): continue
            t0 = P["t_in"] - LEAD; t1 = P["t_in"] + TAIL
            if WIN == "straight": t0 = P["t_in"] - 0.3; t1 = P["t_out"]
            if t0 < po["t"][0]: continue
            x, y, h = (float(np.interp(t0, po["t"], po[k])) for k in ("x", "y", "h"))
            r0 = np.random.default_rng(1000 + sd + 97 * P["corner"]); x += r0.normal(0, 0.02); y += r0.normal(0, 0.02); h += math.radians(r0.normal(0, 1.0)) + math.radians(float(os.environ.get("DH0", 0)))
            nd = CN.make_lane_follow(dict(lf0), veh) if NODE == "car" else LMTM.LMT(json.loads(os.environ.get("LMT_Q", "{}")))
            if NODE == "car":
                for k_, v_ in CQ.items(): setattr(nd.F.ctrl.p, k_, v_)
            ev = [(d["pts_st"][pidx[j]] + off_c, st[j, 0], j, int(pidx[j])) for j in range(len(st)) if pidx[j] >= 0 and t0 - 0.0 <= st[j, 0] <= t1]
            if SRULE:   # 남은 거리 규칙: 트랙 방향 위치 추정 = 참 s + 고정 치우침 + 스캔(0.1 s)마다 흔들림, heading 추정 = 참 h + 치우침
                trg_, sb_, sj_, hb_, *rl_ = (float(v_) for v_ in SRULE.split(",")); rl_ = math.radians(rl_[0]) if rl_ else 0.0   # 5번째: 놓기를 이 각(deg)만큼 먼저 (조향 되돌림 늦음 몫)
                rq = np.random.default_rng(7000 + sd + 97 * P["corner"]); jt_ = [-1.0, 0.0]; rs_ = dict(on=False, done=False, t_on=np.nan, t_off=np.nan, s_on=np.nan)
                th_out = float(tr.th[np.argmin(abs(tr.s - (P["s1"] + 0.5)))]); s_rel = P["s1"] + 0.5   # 놓기: 추정 heading 이 도면 코너 뒤 직선 방향에 닿을 때 (또는 추정 s 가 코너 끝+0.5)
                uR = float(UG_[OG_[0]])
            vs = SPDV; vcmd = SPDV
            ab_ = 0.0; bias_, bl_ = drp.get("bias", 0.0), drp.get("bl", 0.0)
            hist = []; delta = 0.0; t = t0; DTs = 0.005; ei = 0; caps = {}; capq = sorted(ev, key=lambda e: e[0]); ci = 0; path = []; dlib = []; ustr = []
            if DET == "replay":   # 실제 차가 낸 조향 µs 를 그대로 (인식·차 코드 없이): 차 모델 자체 확인용
                ev = []; capq = []; U = d["us"]; q = (U[:, 0] >= t0 - 0.5) & (U[:, 0] <= t1)
                hist = [(float(tu) + STEER_DELAY, u2a(float(uu))) for tu, uu in U[q, :2]]
                while len(hist) > 1 and hist[1][0] <= t0: hist.pop(0)
                if hist: delta = hist[0][1]
            while t < t1:
                while ci < len(capq) and capq[ci][0] <= t: caps[capq[ci][2]] = (x, y, h); ci += 1
                while ei < len(ev) and ev[ei][1] <= t:
                    tc, tcb, j, i = ev[ei]; ei += 1; sx, sy, sh = caps.get(j, (x, y, h))
                    if DET == "rec": Pp = MS.Reproj(d, po, 0.0).pts(i, sx, sy, sh)
                    elif DET == "lib": Pp, dd = LIB.pts(sx, sy, sh); dlib.append(dd)
                    else:
                        iq, _, _ = trd.nearest(sx, sy); Pp = DD.detect(sx, sy, sh, int(iq[0]), 1 / 30)
                    vm = vs if SPD in ("const", "law") else (dbg[j, 8] if dbg.shape[1] > 8 else 0.3)
                    vm = vm * (1 + drp.get("verr", 0.0))
                    if NODE == "car":
                        dc, vc_, _ = CN.step(nd, Pp, st[j, 0], vm); vcmd = min(float(vc_), VCAP); ac = float(np.clip(dc, -0.328, 0.311))
                        usj = float(np.interp(ac, AG_[OG_], UG_[OG_]))
                    else:   # 선 기억 추적: 바퀴 각 -> 차의 조향 표로 µs -> (sim 의) 실제 바퀴 각
                        dc, _, _ = nd.step(Pp, tc, tcb, vm); ac = float(np.clip(dc, -0.328, 0.311))
                        usj = float(np.interp(ac, AG_[OG_], UG_[OG_]))
                    if SRULE and not rs_["done"]:
                        if tcb - jt_[0] >= 0.1: jt_[0] = tcb; jt_[1] = rq.uniform(-sj_, sj_) / 100 if sj_ > 0 else 0.0
                        iq_, _, _ = tr.nearest(x, y); s_e = float(tr.s[iq_[0]]) + sb_ / 100 + jt_[1]; h_e = h + math.radians(hb_)
                        if not rs_["on"] and trg_ <= s_e < P["s1"]: rs_.update(on=True, t_on=tcb, s_on=float(tr.s[iq_[0]]))
                        if rs_["on"]:
                            dh_ = math.atan2(math.sin(h_e - th_out), math.cos(h_e - th_out))
                            if dh_ <= rl_ or s_e >= s_rel: rs_.update(on=False, done=True, t_off=tcb)
                            else: usj = uR
                    hist.append((tcb + cmd_lat + STEER_DELAY, u2a(usj))); ustr.append((tcb, usj))
                while len(hist) > 1 and hist[1][0] <= t: hist.pop(0)
                if hist and hist[0][0] <= t:
                    dd_ = min(1.0, DTs / STEER_TAU) * (hist[0][1] - delta)
                    sl_ = drp.get("slew", SLEW)
                    if sl_ > 0: dd_ = max(-sl_ * DTs, min(sl_ * DTs, dd_))   # 28절: 서보 최대 회전 속도 (rad/s)
                    delta += dd_
                if SPD == "const": v = SPDV
                elif SPD == "law": vs += (vcmd - vs) * min(1.0, DTs / VTAU); v = vs
                else: v = float(np.interp(t, te, ve)) if SPD == "enc" else float(np.interp(t, po["t"], po["v"]))
                if bl_ > 0:   # 유격: 서보 축(delta)과 바퀴(ab_) 사이 폭 bl_
                    if delta - ab_ > bl_ / 2: ab_ = delta - bl_ / 2
                    elif ab_ - delta > bl_ / 2: ab_ = delta + bl_ / 2
                else: ab_ = delta
                dw_ = ab_ + bias_
                de = math.copysign(max(abs(dw_) - d0, 0.0), dw_)
                x += v * math.cos(h) * DTs; y += v * math.sin(h) * DTs; h += v * math.tan(de) / WB / (1 + Ku * v * v) * DTs; t += DTs
                if int(round(t / DTs)) % 20 == 0: path.append((t, x, y, h, v))
            path = np.array(path); m = (po["t"] >= t0) & (po["t"] <= t1)
            ms, ds = margins(tr, path[:, 1], path[:, 2], path[:, 3], P["s0"], P["s1"]) if WIN != "straight" else margins_st(tr, path[:, 1], path[:, 2], path[:, 3], P["s0"], P["s1"])
            wob = wobble(tr, path, np.array(ustr), P["s0"], P["s1"], WIN)
            mr, dr = margins(tr, po["x"][m], po["y"][m], po["h"][m], P["s0"], P["s1"])
            res.append(dict(bag=bag, det=DET + os.environ.get("TAG", ""), seed=sd, **P, sim_min=ms, sim_dep=ds, real_min=mr, real_dep=dr, lib_d=float(np.median(dlib)) if dlib else np.nan, **drp, **wob, **vcor(tr, path, P["s0"], P["s1"]), spd=SPD, spdv=SPDV, win=WIN, ovr=json.dumps(OVR), cq=json.dumps(CQ), **({"r_ton": rs_["t_on"] - P["t_in"], "r_toff": rs_["t_off"] - P["t_in"], "r_son": rs_["s_on"]} if SRULE else {}),
                       **(dict(path=path, ustr=np.array(ustr), camok=float(po["camok"][m].mean()) if "camok" in po else np.nan) if os.environ.get("TRACE") == "1" else {})))
        print(bag, DET, sd, len(PS), flush=True)
    pickle.dump(res, open(OUT / f"{bag}_{DET}_{WIN}.pkl", "wb"))


def straights(po, tr, segs, trim=0.3, min_len=1.0):
    """코너 사이 직선 (코너 끝 + trim ~ 다음 코너 시작 - trim, 길이 min_len 이상). corner 번호 = 100 + 순번"""
    st_ = []
    for i in range(len(segs) - 1):
        a, b = segs[i][1] + trim, segs[i + 1][0] - trim
        if b - a >= min_len: st_.append((a, b))
    ii, _, _ = tr.nearest(po["x"], po["y"]); s = tr.s[ii]; out = []
    for ci, (a, b) in enumerate(st_):
        idx = np.nonzero((s >= a) & (s <= b) & (po["v"] > 0.05))[0]
        if not len(idx): continue
        for g in np.split(idx, np.nonzero(np.diff(idx) > 5)[0] + 1):
            if len(g) < 5 or s[g[-1]] - s[g[0]] < 0.7 * (b - a): continue
            out.append(dict(corner=100 + ci, s0=a, s1=b, t_in=float(po["t"][g[0]]), t_out=float(po["t"][g[-1]]), good=float((po["inl"][g] >= 0.45).mean())))
    return out


def margins_st(tr, X, Y, H, a, b):
    Jt = J.judge_track(tr, X, Y, H); s = Jt[:, 0].astype(float); q = (s >= a + 0.6) & (s <= b) & ~Jt[:, 6].astype(bool)   # 시작 0.6 m 는 코너 출구에서 물려받은 위치라 뺌
    if q.sum() < 3: return np.nan, False
    m = Jt[q, 1].astype(float); return float(m.min()), bool((m < -J.THR).any())


def wobble(tr, path, ustr, a, b, win):
    """흔들림: 직선이면 시작 0.3 m 뒤 ~ 끝, 코너면 입구 전 직선(s < a - 0.2). 방향 오차 std(도), 옆 위치 std(cm), 조향 µs 방향 바뀜 수/m (15 µs 넘는 것만)"""
    ii, e, _ = tr.nearest(path[:, 1], path[:, 2]); s = tr.s[ii]
    q = (s >= a + 0.3) & (s <= b) if win == "straight" else (s < a - 0.2)
    if q.sum() < 5: return dict(w_hd=np.nan, w_lat=np.nan, w_rev=np.nan, w_len=0.0)
    he = np.degrees(np.angle(np.exp(1j * (path[q, 3] - tr.th[ii[q]]))))
    L = float(s[q].max() - s[q].min()); t0, t1 = path[q, 0].min(), path[q, 0].max()
    rev = np.nan
    if len(ustr) > 3:
        u = ustr[(ustr[:, 0] >= t0) & (ustr[:, 0] <= t1), 1]
        if len(u) > 3:
            n = 0; ext = u[0]; dirn = 0
            for x in u[1:]:
                if dirn >= 0 and x < ext - 15: n += dirn > 0; dirn = -1; ext = x
                elif dirn <= 0 and x > ext + 15: n += dirn < 0; dirn = 1; ext = x
                elif (dirn >= 0 and x > ext) or (dirn <= 0 and x < ext): ext = x
            rev = n / max(L, 0.3)
    return dict(w_hd=float(np.std(he)), w_lat=float(np.std(e[q]) * 100), w_rev=float(rev), w_len=L)


if __name__ == "__main__":
    run()
