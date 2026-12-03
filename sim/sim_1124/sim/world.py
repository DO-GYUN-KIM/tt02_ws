"""시뮬레이션 세계: 트랙(도면), TT-02 차 모델, 카메라 흉내(검출 흉내), 엔코더, 점수.
결과는 모두 [시뮬레이션] 상대 비교값이다. 실측이 아니다.
"""
from dataclasses import dataclass, field, asdict
import math, pathlib
import numpy as np
from obstacles_sim import Obstacles, load_layout
from lane_core import ObstacleAvoider, AvoidParams, ConeFollower, ConeParams, transform_model, predict_motion
from lane_core import fit_to_points, LaneFollower, LaneParams, PurePursuit, PPParams, Stanley, StanleyParams

W = pathlib.Path(__file__).resolve().parents[1]
MAP_ALL = False   # True: 인식 대신 지도 경로 (제어기만 비교할 때)


# ---------------------------------------------------------------- 트랙
class Track:
    def __init__(self, route="B"):
        T = np.load(W / "out" / f"track_{route}.npz")
        self.xy, self.th, self.k, self.s = T["xy"], T["th"], T["k"], T["s"]
        self.dL = np.where(np.isfinite(T["dL"]), T["dL"], 0.26)
        self.dR = np.where(np.isfinite(T["dR"]), T["dR"], 0.26)
        self.n = np.c_[-np.sin(self.th), np.cos(self.th)]
        m = np.load(W / "out" / "map_masks.npz"); Y = m["yel"]; R = float(m["res"]); H = Y.shape[0]
        iy, ix = np.nonzero(Y)
        P = np.c_[(ix + 0.5) * R, (H - iy - 0.5) * R]
        key = np.unique(np.floor(P / 0.015).astype(int), axis=0)          # 1.5 cm 격자로 줄임
        self.yel = (key + 0.5) * 0.015
        self.route = route
        # 가상 선 (경로 ±0.26 m, 1.5 cm 간격)
        self.virt = np.r_[self.xy + self.n * 0.26, self.xy - self.n * 0.26]

    def local_model(self, pose, i0):
        x, y, th = pose
        i, _ = self.project(np.array([x, y]), i0)
        j = min(len(self.xy), i + 130)
        P = self.xy[max(0, i - 10):j] - [x, y]
        cs, sn = math.cos(th), math.sin(th)
        Q = np.c_[P[:, 0] * cs + P[:, 1] * sn, -P[:, 0] * sn + P[:, 1] * cs]
        q0 = [float(np.interp(0.0, Q[:, 0], Q[:, 1])), float(self.th[i] - th), float(self.k[i]), 0.0]
        q0[1] = (q0[1] + math.pi) % (2 * math.pi) - math.pi
        return fit_to_points(q0, Q[Q[:, 0] > -0.2], np.zeros(int((Q[:, 0] > -0.2).sum())), 0.0, iters=4)

    def project(self, p, i0):
        lo, hi = max(0, i0 - 30), min(len(self.xy), i0 + 250)
        d = np.hypot(*(self.xy[lo:hi] - p).T)
        i = lo + int(np.argmin(d))
        e = float((p - self.xy[i]) @ self.n[i])
        return i, e


# ---------------------------------------------------------------- 차
@dataclass
class CarParams:
    L: float = 0.257
    track_f: float = 0.1738
    track_r: float = 0.1829
    delta_max: float = math.atan(0.257 / 0.72)     # 19.6° [추정: bag 최소 반경 + CAD]
    steer_rate: float = 5.0                         # rad/s (약 290°/s) [가정, 미측정]
    tau_act: float = 0.05                           # 명령 -> 바퀴 지연 [가정, 미측정]
    K_us: float = 0.06                              # 언더스티어: R = R_kin (1 + K v^2) [추정: 11-24 고속 C1 반경 증가에서 대략]
    tau_v: float = 0.25                             # 속도 1차 지연 [가정]
    steer_bias: float = 0.0                         # 중앙 µs 오차에 해당하는 조향 치우침 [rad]


@dataclass
class CamParams:
    x_cam: float = 0.30          # 뒷축 -> 카메라 [추정: BEV 아래 경계 20 cm(범퍼 앞)와 pitch·높이로 역산]
    h: float = 0.218             # [11-24 bag 추정]
    pitch_deg: float = 20.7      # [11-24 bag 소실점 추정] 내일 바꿈 -> 파라미터
    fx: float = 372.9; fy: float = 494.7; cx: float = 308.6; cy: float = 272.2   # bag camera_info [측정, 재확인 필요]
    w: int = 640; hgt: int = 480
    row_cut_frac: float = 0.36   # 이 높이 위는 버림 (검출 스레드 classical_params horizon_frac)
    bev_xmax: float = 1.30       # 카메라 앞 최대 [m] (기존 BEV 범위 ~130 cm)
    bev_ymax: float = 0.60
    fps: float = 30.0


@dataclass
class DetParams:
    """검출 흉내. 실제 인식기가 아니다."""
    name: str = "A_고전"
    sigma0: float = 0.008        # 점 위치 잡음 [m] = sigma0 + sigma_k * 거리
    sigma_k: float = 0.015
    frame_bias: float = 0.008    # 프레임마다 전체가 옆으로 밀리는 잡음 (진동·roll)
    bev_scale: float = 1.0       # BEV 배율 오차 (11-24 bag: 폭이 0.88배로 보였음 -> 0.88로 시험 가능)
    p_frame_drop: float = 0.05   # 영상 한 장 통째로 검출 실패
    glare_rate: float = 0.5      # 초당 "한쪽 선 안 보임" 구간 시작 횟수
    glare_len: float = 0.3       # 그 구간 평균 길이 [s]
    p_point_keep: float = 0.7    # 선 점 중 살아남는 비율
    clutter_rate: float = 1.0    # 프레임당 가짜 노란 조각 개수 평균 (사람 발, 반사 등)
    tau_cam: float = 0.10        # 실제 영상 지연 [가정]


DET_PROFILES = {
    "A_고전": DetParams(),
    "B_분할": DetParams(name="B_분할", sigma0=0.006, sigma_k=0.012, p_frame_drop=0.03, glare_rate=0.25,
                      p_point_keep=0.8, clutter_rate=0.3, tau_cam=0.12),   # 추론 시간이 조금 더 길다고 가정
    "이상적": DetParams(name="이상적", sigma0=0.0, sigma_k=0.0, frame_bias=0.0, p_frame_drop=0.0, glare_rate=0.0,
                     p_point_keep=1.0, clutter_rate=0.0, tau_cam=0.0),
}


class Camera:
    def __init__(self, cp: CamParams, dp: DetParams, rng):
        self.c, self.d, self.rng = cp, dp, rng
        self.glare_side = 0; self.glare_until = -1.0

    def visible(self, X, Y):
        """카메라 기준 지면 점 (X 앞, Y 왼쪽) -> 화면에 보이는가"""
        c = self.c; p = math.radians(c.pitch_deg)
        zc = X * math.cos(p) + c.h * math.sin(p)
        yc = -X * math.sin(p) + c.h * math.cos(p)
        ok = zc > 0.05
        u = c.cx - c.fx * Y / np.where(ok, zc, 1); v = c.cy + c.fy * yc / np.where(ok, zc, 1)
        ok &= (u >= 0) & (u < c.w) & (v >= c.row_cut_frac * c.hgt) & (v < c.hgt)
        ok &= (X <= c.bev_xmax) & (np.abs(Y) <= c.bev_ymax)
        return ok

    def detect(self, pose, yel, t, virtual=None):
        """pose=(x,y,th) 뒷축. 반환: 뒷축 기준 노란 점 N x 2"""
        c, d, rng = self.c, self.d, self.rng
        x, y, th = pose
        cs, sn = math.cos(th), math.sin(th)
        if virtual is not None:
            yel = virtual   # 갈림 구역: 임무가 정한 A/B 경로의 가상 선 (아래 run 주석 참고)
        near = (np.abs(yel[:, 0] - x) < 2.2) & (np.abs(yel[:, 1] - y) < 2.2)
        P = yel[near] - [x, y]
        Xr = P[:, 0] * cs + P[:, 1] * sn; Yr = -P[:, 0] * sn + P[:, 1] * cs     # 뒷축 기준
        Xc = Xr - c.x_cam
        ok = self.visible(Xc, Yr)
        Xr, Yr, Xc = Xr[ok], Yr[ok], Xc[ok]
        if rng.random() < d.p_frame_drop:
            return np.zeros((0, 2))
        # 한쪽 안 보임 구간 (조명 반사·가림)
        if t > self.glare_until and rng.random() < d.glare_rate / c.fps:
            self.glare_side = rng.choice([-1, 1]); self.glare_until = t + rng.exponential(d.glare_len)
        if t <= self.glare_until:
            keep = np.sign(Yr) != self.glare_side
            Xr, Yr, Xc = Xr[keep], Yr[keep], Xc[keep]
        keep = rng.random(len(Xr)) < d.p_point_keep
        Xr, Yr, Xc = Xr[keep], Yr[keep], Xc[keep]
        sig = d.sigma0 + d.sigma_k * np.abs(Xc)
        Yn = Yr + rng.normal(0, 1, len(Yr)) * sig + rng.normal(0, d.frame_bias)
        Xn = Xr + rng.normal(0, 1, len(Xr)) * sig * 1.5
        # BEV 배율 오차 (카메라 기준으로 늘이거나 줄임)
        Xn = c.x_cam + (Xn - c.x_cam) * d.bev_scale; Yn = Yn * d.bev_scale
        pts = np.c_[Xn, Yn]
        # 가짜 조각
        for _ in range(rng.poisson(d.clutter_rate)):
            cx_ = rng.uniform(0.25, c.bev_xmax) ; cy_ = rng.uniform(-0.5, 0.5)
            if self.visible(np.array([cx_]), np.array([cy_]))[0]:
                pts = np.r_[pts, np.c_[c.x_cam + cx_ + rng.normal(0, 0.02, 6), cy_ + rng.normal(0, 0.02, 6)]]
        return pts


# ---------------------------------------------------------------- 엔코더 (11-24 검증: k = 2.94 + 0.42 v mm/count, 0.1 s 카운트 차분)
class Encoder:
    def __init__(self):
        self.acc = 0.0; self.count = 0; self.c_prev = 0; self.t_prev = 0.0; self.v_est = 0.0

    def tick(self, ds, v, t):
        k = (2.94 + 0.42 * v) * 1e-3
        self.acc += ds / k
        n = int(self.acc); self.count += n; self.acc -= n
        if t - self.t_prev >= 0.1 - 1e-9:
            dc = self.count - self.c_prev
            dtt = t - self.t_prev
            # v = dc (2.94 + 0.42 v)/1000/dt  ->  v = 0.00294 dc / (dt - 0.00042 dc)
            self.v_est = 0.00294 * dc / max(dtt - 0.00042 * dc, 1e-3)
            self.c_prev, self.t_prev = self.count, t
        return self.v_est


# ---------------------------------------------------------------- 실행
def make_ctrl(name, tau_cam_assumed=0.10, tau_act_assumed=0.05, **kw):
    if name == "S":
        return Stanley(StanleyParams(**kw))
    base = dict(tau_cam=tau_cam_assumed, tau_act=tau_act_assumed)
    if name == "PP0":    # 기본 pure pursuit: 지연 보상·LPF 없음
        base.update(delay_comp=False, lpf_tau=0.0)
    elif name == "PP1":  # 1차 프로젝트 교훈: 지연 예측 + LPF
        base.update(delay_comp=True, lpf_tau=0.06)
    elif name == "PP2":  # PP1 + (가) 먼 곳 곡률로 미리 꺾기 + 곡률 감속
        base.update(delay_comp=True, lpf_tau=0.06, ff_on=True, slow_on=True)
    elif name == "PP2f":  # PP1 + 미리 꺾기만 (감속 없음)
        base.update(delay_comp=True, lpf_tau=0.06, ff_on=True, slow_on=False)
    base.update(kw)
    return PurePursuit(PPParams(**base))


def run(route="B", ctrl="PP2", v_set=0.8, det="A_고전", seed=0, car=None, cam=None, det_over=None,
        ctrl_kw=None, dt=0.005, log=False, track=None, lane_kw=None,
        obs=None, avoid=False, cone_mode=False, cone_v=None, avoid_kw=None, cone_kw=None,
        s_stop=None, enc_off=False, const_speed=None, steer_clip=None, cam_assumed=None, prefer_zones=None):
    rng = np.random.default_rng(seed)
    tr = track or Track(route)
    cp = car or CarParams(); cmp = cam or CamParams()
    dp = DetParams(**{**asdict(DET_PROFILES[det]), **(det_over or {})})
    camr = Camera(cmp, dp, rng)
    ctrl_kw = dict(ctrl_kw or {})
    C = make_ctrl(ctrl, tau_cam_assumed=ctrl_kw.pop("tau_cam", dp.tau_cam), tau_act_assumed=ctrl_kw.pop("tau_act", cp.tau_act), **ctrl_kw)
    lp = LaneParams(**(lane_kw or {}))
    F = LaneFollower(C, lp, tau_act=getattr(C.p, "tau_act", 0.05))
    enc = Encoder()
    obs = obs or Obstacles()
    AV = ObstacleAvoider(AvoidParams(**(avoid_kw or {}))) if avoid else None
    CF = ConeFollower(ConeParams(**(cone_kw or {}))) if cone_mode else None
    lid = np.zeros((0, 2)); t_next_lidar = 0.0; clr = []; mode_hist = []
    if AV is not None:
        F.modifier = lambda lp_, tt_: AV.step(lid, lp_, tt_, pts)
    x, y = tr.xy[0]; th = tr.th[0]
    delta = 0.0; v = 0.0
    d_cmd, v_cmd = 0.0, 0.0
    act_q = []          # (적용 시각, 조향 명령)
    pend = []           # (결과 나올 시각, 점, 찍힌 시각, 포즈)
    t = 0.0; t_next_frame = 0.0; i_tr = 0
    s_end = (s_stop if s_stop is not None else tr.s[-1]) - 0.10
    T_max = 3.0 * tr.s[-1] / max(v_set, 0.2) + 10
    rows = []; status = "완주"; lost_t = 0.0
    hw_f, hw_r = cp.track_f / 2, cp.track_r / 2
    sat = 0; nstep = 0; met = []
    while True:
        # 카메라 촬영
        if t >= t_next_frame - 1e-9:
            # 갈림·합류 구역(아래쪽 x 1.5~8.75): 도면의 45° 비스듬한 선을 그대로 따라가면 A/B를 못 고르고 선 밖으로 나감
            # (첫 시험에서 확인). 오늘 초안은 이 구역에서 '임무가 정한 경로의 가상 선'을 보여 준다 = 차선 변경 로직 자리.
            fz = MAP_ALL or ((y < 1.9) and (1.5 < x < 8.75))
            pts = camr.detect((x, y, th), tr.yel, t)
            if cam_assumed is not None and len(pts):
                pts = reproject(pts, cmp, cam_assumed)
            if len(obs.B) and len(pts):
                cs_, sn_ = math.cos(th), math.sin(th)
                Pw = np.c_[x + pts[:, 0] * cs_ - pts[:, 1] * sn_, y + pts[:, 0] * sn_ + pts[:, 1] * cs_]
                cam = np.array([x + cmp.x_cam * cs_, y + cmp.x_cam * sn_])
                pts = pts[~obs.occluded(cam, Pw)]
            pend.append((t + dp.tau_cam, pts, t, (x, y, th), fz))
            t_next_frame += 1.0 / cmp.fps
        if t >= t_next_lidar - 1e-9 and (len(obs.B) or len(obs.C)):
            lid = obs.lidar((x, y, th), rng); t_next_lidar += 0.1
        # 결과 도착 -> 제어
        while pend and pend[0][0] <= t + 1e-9:
            _, pts, t_img, pose_img, fz_img = pend.pop(0)
            v_meas = 0.0 if enc_off else enc.v_est
            # 임무 흉내: 아래쪽 갈림 구역에서는 A/B 쪽 선만 따라가라고 알려 줌 (실제로는 표지판 인식 -> 임무 노드)
            in_zone = False
            pz = [z for z in (prefer_zones or []) if z[0] <= tr.s[i_tr] <= z[1]]   # 11-30: 합류 지점 "어느 쪽 도로" 힌트 (임무가 줄 값 흉내)
            F.est.prefer = ("R" if route == "B" else "L") if in_zone else None
            F.est.prefer_force = in_zone
            if pz:
                F.est.prefer = pz[0][2]; F.est.prefer_force = bool(pz[0][3]) if len(pz[0]) > 3 else False   # 4번째 값 = 그쪽 선만 따라가기
            cone_on = False
            if CF is not None:
                if CF.active and F.t_img_prev is not None and t_img > F.t_img_prev:
                    dx_, dy_, dth_ = predict_motion(F.ctrl.hist, F.t_img_prev, t_img, v_meas, cp.L, cp.tau_act)
                    CF.m = transform_model(CF.m, dx_, dy_, dth_)
                cone_on, lpc = CF.update(lid, F.est.m.p, t)
            if cone_on:
                # 콘 모드: 라이다 콘 줄 가운데를 따라감 (노란 선은 안 씀)
                F.est.m.p = lpc; F.est.t_last = t_img; F.est.lost = False; F.est.mode = "cone"; F.t_img_prev = t_img
                d_cmd, v_cmd, info = F.ctrl.step(lpc, t_img, t, v_meas, cone_v or v_set)
                info.update(mode="cone", lp=lpc)
            elif fz_img:
                # 갈림 구역 자리표시: 임무가 지도 경로를 넘겨준다고 보고 그 경로를 차선 가운데로 씀 (검출 안 씀)
                lp = tr.local_model(pose_img, i_tr)
                vcap = None
                if AV is not None:
                    lp, vcap = AV.step(lid, lp, t, pts)
                F.est.m.p = lp; F.est.t_last = t_img; F.est.lost = False; F.est.mode = "map"; F.t_img_prev = t_img
                d_cmd, v_cmd, info = F.ctrl.step(lp, t_img, t, v_meas, v_set)
                info.update(mode="map", lp=lp)
                if vcap is not None: v_cmd = min(v_cmd, vcap)
            else:
                d_cmd, v_cmd, info = F.on_frame(pts, t_img, t, v_meas, v_set)
            if steer_clip is not None:
                d_cmd = max(-steer_clip, min(steer_clip, d_cmd))
            if const_speed is not None:
                v_cmd = const_speed if v_cmd > 0 else 0.0     # 스로틀 µs 고정 = 속도 고정 (선 놓치면 0)
            act_q.append((t + cp.tau_act, d_cmd))
            if log:
                i_tr, e = tr.project(np.array([x + cp.L / 2 * math.cos(th), y + cp.L / 2 * math.sin(th)]), i_tr)
                cs, sn = math.cos(th), math.sin(th)
                tx, ty = info.get("tx", np.nan), info.get("ty", np.nan)
                rows.append(dict(t=t, x=x, y=y, th=th, d_cmd=d_cmd, delta=delta, v=v, v_cmd=v_cmd, v_meas=v_meas,
                                 e=e, mode=info["mode"], lp=info.get("lp"), k_far=info.get("k_far", np.nan),
                                 tgx=x + tx * cs - ty * sn, tgy=y + tx * sn + ty * cs, npts=len(pts),
                                 offset=(AV.offset if AV is not None else 0.0),
                                 lid=(np.c_[x + lid[:, 0] * cs - lid[:, 1] * sn, y + lid[:, 0] * sn + lid[:, 1] * cs] if len(lid) else np.zeros((0, 2))),
                                 pts=(np.c_[x + pts[:, 0] * cs - pts[:, 1] * sn, y + pts[:, 0] * sn + pts[:, 1] * cs] if len(pts) else np.zeros((0, 2)))))
        # 조향 구동기: 지연 -> 속도 한계 -> 포화
        while act_q and act_q[0][0] <= t + 1e-9:
            target = act_q.pop(0)[1]
            cur_target = target
            F._act_target = cur_target
        tgt = getattr(F, "_act_target", 0.0) + cp.steer_bias
        delta += max(-cp.steer_rate * dt, min(cp.steer_rate * dt, tgt - delta))
        delta = max(-cp.delta_max, min(cp.delta_max, delta))
        v += (v_cmd - v) * min(1.0, dt / cp.tau_v)
        kap = math.tan(delta) / cp.L / (1 + cp.K_us * v * v)
        x += v * math.cos(th) * dt; y += v * math.sin(th) * dt; th += v * kap * dt
        enc.tick(v * dt, v, t + dt)
        t += dt; nstep += 1
        if abs(delta) >= 0.97 * cp.delta_max:
            sat += 1
        # 점수용 투영 (차 가운데)
        if nstep % 4 == 0:
            pc = np.array([x + cp.L / 2 * math.cos(th), y + cp.L / 2 * math.sin(th)])
            i_tr, e_c = tr.project(pc, i_tr)
            wh = wheels(x, y, th, cp); mg = {}
            for k_, pw in wh.items():
                iw, ew = tr.project(pw, i_tr)
                mg[k_] = tr.dL[iw] - ew if k_[1] == "L" else tr.dR[iw] + ew   # 선 중심까지 남은 거리 (음수 = 넘음)
            dep = (mg["FL"] < 0 and mg["RL"] < 0) or (mg["FR"] < 0 and mg["RR"] < 0)
            met.append((t, e_c, min(mg.values()), dep, tr.k[i_tr], v, tr.s[i_tr]))
            if len(obs.B) or len(obs.C):
                clr.append((t, obs.clearance((x, y, th))))
            mode_hist.append(F.est.mode)
            if abs(e_c) > 0.7:
                status = "이탈(경로에서 0.7 m 넘게 벗어남)"; break
        if F.est.lost and v_cmd == 0.0:
            lost_t += dt
            if lost_t > 1.0:
                status = "선 놓쳐 정지"; break
        if tr.s[i_tr] >= s_end:
            break
        if t > T_max:
            status = "시간 초과"; break
    M = np.array([m_[:3] + (float(m_[3]),) + m_[4:] for m_ in met]) if met else np.zeros((0, 7))
    tt, ec, mgn, dep, kr, vv, ss = M.T
    # 이탈 횟수: 0.3 s 넘게 떨어진 구간을 따로 셈
    ev = 0; last = -9
    for ti, di in zip(tt, dep):
        if di:
            if ti - last > 0.3: ev += 1
            last = ti
    straight = np.abs(kr) < 0.2
    summ = dict(status=status, done=status == "완주", time_s=round(t, 2),
                prog_m=round(float(ss[-1]) if len(ss) else 0.0, 2),
                v_mean=round(float(ss[-1] / t) if len(ss) and t > 0 else 0, 3),
                e_rms_straight_cm=round(100 * float(np.sqrt(np.mean(ec[straight] ** 2))) if straight.any() else np.nan, 2),
                e_max_cm=round(100 * float(np.max(np.abs(ec))), 1) if len(ec) else np.nan,
                margin_min_cm=round(100 * float(np.min(mgn)), 1) if len(mgn) else np.nan,
                dep_events=ev, dep_time_s=round(float(dep.sum() * 4 * dt), 2),
                sat_pct=round(100 * sat / max(nstep, 1), 1))
    if clr:
        cl = np.array(clr); hits = 0; last = -9
        for ti, ci in cl:
            if ci < 0:
                if ti - last > 0.3: hits += 1
                last = ti
        summ.update(clear_min_cm=round(100 * float(cl[:, 1].min()), 1), hits=hits)
    if CF is not None:
        summ.update(cone_frac=round(float(np.mean([m_ == 'cone' for m_ in mode_hist])), 3) if mode_hist else 0.0)
    return dict(summary=summ, rows=rows, met=M, track=tr, car=cp, cam=cmp)


def wheels(x, y, th, cp):
    cs, sn = math.cos(th), math.sin(th)
    fwd = np.array([cs, sn]); lft = np.array([-sn, cs]); p = np.array([x, y])
    return dict(FL=p + fwd * cp.L + lft * cp.track_f / 2, FR=p + fwd * cp.L - lft * cp.track_f / 2,
                RL=p + lft * cp.track_r / 2, RR=p - lft * cp.track_r / 2)


def reproject(pts, true_cam, asm_cam):
    """뒷축 기준 바닥 점 -> 실제 카메라 자세로 픽셀 -> 가정 자세로 다시 바닥 (자세 측정 오차 흉내)"""
    c, a = true_cam, asm_cam
    X = pts[:, 0] - c.x_cam; Y = pts[:, 1]
    p = math.radians(c.pitch_deg)
    zc = X * math.cos(p) + c.h * math.sin(p); yc = -X * math.sin(p) + c.h * math.cos(p)
    u = c.cx - c.fx * Y / zc; v = c.cy + c.fy * yc / zc
    xo = (u - a.cx) / a.fx; yo = (v - a.cy) / a.fy; pa = math.radians(a.pitch_deg)
    fwd = math.cos(pa) - yo * math.sin(pa); down = math.sin(pa) + yo * math.cos(pa)
    ok = down > 1e-3
    t = a.h / np.where(ok, down, 1)
    return np.c_[a.x_cam + t * fwd, t * (-xo)][ok]
