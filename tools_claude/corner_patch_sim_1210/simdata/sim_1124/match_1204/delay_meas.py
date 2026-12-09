"""지연 실측 [측정]: 세 가지를 서로 다른 센서로.
 1) LiDAR 위치 시각 지연 λ: v2 위치(LiDAR 스캔 시각)로 구한 속도 vs 엔코더 속도(/encoder/hz 누적 카운트, 0.1 s 창 가운데 시각) 상호상관.
 2) 조향 응답 지연 (PWM /drive/output_us 시각 기준, 1차 지연 τ 0.15 s 고정, 순수 지연 d 를 찾음):
    a. LiDAR: v2 위치 경로 곡률 x 속도 = yaw rate
    b. 카메라: 기록 /lane/points 를 장면마다 직선 맞춤한 차선 방향 θ (가까운 0.45~1.10 m), yaw rate = κ_도면·v − dθ/dt, 시각 = 촬영 시각
       (stamp + bag 상수, 촬영→수신 52.6 ms)
    a − λ 와 b 가 같으면 'LiDAR 기준 0.17 s 에 λ 가 섞였다'가 확인됨.
 3) 영상 지연: 촬영 → /lane/points 기록, 촬영 → 노드 출력(steer 기록).
python delay_meas.py -> out/delay_meas.json"""
import json, math
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
import mcommon as M
import carnode as CN

BAGS = ["lane_run_1203_135732", "lane_run_1203_193549", "lane_run_1203_193800"]
V = CN.VEH_SONG2; A_TAB = np.array(V["steer_angle_rad"]); U_TAB = np.array(V["steer_us"])
DT = 0.01; TAU = 0.15


def lag_xcorr(t, a, b, lags):
    """b(t) ≈ a(t − lag) 인 lag (a 가 앞섬)"""
    best = None
    for L in lags:
        bb = np.interp(t, t, b); aa = np.interp(t - L, t, a)
        m = np.isfinite(aa) & np.isfinite(bb)
        c = np.corrcoef(aa[m], bb[m])[0, 1]
        if best is None or c > best[1]: best = (float(L), float(c))
    return best


def yaw_pred(t, us, v, d, tau=TAU):
    a = np.interp(t - d, us[:, 0], np.interp(us[:, 1], U_TAB, A_TAB))
    f = a.copy(); al = DT / tau
    for i in range(1, len(f)): f[i] = f[i - 1] + al * (a[i] - f[i - 1])
    return v * np.tan(f) / M.WB


def fit_delay(t, us, v, r, mask, taus=(TAU,)):
    best = None
    for tau in taus:
        for d in np.arange(0.0, 0.40, 0.01):
            rp = yaw_pred(t, us, v, d, tau)
            g = np.sum(rp[mask] * r[mask]) / np.sum(rp[mask] ** 2)
            e = float(np.sqrt(np.mean((r[mask] - g * rp[mask]) ** 2)))
            if best is None or e < best[1]: best = (float(d), e, float(g), float(tau))
    return best


def cam_heading(d, t_cap):
    """장면마다 가까운 점(0.45~0.95 m)을 각도 θ 로 돌려 옆 위치 히스토그램이 가장 뾰족한 θ (평행한 여러 선에 강함)"""
    off = np.r_[0, np.cumsum(d["pts_n"])]; th = np.full(len(t_cap), np.nan)
    angs = np.radians(np.arange(-35, 35.01, 0.5))
    for i in range(len(t_cap)):
        P = d["pts_xy"][off[i]:off[i + 1]].astype(float)
        P = P[(P[:, 0] > 0.45) & (P[:, 0] < 0.95)]
        if len(P) < 25: continue
        best = None
        for a_ in angs:
            yr = -P[:, 0] * math.sin(a_) + P[:, 1] * math.cos(a_)
            hst, _ = np.histogram(yr, bins=np.arange(-0.7, 0.71, 0.01))
            sc = float((hst.astype(float) ** 2).sum())
            if best is None or sc > best[0]: best = (sc, a_)
        aa = best[1] + np.radians(np.arange(-0.5, 0.51, 0.1)); bb = None
        for a_ in aa:
            yr = -P[:, 0] * math.sin(a_) + P[:, 1] * math.cos(a_)
            hst, _ = np.histogram(yr, bins=np.arange(-0.7, 0.71, 0.005))
            sc = float((hst.astype(float) ** 2).sum())
            if bb is None or sc > bb[0]: bb = (sc, a_)
        th[i] = bb[1]
    return th


def main():
    out = {}; tr = M.Track()
    for bag in BAGS:
        d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag)
        t = np.arange(po["t"][0] + 1, po["t"][-1] - 1, DT)
        # 1) LiDAR vs 엔코더 속도
        e = d["enc"]; te = e[:, 0]; cnt = e[:, 3]
        k = np.searchsorted(te, te - 0.1); ok = k >= 0
        ve = (cnt - cnt[np.clip(k, 0, None)]) * V["enc_m_per_count"] / np.maximum(te - te[np.clip(k, 0, None)], 1e-3)
        tve = 0.5 * (te + te[np.clip(k, 0, None)])                    # 창 가운데
        vL = gf(np.interp(t, po["t"], po["v"]), 3); vE = gf(np.interp(t, tve, ve), 3)
        mv = (vE > 0.15)
        lagL = lag_xcorr(t[mv], vE[mv], vL[mv], np.arange(-0.3, 0.41, 0.01))
        # 2a) LiDAR yaw rate
        x, y = gf(np.interp(t, po["t"], po["x"]), 8), gf(np.interp(t, po["t"], po["y"]), 8)
        h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x))); rL = np.gradient(h) / DT
        vv = np.interp(t, tve, ve); m2 = gf(vv, 3) > 0.2
        dL = fit_delay(t, d["us"], gf(vv, 3), rL, m2)
        dL2 = fit_delay(t, d["us"], gf(vv, 3), rL, m2, taus=(0.03, 0.06, 0.10, 0.15, 0.20, 0.25))
        # 2b) 카메라 방향으로 LiDAR 시각 지연 따로: h_cam = 차선 방향(엔코더 거리로 정한 트랙 위치) − θ_cam (촬영 시각)
        tcap = d["pts_st"] + M.capture_offset(d)
        th = cam_heading(d, tcap); ok = np.isfinite(th)
        thi = np.interp(t, tcap[ok], th[ok])
        i0, _, _ = tr.nearest(np.interp(t[0], po["t"], po["x"]), np.interp(t[0], po["t"], po["y"]))
        i1, _, _ = tr.nearest(np.interp(t[-1], po["t"], po["x"]), np.interp(t[-1], po["t"], po["y"]))
        sE = np.r_[0, np.cumsum(np.maximum(vv[1:], 0) * DT)]
        sE = tr.s[i0[0]] + sE * (tr.s[i1[0]] - tr.s[i0[0]]) / max(sE[-1], 1e-3)   # 엔코더 거리, 끝점만 LiDAR 로 맞춤
        hl = np.interp(sE + 0.70, tr.s, np.unwrap(tr.th))   # θ 는 뒷축 앞 0.45~0.95 m 점에서 잼 -> 그 자리 차선 방향
        hC = gf(hl - thi, 3); hLd = gf(np.unwrap(np.interp(t, po["t"], po["h"])), 3)
        m3 = gf(vv, 3) > 0.2
        dh = lambda x_: x_ - np.mean(x_[m3])
        lagC = lag_xcorr(t[m3], np.gradient(gf(hC, 10))[m3], np.gradient(gf(hLd, 10))[m3], np.arange(-0.3, 0.61, 0.01))
        # 3) 영상 지연
        st = d["steer"][:, 0]; j = np.searchsorted(d["pts_t"], st) - 1
        lat_pts = d["pts_t"] - tcap; lat_out = st[j >= 0] - tcap[j[j >= 0]]
        out[bag] = dict(lidar_lag_vs_encoder_s=lagL[0], lidar_lag_corr=lagL[1],
                        steer_delay_lidar_s=dL[0], gain_lidar=dL[2], steer_delay_lidar_free_tau_s=dL2[0], tau_free_s=dL2[3], gain_free=dL2[2],
                        lidar_lag_vs_camera_s=lagC[0], lidar_lag_vs_camera_corr=lagC[1],
                        cam_capture_to_points_med_s=float(np.median(lat_pts)), cam_capture_to_points_p95_s=float(np.percentile(lat_pts, 95)),
                        cam_capture_to_steer_med_s=float(np.median(lat_out)), cam_capture_to_steer_p95_s=float(np.percentile(lat_out, 95)),
                        cam_frames_used=int(ok.sum()))
        print(bag, {k_: round(v_, 3) if isinstance(v_, float) else v_ for k_, v_ in out[bag].items()}, flush=True)
    json.dump(out, open(M.HERE / "out/delay_meas.json", "w"), indent=1)


if __name__ == "__main__":
    main()
