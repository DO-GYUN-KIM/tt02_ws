"""차 모델 확인: 실제 기록 조향 PWM(/drive/output_us)을 같은 차 모델(µs 표 -> 바퀴 각, 순수 0.08 s + 1차 0.15 s)에 넣고
실제 속도(엔코더)로 실제 위치(s≈6.3)에서 출발 -> C1 출구 바깥 타이어 최소 여유를 실제와 비교. 같으면 16절 진입 표의 차 모델을 믿을 수 있음."""
import math
import numpy as np
import mcommon as M, judge as J, carnode as CN

tr = M.Track(); WB = 0.257; DT = 0.005
V = CN.VEH_SONG2; A_T = np.array(V["steer_angle_rad"]); U_T = np.array(V["steer_us"])


def replay(bag, gain=1.0, pure=0.08, tau=0.15):
    d = np.load(M.HERE / "bagx" / f"{bag}.npz"); po = M.pose_v2(bag)
    ii, _, _ = tr.nearest(po["x"], po["y"]); s = tr.s[ii]
    k0 = int(np.nonzero((s > 6.3) & (po["v"] > 0.1))[0][0])
    t = po["t"][k0]; x, y, h = po["x"][k0], po["y"][k0], po["h"][k0]
    e = d["enc"]; te = e[:, 0]; kk = np.searchsorted(te, te - 0.1)
    ve = (e[:, 3] - e[np.clip(kk, 0, None), 3]) * V["enc_m_per_count"] / np.maximum(te - te[np.clip(kk, 0, None)], 1e-3)
    us = d["us"]; lam = J.M and 0.0
    delta = float(np.interp(np.interp(t - pure, us[:, 0], us[:, 1]), U_T, A_T)) * gain
    exitL = 9.9; real = 9.9
    for _ in range(int(12 / DT)):
        tgt = gain * float(np.interp(np.interp(t - pure, us[:, 0], us[:, 1]), U_T, A_T))
        delta += min(1.0, DT / tau) * (tgt - delta)
        v = float(np.interp(t, te - 0.05, ve))
        x += v * math.cos(h) * DT; y += v * math.sin(h) * DT; h += v * math.tan(delta) / WB * DT; t += DT
        mg, sc = J.tire_margins(tr, x, y, h)
        if 8.2 <= sc <= 9.6: exitL = min(exitL, mg["FL"], mg["RL"])
        if sc > 9.7: break
    return exitL


if __name__ == "__main__":
    import json
    real = {"lane_run_1203_135108_area": -11.6, "lane_run_1203_135732": 4.1, "lane_run_1203_185021": -16.9, "lane_run_1203_193549": 0.7, "lane_run_1203_193800": -29.6}
    out = {}
    for b, r in real.items():
        res = {f"pure{p}_g{g}": round(100 * replay(b, g, p), 1) for p in (0.08, 0.18) for g in (1.0, 0.9)}
        out[b] = dict(real_cm=r, **res); print(b, out[b], flush=True)
    json.dump(out, open(M.HERE / "out/c1_replay.json", "w"), ensure_ascii=False, indent=1)
