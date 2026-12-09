"""16절: 첫 코너(C1)를 '바깥에 붙여 들어가 일찍 최대 우조향'하면 출구 바깥 타이어 여유가 얼마나 느나 [시뮬, 기하+차 응답].
인식·추적기 없이 정해진 경로 명령만: 직선에서 차로 가운데로부터 옆 e 에 맞춰 달리다 트랙 s = s_start 에서 최대 우조향,
차 방향이 트랙 방향을 따라잡으면 차로 가운데(옆 e_exit=0) pure pursuit 로 복귀.
차 응답 = 12~14절 실측: /drive→PWM 0.02 s + 순수 0.08 s + 1차 0.15 s, 최대 우조향 실제 반경 R (코너 분석 13절 실측 0.73~0.77 m), 속도 0.35 m/s(그 보고서 실측 0.33~0.37).
흔들기: 진입 옆 ±2 cm·방향 ±1°, R 0.73~0.77, 속도 0.33~0.40, 회차 30. 지표: 출구(s 8.2~9.6) 바깥(왼쪽) 타이어 최소 여유 [cm], 안쪽(오른쪽) 타이어 최소 여유(안쪽 선 자르기 확인).
진입 조건: 직선 구간(s < s_start)에서 모든 타이어가 선에 닿지 않음(여유 ≥ +2.285 cm)."""
import math, itertools
import numpy as np
import pandas as pd
import mcommon as M
import judge as J

tr = M.Track(); WB = 0.257; DT = 0.005
C1_K0 = 7.62     # 도면 곡률 시작 s


def run(e_in, ds_start, rng, R=0.75, v=0.35, d_lat=0.0, d_th=0.0):
    s0 = 6.3; i = int(np.argmin(np.abs(tr.s - s0)))
    x, y = tr.xy[i] + tr.n[i] * (e_in + d_lat); h = tr.th[i] + math.radians(d_th)
    dmax = math.atan(WB / R); q = []; delta = 0.0; t = 0.0; phase = 0
    s_start = C1_K0 + ds_start; ilast = i
    exitL, inR, entryMin = 9.9, 9.9, 9.9
    while True:
        ii, e, _ = tr.nearest(x, y); ii = int(ii[0]); s = tr.s[ii]
        if s > 9.8 or t > 20: break
        hd_err = (tr.th[ii] - h + math.pi) % (2 * math.pi) - math.pi
        if phase == 0 and s >= s_start: phase = 1
        tgt_e = e_in if phase == 0 else 0.0
        j = int(np.argmin(np.abs(tr.s - (s + 0.5))))
        P = tr.xy[j] + tr.n[j] * tgt_e - [x, y]
        ly = -P[0] * math.sin(h) + P[1] * math.cos(h); ld = math.hypot(*P)
        pp = max(-dmax, min(dmax, math.atan(2 * WB * ly / max(ld * ld, 1e-3))))
        # 최대 조향 유지 -> 코너 곡률 시작 뒤 pure pursuit 가 최대보다 덜 꺾으라 할 때 넘겨줌
        if phase == 1 and s > C1_K0 + 0.2 and pp > -0.9 * dmax: phase = 2
        cmd = -dmax if phase == 1 else pp
        q.append((t + 0.02 + 0.08, cmd))
        while len(q) > 1 and q[1][0] <= t: q.pop(0)
        tgt = q[0][1] if q[0][0] <= t else 0.0
        delta += min(1.0, DT / 0.15) * (tgt - delta)
        x += v * math.cos(h) * DT; y += v * math.sin(h) * DT; h += v * math.tan(delta) / WB * DT; t += DT
        if int(round(t / DT)) % 4 == 0:
            mg, sc = J.tire_margins(tr, x, y, h)
            if 8.2 <= sc <= 9.6: exitL = min(exitL, mg["FL"], mg["RL"])
            if 7.0 <= sc <= 9.6: inR = min(inR, mg["FR"], mg["RR"])
            if sc < s_start: entryMin = min(entryMin, *mg.values())
    return exitL, inR, entryMin


def main():
    rng = np.random.default_rng(0); rows = []
    E = [-0.08, 0.0, 0.05, 0.10, 0.14]          # −0.08 = 지금 차(옆 이동 −8 cm, 안쪽)
    S = [-0.4, -0.3, -0.2, -0.1, 0.0, 0.16, 0.30, 0.58]   # 0.16~0.58 = 실제 녹화의 최대 조향 시작(코너 분석 13절 s 7.78~8.20)
    for e_in, ds in itertools.product(E, S):
        res = []
        for k in range(30):
            res.append(run(e_in, ds, rng, R=rng.uniform(0.73, 0.77), v=rng.uniform(0.33, 0.40),
                           d_lat=rng.uniform(-0.02, 0.02), d_th=rng.uniform(-1, 1)))
        A = np.array(res)
        rows.append(dict(진입옆_cm=100 * e_in, 조향시작_s=round(C1_K0 + ds, 2), 시작_곡률시작대비_m=ds,
                         바깥여유_중앙_cm=100 * np.median(A[:, 0]), 바깥여유_p10_cm=100 * np.percentile(A[:, 0], 10), 바깥여유_p90_cm=100 * np.percentile(A[:, 0], 90),
                         출구이탈확률=float(np.mean(A[:, 0] < -J.THR)), 안쪽여유_최소중앙_cm=100 * np.median(A[:, 1]), 안쪽이탈확률=float(np.mean(A[:, 1] < -J.THR)),
                         진입중_닿음=float(np.mean(A[:, 2] < J.THR))))
        print(rows[-1], flush=True)
    D = pd.DataFrame(rows); D.to_csv(M.HERE / "out/c1_entry.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); print(D.round(2).to_string())


if __name__ == "__main__":
    main()
