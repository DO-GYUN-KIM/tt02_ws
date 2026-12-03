"""코너 도는 방법 (3단계 시뮬 비교용, 2026-11-30). 차선 가운데 곡선(LaneModel)을 받아 "따라갈 길"로 바꾼다.

  center : 차선 가운데 그대로 (A, C)
  inside : 코너에서 안쪽으로 붙기 (B 통로 유지: 선 안 통로에서 덜 꺾이는 길)
  oio    : 아웃-인-아웃 (D): 코너 입구 전엔 바깥, 정점에선 안쪽, 출구로 갈수록 가운데로
길 옮김 양 d(s) [m, 왼쪽 +], 곡률 k(s) 는 추적기 곡선에서 읽음:
  inside : d = dmax * sat(k(s)/k_ref)
  oio    : d = dmax * ( sat(k(s)/k_ref) - sat(k(s+a)/k_ref) * (1 - |sat(k(s)/k_ref)|) )
           입구(지금 k≈0, 앞 k 큼) -> 바깥, 정점(지금 k 큼) -> 안쪽
dmax 는 선 중심 0.26 m - 차 반폭 0.105 - 여유 margin 으로 계산 (숫자는 sim3.yaml)
"""
import math
import numpy as np


def sat(x):
    return np.clip(x, -1.0, 1.0)


def mincurv_offsets(lp, q):
    """E 최소 곡률 길 (11-30 도균 선택). 레이싱 팀의 minimum-curvature 방식(예: TUM global_racetrajectory_optimization)을
    매 장면 짧은 구간에 적용. 차선 가운데선 기준 옆 이동 d(s) [m, 왼쪽 +] 를 정함:
      최소화  sum_i ( kc_i + kc_i^2 d_i + d''_i )^2  + w_reg sum d_i^2 + w_d0 (d_0 - d_car)^2
      조건    |d_i| <= 차선 반폭 - 차 반폭 - 선 반폭 - 여유
    (kc^2 d 는 옆으로 옮긴 곡선의 곡률 변화 1차 근사, d'' 는 길의 휨). 범위 있는 최소제곱(scipy lsq_linear)."""
    from scipy.optimize import lsq_linear
    n = int(q.get("mc_n", 41)); S = float(q.get("mc_horizon", 2.0))
    s = np.linspace(0.0, S, n); h = s[1] - s[0]
    kc = lp[2] + lp[3] * s
    A = []; b = []
    for i in range(1, n - 1):
        r = np.zeros(n); r[i - 1] = r[i + 1] = 1.0 / h**2; r[i] = -2.0 / h**2 + kc[i] ** 2
        A.append(r); b.append(-kc[i])
    wr = math.sqrt(q.get("mc_w_reg", 1e-3))
    for i in range(n):
        r = np.zeros(n); r[i] = wr; A.append(r); b.append(0.0)
    lim = q["mc_half_w"] - q["mc_car_half"] - q["mc_line_half"] - q["mc_margin"]
    lim = max(lim, 0.0)
    lo = np.full(n, -lim); hi = np.full(n, lim)
    d0 = float(np.clip(-lp[0], -lim, lim))           # 차 지금 위치(가운데선 기준 -e0)에서 출발: 첫 점 고정
    lo[0] = d0 - 1e-6; hi[0] = d0 + 1e-6
    res = lsq_linear(np.array(A), np.array(b), bounds=(lo, hi), method="bvls")
    return s, res.x


def offset_path(LC, lp, mode, q):
    if mode == "center":
        return lp
    if mode == "mincurv":
        s, d = mincurv_offsets(np.asarray(lp, float), q)
        C, psi = LC.LaneModel.samples(lp, s)
        n_ = np.c_[-np.sin(psi), np.cos(psi)]
        P = C + n_ * d[:, None]
        m = int(len(P) * q.get("mc_fit_frac", 0.85))     # 끝 쪽은 다음 구간 정보가 없어 흔들리므로 맞춤에서 뺌
        return LC.fit_to_points(np.array(lp, float), P[:m], np.zeros(m), 0.0, iters=4)
    s = np.linspace(0.0, 2.4, 49)
    C, psi = LC.LaneModel.samples(lp, s)
    k = lp[2] + lp[3] * s
    kr = q["k_ref"]
    ks = sat(k / kr)
    if mode == "inside":
        d = q["dmax"] * ks
    elif mode == "oio":
        ka = sat((lp[2] + lp[3] * (s + q["a_ahead"])) / kr)
        # 11-30: 안쪽(정점)은 코너에서 넓어진 폭까지 (dmax_apex), 바깥(입구)은 직선 폭 기준 dmax
        d_in = q.get("dmax_apex", q["dmax"]) * ks
        d_out = -q["dmax"] * ka * (1.0 - np.abs(ks))
        d = d_in + d_out
    else:
        raise ValueError(mode)
    lim = max(q["dmax"], q.get("dmax_apex", q["dmax"])) if mode == "oio" else q["dmax"]
    d = np.clip(d, -lim, lim)
    n = np.c_[-np.sin(psi), np.cos(psi)]
    P = C + n * d[:, None]
    return LC.fit_to_points(np.array(lp, float), P, np.zeros(len(P)), 0.0, iters=4)
