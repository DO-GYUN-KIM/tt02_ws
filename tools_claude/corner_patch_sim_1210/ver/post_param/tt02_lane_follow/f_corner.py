"""F "안쪽 선 거리 유지" 코너 길 + B(통로 안쪽) 대체 경로. 시뮬(lane_eval_1130/sim3/corner_opts.py, 12-01)에서 그대로 떼어 옴.

쓰는 법 (실차 lane_follow 노드):
    import lane_core as LC            # 노드가 이미 쓰는 lane_core (LaneModel.samples, signed_dist, fit_to_points 필요)
    from f_corner import corner_path
    lp, mode = est.update(pts, t)     # 추적기 결과 lp = [e0, psi0, k0, k1] (차 기준, 왼쪽 +)
    if not est.lost:
        lp = corner_path(LC, lp, pts, est.w, q)   # q = f_params.yaml 의 corner 묶음
    -> 이 lp 를 그대로 조향기(PurePursuit 등)에 넘김. lane_core.LaneFollower.modifier 자리에 끼우면 됨.

pts = 추적기에 넣은 것과 같은 바닥 점 (차 기준 x 앞, y 왼쪽, m). 학습 모델 마스크 -> 바닥 투영 점.
q["corner_mode"]: "center"(가운데 그대로) / "inside"(B) / "inner"(F). 실차 비교는 inside vs inner.
"""
import numpy as np


def sat(x):
    return np.clip(x, -1.0, 1.0)


def _shift(LC, lp, d, s, C, psi):
    n = np.c_[-np.sin(psi), np.cos(psi)]
    P2 = C + n * d[:, None]
    return LC.fit_to_points(np.asarray(lp, float), P2, np.zeros(len(P2)), 0.0, iters=4)


def inside_path(LC, lp, q):
    """B 통로 안쪽: d = dmax * sat(k/k_ref) 만큼 가운데선을 옆으로 옮김 (왼쪽 +, 왼쪽 코너면 왼쪽으로)"""
    lp = np.asarray(lp, float)
    s = np.linspace(0.0, 2.4, 49)
    C, psi = LC.LaneModel.samples(lp, s)
    k = lp[2] + lp[3] * s
    d = np.clip(q["dmax"] * sat(k / q["k_ref"]), -q["dmax"], q["dmax"])
    return _shift(LC, lp, d, s, C, psi)


def inner_dist_path(LC, lp, pts, w, q, stat=None):
    """F 안쪽 선 거리 유지.
    코너(앞 1.2 m 평균 |곡률| >= in_k_min)에서 안쪽 선 근처 점(예상 안쪽 선 -in_gate_in ~ +in_gate_out)이
    in_min_pts 개 이상이고 앞뒤 길이 in_min_span 이상이면: 그 점으로 안쪽 선 곡선을 맞추고, 거기서 d_in 만큼 차로 쪽 길을 따라감.
    그 외(직선, 안쪽 선이 안 보임/모자람)에는 B 와 같은 d = dmax*sat(k/k_ref).
    본 점 끝 + in_extrap 보다 먼 곳도 B 값. 옆 이동은 ±in_lim 으로 자름."""
    lp = np.asarray(lp, float)
    s = np.linspace(0.0, 2.4, 49)
    C, psi = LC.LaneModel.samples(lp, s)
    k = lp[2] + lp[3] * s
    ks = sat(k / q["k_ref"])
    kbar = float(np.mean(k[: len(s) // 2]))
    d = q["dmax"] * ks                                           # 대체 = B
    used = False
    if abs(kbar) >= q["in_k_min"] and pts is not None and len(pts) >= q["in_min_pts"]:
        sg = 1.0 if kbar > 0 else -1.0                           # 안쪽 = 꺾는 쪽
        P = np.asarray(pts, float)[:, :2]
        dq, _ = LC.signed_dist(P, C, psi)
        lo, hi = w / 2 - q["in_gate_in"], w / 2 + q["in_gate_out"]
        Pin = P[(sg * dq > lo) & (sg * dq < hi)]
        if len(Pin) >= q["in_min_pts"] and np.ptp(Pin[:, 0]) >= q["in_min_span"]:
            used = True
            p0 = lp.copy(); p0[0] += sg * w / 2
            lpi = LC.fit_to_points(p0, Pin, np.zeros(len(Pin)), 0.0, iters=4)
            Ci, psii = LC.LaneModel.samples(lpi, s)
            ni = np.c_[-np.sin(psii), np.cos(psii)]
            T = Ci - sg * ni * q["d_in"]
            dt, _ = LC.signed_dist(T, C, psi)
            obs = C[:, 0] <= Pin[:, 0].max() + q["in_extrap"]
            d = np.where(obs, np.abs(ks) * dt, d)
    if stat is not None:                                         # 로그용: 코너 장면 중 안쪽 선을 실제로 쓴 비율
        stat["corner"] = stat.get("corner", 0) + int(abs(kbar) >= q["in_k_min"])
        stat["inner"] = stat.get("inner", 0) + int(used)
    d = np.clip(d, -q["in_lim"], q["in_lim"])
    return _shift(LC, lp, d, s, C, psi)


def corner_path(LC, lp, pts, w, q, stat=None):
    m = q.get("corner_mode", "inside")
    if m == "center":
        return np.asarray(lp, float)
    if m == "inner":
        return inner_dist_path(LC, lp, pts, w, q, stat)
    return inside_path(LC, lp, q)


def make_flip_guard(LC, base, inner_update, q):
    """(선택, 기본 꺼짐) 곡선 튐 거부. base = 추적기 객체(m.p, mode, w 를 가진 LaneEstimator 계열),
    inner_update = 원래 base.update. 새 곡선이 앞 sf_s m 안에서 직전 곡선보다 폭의 sf_jump 배 넘게 벗어나면
    그 장면은 받지 않고 직전 곡선을 씀(sf_frames 장면 넘게 이어지면 받음).
    sf_any=false: "왼쪽 선만 <-> 오른쪽 선만" 바뀔 때만 검사 / true: 늘 검사.
    쓰는 법: est.update = make_flip_guard(LC, est, est.update, q_tr)"""
    jump = q["sf_jump"]; nmax = int(q["sf_frames"]); S = q["sf_s"]
    st = dict(n=0)
    ss = np.array([0.0, 0.5 * S, S])

    def update(pts, t):
        p_prev = base.m.p.copy(); mode_prev = base.mode
        lp, mode = inner_update(pts, t)
        flip = {mode_prev, mode} == {"left_only", "right_only"}
        if q.get("sf_any", False) and mode_prev not in ("hold", "lost", "init") and mode not in ("hold", "lost", "init"):
            flip = True
        jmp = float(np.max(np.abs(LC.LaneModel.samples(base.m.p, ss)[0][:, 1] - LC.LaneModel.samples(p_prev, ss)[0][:, 1]))) if flip else 0.0
        if flip and jmp > jump * base.w and st["n"] < nmax:
            st["n"] += 1
            base.m.p = p_prev; base.mode = mode_prev
            return base.m.p.copy(), base.mode
        if not flip:
            st["n"] = 0
        return lp, mode
    return update
