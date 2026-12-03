"""plan_E 와 같은 답, 더 빠르게 (v3): 정거장 사이 모든 간선 비용을 '표본 수가 같은 것끼리' 묶어
몇 번의 numpy 호출로 한꺼번에 계산한 뒤, 동적계획은 9x9 작은 표로만 돈다.
표본 간격 0.05 m, 비용식, 동점 처리 순서는 원본 plan_E 와 같다."""
import math
import numpy as np
import avoid_sim as A


def plan_E3(state, edt, vmax, prev, dset=A.DSET, ds_st=A.DS_ST, max_span=2.1):
    s0, d0, p0 = state
    if s0 > A.S_GOAL - 0.4:
        return A.dense([s0, max(s0 + 0.9, A.S_GOAL)], [d0, 0.0], s0, A.S_FINISH, p0)
    k0 = math.floor(s0 / ds_st) + 1
    st = np.arange(k0 * ds_st, A.S_GOAL + 1e-6, ds_st)
    if st[-1] < A.S_GOAL - 1e-6:
        st = np.append(st, A.S_GOAL)
    st = st[st > s0 + 0.25]
    nS, nD = len(st), len(dset)
    cost = np.full((nS, nD), np.inf); par = np.full((nS, nD, 2), -1, int)
    # 시작 -> 첫 노드: 표본 수별로 묶어서
    first = [i for i in range(nS) if not (st[i] - s0 > max_span)]
    # (원본은 처음으로 max_span 넘는 곳에서 멈춤 = 앞에서부터 연속)
    first = first[:next((q for q, i in enumerate(first) if i != q), len(first))]
    groups = {}
    for i in first:
        groups.setdefault(max(int((st[i] - s0) / 0.05) + 1, 3), []).append(i)
    for n, I in groups.items():
        I = np.array(I); m = len(I)
        sh = (m, nD)
        S, D, dD, ddD = A.hermite(np.full(sh, s0), np.full(sh, d0), np.full(sh, p0), np.broadcast_to(st[I][:, None], sh), np.broadcast_to(dset, sh), n)
        J = A.seg_cost(S, D, dD, ddD, edt, vmax, A.prev_on(prev, S))
        cost[I] = J
    # 노드 -> 노드: 모든 (i, j) 간선을 표본 수별로 묶어 계산
    pairs = {}
    for i in range(nS):
        for j in range(i + 1, nS):
            L = st[j] - st[i]
            if L > max_span + 1e-6:
                break
            pairs.setdefault(max(int(L / 0.05) + 1, 3), []).append((i, j))
    EC = {}
    AA, BB = np.meshgrid(dset, dset, indexing="ij")
    for n, P in pairs.items():
        P = np.array(P); m = len(P); sh = (m, nD, nD)
        s_i = np.broadcast_to(st[P[:, 0]][:, None, None], sh); s_j = np.broadcast_to(st[P[:, 1]][:, None, None], sh)
        S, D, dD, ddD = A.hermite(s_i, np.broadcast_to(AA, sh), 0.0, s_j, np.broadcast_to(BB, sh), n)
        J = A.seg_cost(S, D, dD, ddD, edt, vmax, A.prev_on(prev, S))
        for q, (i, j) in enumerate(P):
            EC[(i, j)] = J[q]
    off = ~np.eye(nD, dtype=bool)
    for i in range(nS):
        ci = cost[i]
        if not np.isfinite(ci).any():
            continue
        for j in range(i + 1, nS):
            E = EC.get((i, j))
            if E is None:
                break
            T = ci[:, None] + (E if j == i + 1 else np.where(off, E, np.inf))   # [a, b]
            a_best = np.argmin(T, 0); v = T[a_best, np.arange(nD)]
            upd = v < cost[j]
            cost[j, upd] = v[upd]; par[j, upd, 0] = i; par[j, upd, 1] = a_best[upd]
    gb = int(np.argmin(np.abs(dset)))
    if not np.isfinite(cost[-1, gb]):
        return None
    ks, kd = [], []; i, a = nS - 1, gb
    while i >= 0:
        ks.append(st[i]); kd.append(dset[a]); i, a = par[i, a]
    ks = [s0] + ks[::-1]; kd = [d0] + kd[::-1]
    return A.dense(ks, kd, s0, A.S_FINISH, p0)
