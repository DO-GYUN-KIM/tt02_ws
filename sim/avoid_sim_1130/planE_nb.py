"""plan_E 의 numba(기계어 번역) 판. 비용식·표본 간격·동점 순서는 원본과 같고, 계산 순서 차이로 소수점 끝자리만 다를 수 있음."""
import math
import numpy as np
from numba import njit
import avoid_sim as A


@njit(cache=True)
def _interp(x, xp, fp):
    n = len(xp)
    if x <= xp[0]:
        return fp[0]
    if x >= xp[n - 1]:
        return fp[n - 1]
    lo = 0; hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if xp[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - xp[lo]) / (xp[hi] - xp[lo]) if xp[hi] > xp[lo] else 0.0
    return fp[lo] + w * (fp[hi] - fp[lo])


@njit(cache=True, fastmath=False)
def edge_cost(sa, da, pa, sb, db, n, edt, GS0, GD0, RES, NS, ND, pS, pD, use_prev,
              vmax, KL, DL, MH, soft, wt, wc, wd, wcons, wk, wcoll, ALAT, co, CR):
    L = sb - sa; J = 0.0; bad = False
    for q in range(n):
        t = q / (n - 1)
        t2 = t * t; t3 = t2 * t
        S = sa + L * t
        D = (2 * t3 - 3 * t2 + 1) * da + (t3 - 2 * t2 + t) * L * pa + (-2 * t3 + 3 * t2) * db
        dD = ((6 * t2 - 6 * t) * da + (3 * t2 - 4 * t + 1) * L * pa + (-6 * t2 + 6 * t) * db) / L
        ddD = ((12 * t - 6) * da + (6 * t - 4) * L * pa + (-12 * t + 6) * db) / (L * L)
        ds = L / (n - 1)
        k = abs(ddD) / (1 + dD * dD) ** 1.5
        if k > KL or abs(D) > DL:
            return np.inf
        psi = math.atan(dD); c = math.cos(psi); s_ = math.sin(psi)
        clr = 1e9
        for m in range(3):
            i = int(np.rint((S + co[m] * c - GS0) / RES)); j = int(np.rint((D + co[m] * s_ - GD0) / RES))
            i = min(max(i, 0), NS - 1); j = min(max(j, 0), ND - 1)
            v = edt[i, j] - CR
            if v < clr:
                clr = v
        if not soft and clr < MH:
            return np.inf
        vl = min(vmax, math.sqrt(ALAT / max(k, 1e-6)))
        J += wt * ds / vl + wc * ds * math.exp(-(clr - MH) / 0.05) + wd * ds * D * D + wk * ds * k * k
        if soft:
            J += wcoll * ds * max(MH - clr, 0.0)
        if use_prev:
            Dp = _interp(S, pS, pD)
            J += wcons * ds * (D - Dp) ** 2
    return np.inf if bad else J


@njit(cache=True)
def dp(s0, d0, p0, st, dset, max_span, edt, GS0, GD0, RES, NS, ND, pS, pD, use_prev,
       vmax, KL, DL, MH, soft, wt, wc, wd, wcons, wk, wcoll, ALAT, co, CR):
    nS = len(st); nD = len(dset)
    cost = np.full((nS, nD), np.inf); pi = -np.ones((nS, nD), np.int64); pa = -np.ones((nS, nD), np.int64)
    for i in range(nS):
        if st[i] - s0 > max_span:
            break
        n = max(int((st[i] - s0) / 0.05) + 1, 3)
        for b in range(nD):
            J = edge_cost(s0, d0, p0, st[i], dset[b], n, edt, GS0, GD0, RES, NS, ND, pS, pD, use_prev,
                          vmax, KL, DL, MH, soft, wt, wc, wd, wcons, wk, wcoll, ALAT, co, CR)
            if J < cost[i, b]:
                cost[i, b] = J
    for i in range(nS):
        for a in range(nD):
            if not np.isfinite(cost[i, a]):
                continue
            for j in range(i + 1, nS):
                L = st[j] - st[i]
                if L > max_span + 1e-6:
                    break
                n = max(int(L / 0.05) + 1, 3)
                for bb in range(nD + 1):
                    if bb == 0:
                        if j != i + 1:
                            continue
                        b = a
                    else:
                        b = bb - 1
                        if b == a:
                            continue
                    J = cost[i, a] + edge_cost(st[i], dset[a], 0.0, st[j], dset[b], n, edt, GS0, GD0, RES, NS, ND, pS, pD, use_prev,
                                               vmax, KL, DL, MH, soft, wt, wc, wd, wcons, wk, wcoll, ALAT, co, CR)
                    if J < cost[j, b]:
                        cost[j, b] = J; pi[j, b] = i; pa[j, b] = a
    return cost, pi, pa


def plan_Enb(state, edt, vmax, prev, dset=A.DSET, ds_st=A.DS_ST, max_span=2.1):
    s0, d0, p0 = state
    if s0 > A.S_GOAL - 0.4:
        return A.dense([s0, max(s0 + 0.9, A.S_GOAL)], [d0, 0.0], s0, A.S_FINISH, p0)
    k0 = math.floor(s0 / ds_st) + 1
    st = np.arange(k0 * ds_st, A.S_GOAL + 1e-6, ds_st)
    if st[-1] < A.S_GOAL - 1e-6:
        st = np.append(st, A.S_GOAL)
    st = st[st > s0 + 0.25]
    up = prev is not None
    pS, pD = (np.ascontiguousarray(prev[0], float), np.ascontiguousarray(prev[1], float)) if up else (np.zeros(1), np.zeros(1))
    W = A.W
    cost, pi, pa = dp(float(s0), float(d0), float(p0), st, np.asarray(dset, float), max_span, edt, A.GS0, A.GD0, A.RES, A.NS, A.ND,
                      pS, pD, up, vmax, A.KAPPA_LIM, A.D_LIM, A.M_HARD, A.SOFT, W['t'], W['c'], W['d'], W['cons'], W['k'], A.W_COLL,
                      A.A_LAT, A.CIRC_OFF.astype(float), A.CIRC_R)
    nS = len(st); gb = int(np.argmin(np.abs(dset)))
    if not np.isfinite(cost[-1, gb]):
        return None
    ks, kd = [], []; i, a = nS - 1, gb
    while i >= 0:
        ks.append(st[i]); kd.append(dset[a]); i, a = pi[i, a], pa[i, a]
    return A.dense([s0] + ks[::-1], [d0] + kd[::-1], s0, A.S_FINISH, p0)
