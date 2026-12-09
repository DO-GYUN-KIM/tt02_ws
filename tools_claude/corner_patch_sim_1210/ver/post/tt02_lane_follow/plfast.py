"""perline 계산 핵심의 numba 판 (lane_core 의 LaneModel.samples / signed_dist / fit_to_points 와 같은 계산).
numba 가 없으면 import 실패 -> perline 은 원래 numpy 경로를 씀."""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def samples(p, s):
    n = s.shape[0]
    psi = np.empty(n); C = np.empty((n, 2))
    for i in range(n):
        psi[i] = p[1] + p[2] * s[i] + 0.5 * p[3] * s[i] * s[i]
    C[0, 0] = 0.0; C[0, 1] = p[0]
    for i in range(1, n):
        pm = 0.5 * (psi[i] + psi[i - 1]); ds = s[i] - s[i - 1]
        C[i, 0] = C[i - 1, 0] + math.cos(pm) * ds
        C[i, 1] = C[i - 1, 1] + math.sin(pm) * ds
    return C, psi


@njit(cache=True)
def signed_dist(P, C):
    """lane_core.signed_dist 와 같음: 첫/끝 구간은 연장 허용. 반환 (부호 거리, 연속 인덱스)"""
    N = P.shape[0]; M = C.shape[0] - 1
    d = np.empty(N); sidx = np.empty(N)
    for k in range(N):
        px = P[k, 0]; py = P[k, 1]
        best = 1e18; bj = 0; bt = 0.0
        for j in range(M):
            ax = C[j, 0]; ay = C[j, 1]; bx = C[j + 1, 0] - ax; by = C[j + 1, 1] - ay
            L2 = bx * bx + by * by
            t = ((px - ax) * bx + (py - ay) * by) / L2
            if j == 0 and j == M - 1:
                tc = t
            elif j == 0:
                tc = min(t, 1.0)
            elif j == M - 1:
                tc = max(t, 0.0)
            else:
                tc = min(max(t, 0.0), 1.0)
            qx = ax + tc * bx - px; qy = ay + tc * by - py
            d2 = qx * qx + qy * qy
            if d2 < best:
                best = d2; bj = j; bt = tc
        ax = C[bj, 0]; ay = C[bj, 1]; bx = C[bj + 1, 0] - ax; by = C[bj + 1, 1] - ay
        cr = bx * (py - ay) - by * (px - ax)
        sg = 1.0 if cr > 0 else (-1.0 if cr < 0 else 0.0)
        d[k] = sg * math.sqrt(best); sidx[k] = bj + bt
    return d, sidx


@njit(cache=True)
def _res(q, P, side, w, s, prior, pw, use_prior):
    C, psi = samples(q, s)
    d, _ = signed_dist(P, C)
    N = P.shape[0]
    r = np.empty(N + (4 if use_prior else 0))
    for i in range(N):
        r[i] = d[i] - side[i] * w / 2
    if use_prior:
        for i in range(4):
            r[N + i] = pw[i] * (q[i] - prior[i])
    return r


@njit(cache=True)
def fit(p0, P, side, w, s, iters, prior, pw, use_prior):
    """lane_core.fit_to_points 와 같은 가우스-뉴턴 (수치 미분, 한 번 이동 제한)"""
    p = p0.copy()
    eps = np.array([1e-4, 1e-4, 1e-3, 1e-3])
    lo = np.array([-0.1, -0.3, -1.0, -2.0]); hi = np.array([0.1, 0.3, 1.0, 2.0])
    for _ in range(iters):
        r0 = _res(p, P, side, w, s, prior, pw, use_prior)
        J = np.empty((r0.shape[0], 4))
        for k in range(4):
            q = p.copy(); q[k] += eps[k]
            J[:, k] = (_res(q, P, side, w, s, prior, pw, use_prior) - r0) / eps[k]
        dp = np.linalg.lstsq(J, -r0)[0]
        mx = 0.0
        for k in range(4):
            dp[k] = min(max(dp[k], lo[k]), hi[k])
            p[k] += dp[k]
            mx = max(mx, abs(dp[k]))
        if mx < 1e-4:
            break
    return p


class FastLC:
    """lane_core 모듈 대신 PerLineEstimator 에 넘기는 겉모양 (같은 계산, numba)"""
    S_GRID = np.linspace(0.0, 2.4, 49)

    class LaneModel:
        @staticmethod
        def samples(p, s=None):
            if s is None:
                s = FastLC.S_GRID
            return samples(np.asarray(p, np.float64), np.asarray(s, np.float64))

    @staticmethod
    def signed_dist(P, C, psi=None):
        return signed_dist(np.ascontiguousarray(P, np.float64), np.ascontiguousarray(C, np.float64))

    @staticmethod
    def fit_to_points(p0, P, side, w, iters=6, prior=None, prior_w=None):
        P = np.ascontiguousarray(P, np.float64)
        side = np.ascontiguousarray(side, np.float64)
        up = prior is not None
        pr = np.asarray(prior if up else np.zeros(4), np.float64)
        pw = np.asarray(prior_w if up else np.zeros(4), np.float64)
        return fit(np.asarray(p0, np.float64), P, side, float(w), FastLC.S_GRID, int(iters), pr, pw, up)

    @staticmethod
    def transform_model(p, dx, dy, dyaw):
        C, _ = FastLC.LaneModel.samples(p, np.linspace(0, 2.4, 25))
        C = C - np.array([dx, dy])
        cs, sn = math.cos(dyaw), math.sin(dyaw)
        C = C @ np.array([[cs, -sn], [sn, cs]])
        keep = C[:, 0] >= -0.3
        C = C[keep] if keep.sum() >= 4 else C
        q0 = np.array([np.interp(0.0, C[:, 0], C[:, 1]) if C[0, 0] <= 0 <= C[-1, 0] else C[0, 1],
                       math.atan2(C[1, 1] - C[0, 1], C[1, 0] - C[0, 0]) if len(C) > 1 else p[1], p[2], p[3]])
        return FastLC.fit_to_points(q0, C, np.zeros(len(C)), 0.0, iters=3)

    FAST = True

    @staticmethod
    def fit_s(p0, P, s, iters, prior=None, prior_w=None):
        """격자 s 를 직접 주는 맞춤 (perline._gn 용, 가운데 점 0)"""
        P = np.ascontiguousarray(P, np.float64)
        up = prior is not None
        pr = np.asarray(prior if up else np.zeros(4), np.float64)
        pw = np.asarray(prior_w if up else np.zeros(4), np.float64)
        return fit(np.asarray(p0, np.float64), P, np.zeros(len(P)), 0.0, np.asarray(s, np.float64), int(iters), pr, pw, up)
