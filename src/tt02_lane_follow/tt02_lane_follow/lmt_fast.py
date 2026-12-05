import numpy as np
from numba import njit

@njit(cache=True, fastmath=True)
def proj_nb(P, C):
    n = P.shape[0]; m = C.shape[0] - 1
    d_out = np.empty(n); s_out = np.empty(n); b_out = np.empty(n)
    seg = np.empty(m); s0 = np.empty(m + 1); s0[0] = 0.0
    for k in range(m):
        dx = C[k+1,0]-C[k,0]; dy = C[k+1,1]-C[k,1]
        seg[k] = max(np.sqrt(dx*dx+dy*dy), 1e-9); s0[k+1] = s0[k] + seg[k]
    for i in range(n):
        px = P[i,0]; py = P[i,1]
        best = 1e18; bj = 0; bt = 0.0
        for k in range(m):
            ax = C[k,0]; ay = C[k,1]; bx = C[k+1,0]-ax; by = C[k+1,1]-ay
            L2 = seg[k]*seg[k]
            t = ((px-ax)*bx + (py-ay)*by)/L2
            if k == 0 and m == 1:
                tc = t
            elif k == 0:
                tc = min(t, 1.0)
            elif k == m-1:
                tc = max(t, 0.0)
            else:
                tc = min(max(t, 0.0), 1.0)
            qx = ax + tc*bx; qy = ay + tc*by
            dd = (px-qx)**2 + (py-qy)**2
            if dd < best:
                best = dd; bj = k; bt = tc
        ax = C[bj,0]; ay = C[bj,1]; bx = C[bj+1,0]-ax; by = C[bj+1,1]-ay
        cr = bx*(py-ay) - by*(px-ax)
        sg = 1.0 if cr >= 0 else -1.0
        d_out[i] = sg*np.sqrt(best)
        s_out[i] = s0[bj] + bt*seg[bj]
        if bt > 1: b_out[i] = (bt-1)*seg[bj]
        elif bt < 0: b_out[i] = bt*seg[bj]
        else: b_out[i] = 0.0
    return d_out, s_out, b_out


@njit(cache=True)
def win_quant_nb(si, e, Sn, win, qq, out):
    """정렬된 si(호 길이) 와 값 e: 각 Sn[i] 앞뒤 win 안 값들의 qq 분위수 (3개 미만이면 out 그대로)"""
    n = len(Sn); m = len(si); lo = 0; hi = 0
    buf = np.empty(m)
    for i in range(n):
        while lo < m and si[lo] < Sn[i] - win:
            lo += 1
        if hi < lo:
            hi = lo
        while hi < m and si[hi] <= Sn[i] + win:
            hi += 1
        k = hi - lo
        if k >= 3:
            for j in range(k):
                buf[j] = e[lo + j]
            b = np.sort(buf[:k])
            pos = qq * (k - 1); a = int(np.floor(pos)); f = pos - a
            if a + 1 < k:
                out[i] = b[a] * (1 - f) + b[a + 1] * f
            else:
                out[i] = b[a]
    return out
