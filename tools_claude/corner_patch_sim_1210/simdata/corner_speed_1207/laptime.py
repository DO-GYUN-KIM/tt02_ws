import sys, pathlib, numpy as np, math
MH = pathlib.Path(__file__).resolve().parent.parent / "sim_1124/match_1204"
sys.path[:0] = [str(MH), str(MH / "sim25_1205"), str(MH / "sim26_1205")]
import mcommon as M
tr = M.Track(); s = tr.s; L = float(s[-1]); print("track len", round(L, 2))
src = (MH / "sim26_1205/msim_spd_1207.py").read_text(encoding="utf-8")
i = src.index("def corners("); j = src.index("\ndef ", i + 5); ns = {"np": np, "M": M, "math": math}; exec(src[i:j], ns)
segs = ns["corners"](tr); print("corners", [(round(a, 2), round(b, 2)) for a, b in segs], "corner total", round(sum(b - a for a, b in segs), 2))
def lap(vs, vc, acc=0.4, dec=1.0, ds=0.01):
    g = np.arange(0, L, ds); v = np.full(len(g), vs)
    for a, b in segs: v[(g >= a) & (g <= b)] = min(vc, vs)
    for k in range(1, len(g)): v[k] = min(v[k], math.sqrt(v[k - 1] ** 2 + 2 * acc * ds))
    for k in range(len(g) - 2, -1, -1): v[k] = min(v[k], math.sqrt(v[k + 1] ** 2 + 2 * dec * ds))
    return float(np.sum(ds / np.maximum(v, 0.05)))
for vs, vc in ((0.4, 0.4), (0.5, 0.5), (0.7, 0.45), (0.8, 0.4), (0.8, 0.5)):
    print(vs, vc, "lap %.1f s (accel 0.4)" % lap(vs, vc), "%.1f s (accel 0.8)" % lap(vs, vc, acc=0.8))
