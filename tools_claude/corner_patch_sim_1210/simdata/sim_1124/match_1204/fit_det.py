"""det_real_frames.pkl (차 기록 점, 135732, v2 위치) -> detlib.npz (sim 새 검출 모델의 분포). 손으로 정한 값 없음."""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import mcommon as M
F = pd.read_pickle(M.HERE / "out/det_real_frames.pkl"); F = F[~F.fork].sort_values("t")
out = {}
dts = np.diff(F.t.values); out["ar_dt"] = float(np.median(dts))
runs = []
for nm in ("L", "R"):
    miss = (F[f"rec_{nm}"].values < 0.2) & np.isfinite(F[f"rec_{nm}"].values); c = 0
    for m_ in miss:
        if m_: c += 1
        elif c: runs.append(c); c = 0
out["miss_dur"] = float(max(np.mean(runs) if runs else 1, 1) * out["ar_dt"])
lag = []
for z, g in (("S", F[~F.corner]), ("C", F[F.corner])):
    rL, rR = g.rec_L.values, g.rec_R.values; r = np.r_[rL, rR]; r = r[np.isfinite(r)]
    out[f"pmiss_{z}"] = float(np.mean(r < 0.2))
    for k, col in (("wht", "rec_W"), ("oth", "rec_O")):
        v = g[col].dropna().values if col in g else np.zeros(0)
        out[f"keep_{k}_{z}"] = float(np.mean(v)) if len(v) else 0.0
    sh = np.r_[g.get("short_L", pd.Series(dtype=float)).dropna(), g.get("short_R", pd.Series(dtype=float)).dropna()]
    out[f"short_{z}"] = sh if len(sh) else np.zeros(1)
    res = np.concatenate([e for e in g._res if isinstance(e, np.ndarray)])
    out[f"res_{z}"] = res
    a = g[["al_th", "al_x", "al_y"]].dropna().values
    out[f"ar_mu_{z}"] = a.mean(0); out[f"ar_sd_{z}"] = a.std(0)
    if len(a) > 10:
        lag.append([np.corrcoef(a[:-1, k], a[1:, k])[0, 1] for k in range(3)])
    blobs = []
    for P in g._fp:
        if not isinstance(P, np.ndarray) or len(P) == 0: continue
        pr = cKDTree(P).query_pairs(0.04, output_type="ndarray")
        A = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))) if len(pr) else coo_matrix((len(P), len(P)))
        n, lab = connected_components(A, directed=False)
        blobs += [P[lab == i] for i in range(n)]
    lib = np.empty(len(blobs), object); lib[:] = blobs
    out[f"fp_{z}"] = lib; out[f"fp_rate_{z}"] = float(g.fp_blobs.mean())
out["ar_rho"] = float(np.clip(np.nanmean(np.array(lag)[:1]) if lag else 0.6, 0, 0.95))
np.savez(M.HERE / "out/detlib.npz", **out)
for k, v in out.items():
    print(k, v if np.ndim(v) == 0 or (hasattr(v, "dtype") and v.dtype != object and v.size <= 3) else f"표본 {len(v)}")
