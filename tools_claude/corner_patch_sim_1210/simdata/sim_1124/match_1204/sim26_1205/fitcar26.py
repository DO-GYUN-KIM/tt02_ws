"""26절 차 모델 맞춤 (맞춤용 bag 만): 실제 위치의 곡률 dh/ds 와 조향 µs (지연 d 만큼 앞) 짝 -> µs별 곡률 표 + 지연.
-> carfit26.json. 검증 bag 은 쓰지 않음."""
import sys, json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
sys.argv = ["x", "lane_run_1203_193549", "rec"]
import msim26 as S
FITB = ["lane_run_1203_135732", "lane_run_1203_193800", "lane_run_1204_152709"]
def samples(b, dly):
    import os
    os.environ["POSE_REALIGN"] = "1" if "135732" in b else "0"
    d = S.load(b); po = S.pose26(b); t = po["t"]
    from scipy.ndimage import uniform_filter1d
    h = uniform_filter1d(np.unwrap(po["h"]), 5); x = uniform_filter1d(po["x"], 5); y = uniform_filter1d(po["y"], 5)
    ds = np.r_[0, np.hypot(np.diff(x), np.diff(y))]; dh = np.r_[0, np.diff(h)]
    # 0.3 s 창 곡률
    tt = t[5:-5]; k = (h[10:] - h[:-10]) / np.maximum(np.cumsum(ds)[10:] - np.cumsum(ds)[:-10], 1e-3)
    v = po["v"][5:-5]; q = (v > 0.2) & (po["inl"][5:-5] >= 0.45) & ((np.cumsum(ds)[10:] - np.cumsum(ds)[:-10]) > 0.08)
    U = d["us"]; u = np.interp(tt - dly, U[:, 0], U[:, 1])
    # tau 0.15 1차 지연 효과는 창 평균으로 흡수
    return u[q], k[q], np.array([b] * q.sum())
best = None
for dly in np.arange(0.0, 0.45, 0.05):
    U_, K_, B_ = map(np.concatenate, zip(*[samples(b, dly) for b in FITB]))
    edges = np.arange(1330, 1870, 20); c = 0.5 * (edges[1:] + edges[:-1]); idx = np.digitize(U_, edges) - 1
    med = np.array([np.median(K_[idx == i]) if (idx == i).sum() >= 8 else np.nan for i in range(len(c))])
    pred = np.interp(U_, c[~np.isnan(med)], med[~np.isnan(med)]); err = float(np.median(np.abs(pred - K_)))
    print(f"지연 {dly:.2f}s  곡률 오차 중앙 {err:.3f} 1/m  표본 {len(U_)}")
    if best is None or err < best[0]: best = (err, dly, c, med, len(U_))
err, dly, c, med, n = best; ok = ~np.isnan(med)
print("선택 지연", dly, "\nµs 곡률(1/m)", [(int(a), round(float(b), 2)) for a, b in zip(c[ok], med[ok])])
json.dump(dict(delay=float(dly), us=c[ok].tolist(), k=med[ok].tolist(), fit_bags=FITB, n=n, err=err), open(HERE / "carfit26.json", "w"), ensure_ascii=False, indent=1)
