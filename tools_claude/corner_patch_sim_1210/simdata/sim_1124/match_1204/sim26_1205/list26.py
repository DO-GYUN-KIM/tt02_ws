"""실제 코너 통과 목록 (모든 bag): 코너 번호, 위치 품질, 실제 최소 여유·이탈. -> real26.csv"""
import sys, pathlib, importlib
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent
BAGS = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_185021", "lane_run_1203_193549", "lane_run_1203_193800",
        "lane_run_1204_152535", "lane_run_1204_152709", "lane_run_1204_154819", "lane_run_1204_163118", "lane_run_1204_163341", "lane_run_1204_164103", "lane_run_1204_171644", "lane_run_1204_173126"]
rows = []
for b in BAGS:
    sys.argv = ["x", b, "rec", "1"]
    import os
    if "135732" in b: os.environ["POSE_REALIGN"] = "1"
    else: os.environ.pop("POSE_REALIGN", None)
    if "msim26" in sys.modules: del sys.modules["msim26"]
    if "carnode" in sys.modules and "_1204_" not in b and sys.modules["carnode"].__name__ == "carnode3": del sys.modules["carnode"]
    import msim26 as S
    po = S.pose26(b); tr = S.M.Track(); segs = S.corners(tr)
    for P in S.passages(po, tr, segs):
        m = (po["t"] >= P["t_in"] - 2) & (po["t"] <= P["t_in"] + 5)
        mr, dr = S.margins(tr, po["x"][m], po["y"][m], po["h"][m], P["s0"], P["s1"])
        rows.append(dict(bag=b, **P, real_min=mr, real_dep=dr))
D = pd.DataFrame(rows); D.to_csv(HERE / "real26.csv", index=False, encoding="utf-8-sig")
print("corners", segs)
print(D.assign(good=D.good.round(2), real_min=(100 * D.real_min).round(1))[["bag", "corner", "s0", "good", "real_min", "real_dep"]].to_string())
