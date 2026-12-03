"""배치 실행: python batch.py <배치.pkl> <결과.csv>
설정(평가 기준 11-30 반영): 길 없으면 진행(proceed) 기본, 정지(stop) 비교, LiDAR 가림 vs 다 아는 경우(oracle)."""
import sys, pickle, csv
from multiprocessing import Pool
import avoid_sim as A

CONF_ALL = [(p, v, "lidar", "proceed") for v in (0.6, 1.0) for p in "AEC"] + \
       [(p, 0.6, "oracle", "proceed") for p in "EC"] + [(p, 0.6, "lidar", "stop") for p in "AE"]
import os
CONF = [c for c in CONF_ALL if c[0] in os.environ.get("ONLY", "AEC")]


def job(args):
    li, B, feas, (p, v, mode, fb) = args
    r = A.run(B, p, v, oracle=(mode == "oracle"), seed=li, fallback=fb)
    r.update(layout=li, mode=mode, n_box=len(B), feasible=feas)
    return r


if __name__ == "__main__":
    L, F = pickle.load(open(sys.argv[1], "rb"))
    jobs = [(li, B, F[li], c) for c in CONF for li, B in enumerate(L)]
    jobs.sort(key=lambda j: j[3][0] != "C")      # 오래 걸리는 C 먼저
    keys = ["layout", "n_box", "feasible", "planner", "vmax", "mode", "fallback", "result", "score", "n_coll", "n_line", "t", "min_clr",
            "min_line", "max_drate", "flips", "n_noplan", "n_soft", "n_keep", "plan_ms_mean", "plan_ms_max"]
    with Pool(4) as pool, open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore"); w.writeheader()
        for k, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            w.writerow(r); f.flush()
    print("done", len(jobs))
