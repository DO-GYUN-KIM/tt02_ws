"""무작위 배치 N개(걸러내지 않음) + 각 배치가 이 차로 '충돌 없이' 지나갈 수 있는지 표시. python gen_layouts.py N seed out.pkl"""
import sys, pickle, json
import numpy as np
from multiprocessing import Pool
import avoid_sim as A

if __name__ == "__main__":
    N, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = np.random.default_rng(seed); L = [A.random_layout(rng) for _ in range(N)]
    with Pool(4) as p:
        F = p.map(A.feasible, L)
    pickle.dump((L, F), open(out, "wb"))
    stat = {n: [int(sum(f for B, f in zip(L, F) if len(B) == n)), int(sum(1 for B in L if len(B) == n))] for n in (5, 6, 7)}
    json.dump(stat, open(out + ".json", "w")); print(stat)
