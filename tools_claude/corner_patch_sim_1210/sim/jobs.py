import json
C = {
 "P0": {}, "P1": {"xmax": 1.1}, "P2": {"xmax": 1.1, "jit": 0.3, "far": 0.15},
 "P1geo": {"xmax": 1.1, "geo": 1}, "P1bl": {"xmax": 1.1, "bl": 0.04, "bias": 0.02}, "P1v50": {"xmax": 1.1, "v_set": 0.5},
}
SEG = {"A": {"s0": 0.3, "s1": 13.3}, "B": {"s0": 19.9, "s1": 29.6}}
for v in ("pre", "post"):
    for cn, c in C.items():
        for sg, sc in SEG.items():
            for seed in range(1, 9):
                cc = {**c, **sc}
                print(f"/tmp/ev/ver/{v}\t{json.dumps(cc)}\t{seed}\to/r_{v}_{cn}_{sg}_{seed}.pkl")
