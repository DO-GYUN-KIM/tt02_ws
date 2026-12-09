"""/lane/proc_ms 만 추가 추출 -> bagx/<bag>_proc.npy [기록 시각, ms]"""
import sys, numpy as np
from rosbags.highlevel import AnyReader
import ex_bag as E
for n in sys.argv[1].split(","):
    out = []
    with AnyReader([E.bagdir(n)]) as rd:
        cons = [c for c in rd.connections if c.topic == "/lane/proc_ms"]
        for c, t, raw in rd.messages(connections=cons):
            out.append((t * 1e-9, rd.deserialize(raw, c.msgtype).data))
    np.save(E.OUT / f"{n}_proc.npy", np.array(out)); print(n, len(out), flush=True)
