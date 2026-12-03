import pickle, time, sys, numpy as np, avoid_sim as A
from planE_nb import plan_Enb as plan_E2
L, F = pickle.load(open('/tmp/claude-0/L200.pkl', 'rb'))
LAY = [B for B in L if len(B) in (5, 6)][:int(sys.argv[1])] + [A.bag_layout('hi_2'), A.bag_layout('hi_3')]
orig = A.plan_E; T1, T2, DIFF, EXIST = [], [], [], 0
def wrap(*a, **k):
    global EXIST
    t = time.perf_counter(); r1 = orig(*a, **k); T1.append(time.perf_counter() - t)
    t = time.perf_counter(); r2 = plan_E2(*a, **k); T2.append(time.perf_counter() - t)
    if (r1 is None) != (r2 is None): EXIST += 1
    elif r1 is not None:
        n = min(len(r1[1]), len(r2[1])); DIFF.append(np.abs(r1[1][:n] - r2[1][:n]).max() if len(r1[1]) == len(r2[1]) else 9)
    return r1
A.plan_E = wrap
for i, B in enumerate(LAY):
    A.DIAG.clear(); A.run(B, 'E', 0.6, seed=i)
T1, T2, DIFF = np.array(T1) * 1e3, np.array(T2) * 1e3, np.array(DIFF)
print('calls', len(T1), 'exist-mismatch', EXIST, 'path differs (>1e-9 m)', int((DIFF > 1e-9).sum()), 'max diff', DIFF.max())
print('numba top5', np.sort(T2)[-5:].round(1), 'first call', T2[0].round(1))
for nm, T in (('원본', T1), ('numba', T2)):
    print(nm, 'median %.1f p95 %.1f max %.1f ms' % (np.median(T), np.percentile(T, 95), T.max()))
