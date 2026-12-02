"""Jetson 계획 시간 측정(시뮬만, ROS·PWM 없음). 같은 입력에서 4가지 판 시간과 경로 일치 확인.
사용: cd tools/avoid_numba/bench && python3 jetson_bench.py
판: E 원본(python) / E numba / 방향 3개(SL3) 1코어 / SL3 4코어"""
import sys, time, pickle, json, os
import numpy as np, numba
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid_sim as A, planE_nb as N, planSL2 as SL2
L, F = pickle.load(open('L200.pkl', 'rb'))
LAY = L[:15] + [[(0.8, 0.52), (0.8, 0), (0.8 + g, 0), (0.8 + g, -0.52)] for g in (1.4, 1.6, 1.8)]
orig = A.plan_E
T = {k: [] for k in ('E_py', 'E_nb', 'SL3_1', 'SL3_4')}; DIFF = []; EX = 0
def tm(k, f, *a, **kw):
    t = time.perf_counter(); r = f(*a, **kw); T[k].append((time.perf_counter() - t) * 1e3); return r
def wrap(*a, **k):
    global EX
    r1 = tm('E_py', orig, *a, **k); r2 = tm('E_nb', N.plan_Enb, *a, **k)
    if (r1 is None) != (r2 is None): EX += 1
    elif r1 is not None: DIFF.append(float(np.abs(r1[1] - r2[1]).max()) if len(r1[1]) == len(r2[1]) else 9.0)
    numba.set_num_threads(1); tm('SL3_1', SL2.plan_SL2, *a, **k)
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS)); tm('SL3_4', SL2.plan_SL2, *a, **k)
    return r1
A.plan_E = wrap
for i, B in enumerate(LAY):
    A.run(B, 'E', 0.6, seed=i)
out = {'calls': len(T['E_py']), 'E_exist_mismatch': EX, 'E_max_path_diff_m': max(DIFF) if DIFF else None,
       'first_call_ms': {k: round(v[0], 1) for k, v in T.items()}}
for k, v in T.items():
    v = np.array(v[1:])
    out[k] = dict(mean=round(v.mean(), 2), median=round(float(np.median(v)), 2), p95=round(float(np.percentile(v, 95)), 1), max=round(v.max(), 1))
print(json.dumps(out, ensure_ascii=False, indent=1))
