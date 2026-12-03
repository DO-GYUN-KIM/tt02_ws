"""시뮬레이션 일괄 실행 -> out/matrix_*.csv  (결과는 [시뮬레이션] 상대 비교값)
  main  : 제어기 5종 x 속도 5단계 x 검출 흉내 2종 x 반복 4회, 경로 B
  delay : 지연(영상·조향) 크게 했을 때, 0.8 m/s
  bev   : BEV 배율 0.88 (11-24 bag에서 폭이 12% 짧게 보였던 상태 그대로)
"""
import sys, itertools, csv, time, os
from multiprocessing import Pool
import world
from world import CarParams

CTRLS = {"S": {}, "PP0": {}, "PP1": {}, "PP2f": {}, "PP2": {}}


def job(args):
    tag, route, ctrl, v, det, seed, car_kw, det_kw = args
    car = CarParams(**car_kw) if car_kw else None
    try:
        r = world.run(route, ctrl, v, det, seed, car=car, det_over=det_kw)
        s = r["summary"]
    except Exception as e:  # noqa
        s = dict(status=f"오류 {e}", done=False)
    return dict(set=tag, route=route, ctrl=ctrl, v_set=v, det=det, seed=seed,
                car=str(car_kw or ""), detx=str(det_kw or ""), **s)


def jobs(which):
    J = []
    if which in ("main", "all"):
        for c, v, d, s in itertools.product(CTRLS, [0.4, 0.6, 0.8, 1.0, 1.2], ["A_고전", "B_분할"], range(4)):
            J.append(("main", "B", c, v, d, s, None, None))
    if which in ("route", "all"):
        for c, v, s in itertools.product(["S", "PP1", "PP2"], [0.6, 1.0], range(3)):
            J.append(("routeA", "A", c, v, "A_고전", s, None, None))
    if which in ("delay", "all"):
        for c, (tc, ta), s in itertools.product(["S", "PP0", "PP1", "PP2"], [(0.10, 0.05), (0.20, 0.05), (0.40, 0.05), (0.10, 0.15), (0.20, 0.15)], range(3)):
            J.append(("delay", "B", c, 0.8, "A_고전", s, dict(tau_act=ta), dict(tau_cam=tc)))
    if which in ("bev", "all"):
        for c, v, s in itertools.product(["S", "PP1", "PP2"], [0.6, 1.0], range(3)):
            J.append(("bev088", "B", c, v, "A_고전", s, None, dict(bev_scale=0.88)))
    return J


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    J = jobs(which)
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as pool:
        rows = pool.map(job, J, chunksize=1)
    out = world.W / "out" / f"matrix_{which}.csv"
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), "runs", round(time.time() - t0), "s ->", out)
