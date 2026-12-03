"""장애물·콘 시뮬 일괄 [시뮬레이션]: 배치 4종 x 속도 3 x 피하기/콘모드 켬·끔 x 반복 3, 경로 C, 제어 PP2f, 검출 B_분할."""
import itertools, csv, os, time
from multiprocessing import Pool
import world
from obstacles_sim import load_layout


def job(a):
    lay, v, on, seed, size = a
    r = world.run("C", "PP2f", v, "B_분할", seed, obs=load_layout(lay, box_size=(size, size), cones=True), avoid=on, cone_mode=on)
    return dict(layout=lay, v_set=v, avoid_cone=on, seed=seed, box=size, **r["summary"])


if __name__ == "__main__":
    J = [(l, v, on, s, 0.30) for l, v, on, s in itertools.product(["hi_2", "hi_3", "lo_3", "none"], [0.4, 0.6, 0.8], [True, False], range(3))]
    J += [(l, 0.6, True, s, sz) for l, s, sz in itertools.product(["hi_2", "hi_3"], range(3), [0.25, 0.40])]
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as p:
        rows = p.map(job, J, chunksize=1)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    out = world.W / "out" / "matrix_obs.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(rows), round(time.time() - t0), out)
