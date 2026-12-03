"""추가 실험 [시뮬레이션]
  cam : 카메라 각도·높이를 바꾸면 코너 인식이 나아지는가 (내일 재장착 참고)
  map : 인식을 완벽(지도 경로)으로 두고 제어기만 비교 -> 제어 법칙 자체 차이
"""
import itertools, csv, os, sys, time
from multiprocessing import Pool
import world
from world import CamParams

def job(a):
    tag, ctrl, v, seed, cam_kw, mapall = a
    world.MAP_ALL = mapall
    r = world.run("B", ctrl, v, "B_분할", seed, cam=CamParams(**cam_kw) if cam_kw else None)
    return dict(set=tag, ctrl=ctrl, v_set=v, seed=seed, cam=str(cam_kw or ""), **r["summary"])

if __name__ == "__main__":
    J = []
    for cam, c, s in itertools.product([dict(), dict(pitch_deg=30.0, row_cut_frac=0.0), dict(pitch_deg=35.0, row_cut_frac=0.0), dict(pitch_deg=30.0, h=0.30, row_cut_frac=0.0), dict(pitch_deg=20.7, bev_ymax=0.9, fx=280.0)],
                                       ["S", "PP1", "PP2f"], range(4)):
        J.append(("cam", c, 0.6, s, cam, False))
    for c, v, s in itertools.product(["S", "PP0", "PP1", "PP2f", "PP2"], [0.6, 1.0, 1.4], range(2)):
        J.append(("map", c, v, s, None, True))
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as p:
        rows = p.map(job, J, chunksize=1)
    out = world.W / "out" / "matrix_extra.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(len(rows), round(time.time() - t0), out)
