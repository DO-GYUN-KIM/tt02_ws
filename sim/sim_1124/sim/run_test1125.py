"""11-25 실차 1차 시험(tt02_ws_song claude/project-thread-mr1g7c, lane_test.yaml) 조건을 시뮬로 미리 돌려 봄 [시뮬레이션].
- 구간: 출발 -> TR 코너 -> 오른쪽 직선(지그재그) -> BR 코너 -> 갈림 시작 전 (x 8.8 m)
- 제어: PP2f (lane_test.yaml controller), 차선 검출 = 고전(A) 흉내
- 스로틀 µs 고정 -> 속도 고정 (선 놓치면 0). 속도-µs 관계 모름 -> 0.3~0.8 m/s 여러 값
- 엔코더 켬/끔 (끄면 노드 속도=0 -> 앞보기 0.45 m 고정, 지연 보상 없음)
- lane_to_drive 20 Hz 재전송 -> 조향 지연 +0~50 ms (평균 +25 ms로 둠), drive 조향 표 ±0.33 rad
- 카메라 자세 오차: 실제 pitch가 20.7°와 ±1.5° 다를 때 (11-24 검증에서 BEV pitch 1.5° 차 [기록])
"""
import itertools, csv, os, time
from multiprocessing import Pool
import numpy as np
import world
from world import CarParams, CamParams

TR = world.Track("B")
i_stop = int(np.argmax((TR.xy[:, 0] < 8.8) & (TR.xy[:, 1] < 1.5)))
S_STOP = float(TR.s[i_stop])


def job(a):
    v, enc_off, pitch_true, seed = a
    car = CarParams(tau_act=0.075)                       # 실제: 조향 지연 0.05 [가정] + 20 Hz 재전송 평균 0.025
    cam_true = CamParams(pitch_deg=pitch_true)
    r = world.run("B", "PP2f", 0.6, "A_고전", seed, car=car, cam=cam_true, cam_assumed=CamParams() if pitch_true != 20.7 else None,
                  ctrl_kw=dict(tau_act=0.05, tau_cam=0.10), s_stop=S_STOP, enc_off=enc_off, const_speed=v, steer_clip=0.33)
    S = r["summary"]
    # 실패 위치 구분
    where = "끝까지" if S["done"] else ("TR 코너 전후" if S["prog_m"] < 9.5 else ("오른쪽 직선" if S["prog_m"] < 11.8 else "BR 코너 전후"))
    return dict(v=v, encoder=("끔" if enc_off else "켬"), pitch_true=pitch_true, seed=seed, where=where, **S)


if __name__ == "__main__":
    J = list(itertools.product([0.3, 0.45, 0.6, 0.8], [False, True], [20.7, 19.2, 22.2], range(5)))
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as p:
        rows = p.map(job, J, chunksize=1)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    out = world.W / "out" / "test1125.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("S_STOP", round(S_STOP, 2), len(rows), round(time.time() - t0), out)
