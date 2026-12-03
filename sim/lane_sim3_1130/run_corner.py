"""3단계: 코너 도는 방법 A~D 시뮬 비교 (2026-11-30). 결과는 모두 [시뮬] 상대 비교값.

  A 예측만      : PP1 = 뒷축 pure pursuit + 지연 예측 + 조향 저역통과. 차선 가운데. 감속 없음
  B 통로(안쪽)  : PP2(미리 꺾기 + 곡률 감속) + 코너에서 안쪽으로 붙는 길
  C 미리 꺾기   : PP2 + 차선 가운데 (11-25 실차 구성과 같은 계열)
  D 아웃-인-아웃: PP2 + 입구 바깥 -> 정점 안쪽 길
공통: 추적기 = 2단계에서 고른 "나(가볍게)" (lane_eval_1130/code/trackers.py make_multihyp_fast), 검출 = 고전(A) 흉내.
점수: 11-30 공식 평가표 기준 -> 이탈 1회 -3점, 완주 못 하면 실패, 시간.
시야: 코너(|곡률| >= 0.4)에서 안쪽 선 점이 화면에 vis_min 개 이상 보이는 영상 비율.

실행 (학교컴): python run_corner.py  -> sim_1124/out/corner_1130.csv, corner_1130.md
"""
import sys, os, csv, math, time, itertools, pathlib
from multiprocessing import Pool
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
CFG = yaml.safe_load(open(HERE / "sim3.yaml", encoding="utf-8"))
SIM = pathlib.Path(CFG["sim_dir"])
sys.path.insert(0, str(SIM / "sim")); sys.path.insert(0, str(HERE.parent / "code")); sys.path.insert(0, str(HERE))
import world                      # noqa: E402
import lane_core as SLC           # noqa: E402  시뮬의 lane_core
import trackers                   # noqa: E402
import corner_opts                # noqa: E402

OPTS = {
    "A_예측만": dict(ctrl="PP1", path="center"),
    "B_통로안쪽": dict(ctrl="PP2", path="inside"),
    "C_미리꺾기": dict(ctrl="PP2", path="center"),
    "D_아웃인아웃": dict(ctrl="PP2", path="oio"),
    "E_최소곡률": dict(ctrl="PP2", path="mincurv"),
}
_BaseFollower = world.LaneFollower


def follower_factory(path, use_new_tracker):
    class F(_BaseFollower):
        def __init__(self, ctrl, lp, tau_act=0.05):
            super().__init__(ctrl, lp, tau_act=tau_act)
            if use_new_tracker:
                c = dict(trackers=CFG["trackers"], estimator=CFG["estimator"])
                self.est = trackers.make_multihyp_fast(SLC, c)
            if path != "center":
                self.modifier = lambda lp_, t_: (corner_opts.offset_path(SLC, lp_, path, CFG["corner"]), None)
    return F


def visibility(res):
    """제어 시점마다 코너 안쪽 가상 선 점이 화면에 몇 개 보였나"""
    tr, cam = res["track"], res["cam"]
    camr = world.Camera(cam, world.DetParams(), np.random.default_rng(0))
    n = len(tr.xy); L = tr.virt[:n]; R = tr.virt[n:]
    tot = ok = 0; i0 = 0
    for r in res["rows"]:
        x, y, th = r["x"], r["y"], r["th"]
        i0, _ = tr.project(np.array([x, y]), i0)
        k = tr.k[i0]
        if abs(k) < CFG["corner_kappa"]:
            continue
        inner = L if k > 0 else R
        near = (np.abs(inner[:, 0] - x) < 2.2) & (np.abs(inner[:, 1] - y) < 2.2)
        P = inner[near] - [x, y]
        cs, sn = math.cos(th), math.sin(th)
        Xr = P[:, 0] * cs + P[:, 1] * sn; Yr = -P[:, 0] * sn + P[:, 1] * cs
        vis = camr.visible(Xr - cam.x_cam, Yr).sum()
        tot += 1; ok += int(vis >= CFG["vis_min"])
    return ok / tot if tot else float("nan")


def job(a):
    opt, v, seed, newtr = a[:4]
    det = a[4] if len(a) > 4 else CFG.get("det", "A_고전")
    noise = a[5] if len(a) > 5 else "full"
    hint = a[6] if len(a) > 6 else True
    o = OPTS[opt]
    world.LaneFollower = follower_factory(o["path"], newtr)
    r = world.run("B", o["ctrl"], v, det, seed, log=True, s_stop=CFG.get("s_stop"),
                  det_over=CFG["noise_levels"][noise], prefer_zones=(CFG["prefer_zones"] if hint else None))
    S = r["summary"]
    vis = visibility(r)
    score = (-3 * S["dep_events"]) if S["done"] else None
    return dict(option=opt, det=det, noise=noise, hint=hint, v_set=v, seed=seed, tracker=("나" if newtr else "기존"), status=S["status"],
                done=S["done"], dep_events=S["dep_events"], score_lane=score, time_s=S["time_s"],
                prog_m=S["prog_m"], v_mean=S["v_mean"], margin_min_cm=S["margin_min_cm"],
                e_rms_straight_cm=S["e_rms_straight_cm"], sat_pct=S["sat_pct"], inner_visible=round(vis, 3))


def table(rows):
    lines = ["| 방법 | 목표 속도 | 인식 잡음 | 완주 | 이탈 횟수 평균 (최대) | 차선 점수 평균 | 시간 s 평균 | 평균 속도 | 선까지 최소 여유 cm | 코너 안쪽 선 보임 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r["option"], r["v_set"], r["noise"]) for r in rows})
    for k in keys:
        rs = [r for r in rows if (r["option"], r["v_set"], r["noise"]) == k]
        done = [r for r in rs if r["done"]]
        dep = [r["dep_events"] for r in rs]
        sc = [r["score_lane"] for r in done]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(done)}/{len(rs)} | {np.mean(dep):.1f} ({max(dep)}) | "
                     f"{(np.mean(sc) if sc else float('nan')):.1f} | {np.mean([r['time_s'] for r in done]) if done else float('nan'):.1f} | "
                     f"{np.mean([r['v_mean'] for r in rs]):.2f} | {np.median([r['margin_min_cm'] for r in rs]):.1f} | "
                     f"{np.nanmean([r['inner_visible'] for r in rs]):.0%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    J = []
    for noise, nseed in CFG["noise_seeds"].items():
        J += [(o, v, sd, True, "A_고전", noise, True) for o in OPTS for v in CFG["speeds"] for sd in range(nseed)]
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 2)) as p:
        rows = p.map(job, J, chunksize=1)
    out = SIM / "out" / "corner_1130.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = "# 코너 도는 방법 비교 [시뮬] (자동 생성 run_corner.py)\n\n" + table(rows) + "\n"
    (SIM / "out" / "corner_1130.md").write_text(md, encoding="utf-8")
    print(md); print("rows", len(rows), "sec", round(time.time() - t0))
