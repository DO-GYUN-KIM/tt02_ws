"""코너 한계 속도 실행기. python run_spd.py SET [동시 수]   SET: test / main / lat08
 main : lat_offset 0 (17:23 이후 오늘 설정). 고정 속도 0.4~1.0 + 오늘 속도 규칙 3가지(기본·1.5배·2배)
 lat08: lat_offset -0.08 (17:23 이전) 같은 목록
 조건: ideal(도면 선 완벽) / dr(실제 녹화 보임 + 12-07 서보 측정 범위 흔들기). 녹화 10개 x seed 5. 코너 구간만."""
import os, sys, json, subprocess, pathlib, time
from concurrent.futures import ThreadPoolExecutor
T = pathlib.Path(__file__).resolve().parent
S26 = T.parent / "sim_1124/match_1204/sim26_1205"
PY = sys.executable
BAGS = ["lane_run_1203_135108_area", "lane_run_1203_135732", "lane_run_1203_184353", "lane_run_1203_184500", "lane_run_1203_185021",
        "lane_run_1203_193549", "lane_run_1203_193800", "lane_run_1204_154819", "lane_run_1204_163341", "lane_run_1204_164103"]
F15 = {"v_set": 0.6, "v_min": 0.525, "v_steer": 0.675, "a_lat_max": 0.675}
F20 = {"v_set": 0.8, "v_min": 0.7, "v_steer": 0.9, "a_lat_max": 1.2}
def variants(lo):
    V = {}
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        V[f"c{int(v*100):03d}"] = (dict(v_set=v, v_min=v, v_steer=v, a_lat_max=100.0, lat_offset=lo), dict(SPD="const", SPDV=str(v)))
    V["law_s3"] = (dict(lat_offset=lo), dict(SPD="law", SPDV="0.4"))
    V["law_f15"] = (dict(F15, lat_offset=lo), dict(SPD="law", SPDV="0.6"))
    V["law_f20"] = (dict(F20, lat_offset=lo), dict(SPD="law", SPDV="0.8"))
    return V
BASE = dict(PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="", CARFIT="../sim27_1205/fit27.json", POSECAM="1", LIBALL="1", NODE="car", WIN="corner")

def job(a):
    st, var, ovr, ex, bag, det, extra, seeds = a
    o = T / "out" / st / var; o.mkdir(parents=True, exist_ok=True)
    if (o / f"{bag}_{det}_corner.pkl").exists(): return 0
    env = dict(os.environ); env.update(BASE); env.update(extra); env.update(ex); env.update(OUTDIR=str(o), OVR=json.dumps(ovr), CQ="{}", TAG="_" + var)
    for k in ("DR", "DR2", "DR2_BIAS0", "ONLYC"):
        if k not in extra: env.pop(k, None)
    with open(o / f"{bag}_{det}.log", "w", encoding="utf-8") as lg:
        return subprocess.call([PY, "-X", "utf8", "msim_spd_1207.py", bag, det, seeds], cwd=str(S26), env=env, stdout=lg, stderr=subprocess.STDOUT)

if __name__ == "__main__":
    st = sys.argv[1]; npar = int(sys.argv[2]) if len(sys.argv) > 2 else 14
    subprocess.check_call([PY, "-X", "utf8", str(T / "make_spd.py")])
    seeds = "1,2,3,4,5"; lo = -0.08 if st == "lat08" else 0.0; V = variants(lo)
    DRX = {"DR": "1", "DR2": "1", "DR2_BIAS0": "1"}
    if st == "idr2":   # 도면 선 + 오늘 측정 서보 흔들기 (인식 영향 뺌)
        jobs = [(st, k, V[k][0], V[k][1], b, "ideal", DRX, seeds) for k in ("c040", "c050", "c060", "c070", "c080", "law_s3", "law_f15", "law_f20") for b in BAGS]
    elif st == "nolag":   # 진단: 조향 지연 0 (도면 선)
        NL = {"CARFIT": "", "SDLY": "0", "STAU": "0.005"}
        jobs = [(st, k, V[k][0], V[k][1], b, "ideal", NL, seeds) for k in ("c040", "c060", "c080") for b in BAGS]
    elif st == "diag":   # 원인 나누기 (도면 선, lat 0, TRACE): 목표점 거리 고정 / 노드 지연 보정 0.15 / 둘 다
        TR = {"TRACE": "1"}; jobs = []
        for v in (0.4, 0.6, 0.8):
            base = V[f"c{int(v*100):03d}"]
            for nm, add in (("base", {}), ("ldfix", {"kv": 0.0, "Ld0": 0.52}), ("tau15", {"tau_act": 0.15}), ("both", {"kv": 0.0, "Ld0": 0.52, "tau_act": 0.15})):
                jobs += [(st, f"{nm}_{int(v*100):03d}", dict(base[0], **add), base[1], b, "ideal", TR, seeds) for b in BAGS]
    elif st == "combo":   # 목표점 거리 고정 + lat_offset -0.08 (도면 선)
        jobs = []
        for v in (0.5, 0.6, 0.7, 0.8):
            base = V[f"c{int(v*100):03d}"]
            jobs += [(st, f"ldfix_lat08_{int(v*100):03d}", dict(base[0], kv=0.0, Ld0=0.52, lat_offset=-0.08), base[1], b, "ideal", {}, seeds) for b in BAGS]
            jobs += [(st, f"ldfix_lat08_{int(v*100):03d}", dict(base[0], kv=0.0, Ld0=0.52, lat_offset=-0.08), base[1], b, "lib", DRX, seeds) for b in BAGS]
    elif st == "psweep":   # 12-08 파라미터 하나씩 (도면 선, 기준 lat -0.08, 0.6/0.8 m/s, seed 1~3)
        PV = {"base": {}, "sg10": {"steer_gain": 1.0}, "sg14": {"steer_gain": 1.4}, "sg16": {"steer_gain": 1.6},
              "ld030": {"Ld0": 0.30}, "ld050": {"Ld0": 0.50}, "ldmin035": {"Ld_min": 0.35, "Ld0": 0.30}, "kv0": {"kv": 0.0, "Ld0": 0.52},
              "ff0": {"ff_gain": 0.0}, "ff10": {"ff_gain": 1.0}, "ff15": {"ff_gain": 1.5}, "dsf03": {"ds_far": 0.3}, "dsf08": {"ds_far": 0.8},
              "tact10": {"tau_act": 0.10}, "tcam05": {"tau_cam": 0.05}, "tcam15": {"tau_cam": 0.15}, "lpf0": {"lpf_tau": 0.0}, "lpf12": {"lpf_tau": 0.12},
              "dmax18": {"dmax": 0.18, "lat_total_max": 0.18}, "dmax25": {"dmax": 0.25, "lat_total_max": 0.25}, "ltm18": {"lat_total_max": 0.18},
              "kref05": {"k_ref": 0.5}, "kref15": {"k_ref": 1.5}, "lat04": {"lat_offset": -0.04}, "lat12": {"lat_offset": -0.12}, "center": {"corner_mode": "center"}}
        jobs = []
        for v in (0.6, 0.8):
            V8 = variants(-0.08); base = V8[f"c{int(v*100):03d}"]
            for nm, add in PV.items():
                jobs += [(st, f"{nm}_{int(v*100):03d}", dict(base[0], **add), base[1], b, "ideal", {}, "1,2,3") for b in BAGS]
    elif st == "straight":   # 12-08 직선 구간 여유: lat 0 vs -0.08 (0.4/0.6 m/s, 도면 선 + 실제 보임)
        jobs = []
        for lo, nm in ((0.0, "lat0"), (-0.08, "lat08")):
            Vx = variants(lo)
            for v in (0.4, 0.6):
                base = Vx[f"c{int(v*100):03d}"]
                jobs += [(st, f"{nm}_{int(v*100):03d}", base[0], base[1], b, "ideal", {"WIN": "straight"}, "1,2,3,4,5") for b in BAGS]
                jobs += [(st, f"{nm}_{int(v*100):03d}", base[0], base[1], b, "lib", dict(DRX, WIN="straight"), "1,2,3,4,5") for b in BAGS]
    elif st == "ps2":   # 12-08 1차에서 좋아 보인 것 다시 확인 (다른 seed 4~10)
        PV = {"base": {}, "ff0": {"ff_gain": 0.0}, "kref05": {"k_ref": 0.5}, "lat12": {"lat_offset": -0.12}}
        jobs = []
        for v in (0.6, 0.8):
            V8 = variants(-0.08); base = V8[f"c{int(v*100):03d}"]
            for nm, add in PV.items():
                jobs += [(st, f"{nm}_{int(v*100):03d}", dict(base[0], **add), base[1], b, "ideal", {}, "4,5,6,7,8,9,10") for b in BAGS]
    elif st == "slow":   # 12-08 직선 빠르게 + 코너 앞 감속 (오늘 코드 곡률 감속 그대로, lat -0.08)
        PV = {"v80_m40": dict(v_set=0.8, v_min=0.4, v_steer=0.4, a_lat_max=0.2), "v80_m50": dict(v_set=0.8, v_min=0.5, v_steer=0.5, a_lat_max=0.3),
              "v70_m45": dict(v_set=0.7, v_min=0.45, v_steer=0.45, a_lat_max=0.25), "v80_m40_dec2": dict(v_set=0.8, v_min=0.4, v_steer=0.4, a_lat_max=0.2, decel=2.0)}
        jobs = []
        for nm, add in PV.items():
            ov = dict(add, lat_offset=-0.08); ex = dict(SPD="law", SPDV=str(add["v_set"]))
            jobs += [(st, nm, ov, ex, b, "ideal", {}, seeds) for b in BAGS] + [(st, nm, ov, ex, b, "lib", DRX, seeds) for b in BAGS]
    elif st == "test":
        jobs = [("test", k, V[k][0], V[k][1], "lane_run_1204_163341", "ideal", {}, "1") for k in ("c040", "c100", "law_f20")]
    else:
        jobs = [(st, k, V[k][0], V[k][1], b, det, ext, seeds) for det, ext in (("ideal", {}), ("lib", DRX)) for k in V for b in BAGS]
    t0 = time.time()
    with ThreadPoolExecutor(npar) as ex:
        rc = list(ex.map(job, jobs))
    msg = f"done {st} {len(jobs)} fail {sum(1 for r in rc if r)} sec {round(time.time() - t0)}"; print(msg)
    (T / f"done_{st}.flag").write_text(msg)
