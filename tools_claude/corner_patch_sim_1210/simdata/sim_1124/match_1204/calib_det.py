"""새 검출 모델 배율 반복 맞춤: 같은 실제 위치에서 sim 지표가 실측 지표에 맞도록 (곱셈 갱신, 지표별 한 손잡이).
위치오차(중앙·95%) <- 프레임 흔들림 ar·점 잡음 res, 가짜 조각/장면 <- fp, 놓침 <- miss, 흰선점비율 <- wht.  out/detk.json"""
import json, numpy as np
import det_car as DC, mcommon as M
import sys
MODEL = sys.argv[1] if len(sys.argv) > 1 else "new"
KF = "detk3.json" if MODEL == "new3" else "detk.json"
R = json.load(open(M.HERE / "out/det_real.json", encoding="utf-8"))["zones"]
k = {}
for it in range(int(__import__('os').environ.get('NIT', '6'))):
    S = {}
    for sd in (0, 1):
        s = DC.main_sim(MODEL, seed=sd, k=k, quiet=True)
        for z in s:
            for kk, v in s[z].items():
                if v is not None: S.setdefault(z, {}).setdefault(kk, []).append(v)
    S = {z: {kk: float(np.mean(v)) for kk, v in d.items()} for z, d in S.items()}
    msg = []
    for z, zz in (("직선", "S"), ("코너", "C")):
        r, s = R[z], S[z]
        def upd(name, key, real, sim, lo=0.2, hi=5.0, pw=1.0):
            if real is None or sim is None or sim <= 1e-6 or real <= 1e-6: return
            k[f"{key}_{zz}"] = float(np.clip(k.get(f"{key}_{zz}", 1.0) * (real / sim) ** pw, lo, hi)); msg.append(f"{z}{name} {sim:.3f}/{real:.3f}")
        upd("가짜조각", "fp", r["가짜조각/장면"], s["가짜조각/장면"], lo=0.02, pw=0.8)
        if MODEL == "new3":   # 3차: 95% 는 pitch·roll 휨, 중앙은 프레임 밀림, 점 잡음 배율 1 고정
            upd("위치95", "pitch", r["위치오차_95cm"], s["위치오차_95cm"], lo=0.05, hi=6.0, pw=1.5)
            upd("위치중앙", "ar", r["위치오차_중앙cm"], s["위치오차_중앙cm"], lo=0.05, pw=1.5)
        else:
            upd("위치중앙", "res", r["위치오차_중앙cm"], s["위치오차_중앙cm"], lo=0.3, hi=1.5, pw=1.0)   # 1.5 넘으면 점이 흩어져 가짜 조각이 됨 (v1 확인)
            upd("위치95", "ar", r["위치오차_95cm"], s["위치오차_95cm"], lo=0.05, pw=1.0)
        upd("놓침", "miss", r["놓침_평균"], s["놓침_평균"], lo=0.02, pw=0.8)
        msg.append(f"{z}위치95 {s['위치오차_95cm']:.2f}/{r['위치오차_95cm']:.2f}")
    print(it, " | ".join(msg), flush=True)
    json.dump(k, open(M.HERE / "out" / KF, "w"), indent=1)
print(k)
