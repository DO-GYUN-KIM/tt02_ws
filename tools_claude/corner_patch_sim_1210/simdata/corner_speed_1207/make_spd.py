"""12-07 코너 한계 속도: stanley_1207 의 msim26_st_1207.py(오늘 song3 코드, 원본 안 고침)를 복사해 msim_spd_1207.py 를 만든다.
바꾸는 것: sim 차 속도
  SPD=const : 속도 SPDV 고정 (노드도 그 속도를 엔코더 값으로 받음)
  SPD=law   : 노드가 낸 속도 명령(오늘 차 곡률 감속 그대로) -> lane_to_drive 상한 VCAP(0.8) -> 1차 지연 0.3 s 로 실제 속도
코너 구간 평균 속도 vcor, 최대 속도 vmax 를 결과에 추가."""
import pathlib
S26 = pathlib.Path(__file__).resolve().parent.parent / "sim_1124/match_1204/sim26_1205"
src = (S26 / "msim26_st_1207.py").read_text(encoding="utf-8")
def rep(a, b):
    global src
    assert src.count(a) == 1, (a, src.count(a)); src = src.replace(a, b)
rep('''LEAD, TAIL = float(os.environ.get("LEAD", 2.0)), 5.0''',
    '''LEAD, TAIL = float(os.environ.get("LEAD", 2.0)), 5.0
SPDV = float(os.environ.get("SPDV", 0.4)); VCAP = float(os.environ.get("VCAP", 0.8)); VTAU = 0.3''')
rep('''            ab_ = 0.0; bias_, bl_ = drp.get''', '''            vs = SPDV; vcmd = SPDV
            ab_ = 0.0; bias_, bl_ = drp.get''')
rep('''                    vm = dbg[j, 8] if dbg.shape[1] > 8 else 0.3''', '''                    vm = vs if SPD in ("const", "law") else (dbg[j, 8] if dbg.shape[1] > 8 else 0.3)''')
rep('''                        dc, _, _ = CN.step(nd, Pp, st[j, 0], vm); ac = float(np.clip(dc, -0.328, 0.311))''',
    '''                        dc, vc_, _ = CN.step(nd, Pp, st[j, 0], vm); vcmd = min(float(vc_), VCAP); ac = float(np.clip(dc, -0.328, 0.311))''')
rep('''                v = float(np.interp(t, te, ve)) if SPD == "enc" else float(np.interp(t, po["t"], po["v"]))''',
    '''                if SPD == "const": v = SPDV
                elif SPD == "law": vs += (vcmd - vs) * min(1.0, DTs / VTAU); v = vs
                else: v = float(np.interp(t, te, ve)) if SPD == "enc" else float(np.interp(t, po["t"], po["v"]))''')
rep('''                if int(round(t / DTs)) % 20 == 0: path.append((t, x, y, h))''', '''                if int(round(t / DTs)) % 20 == 0: path.append((t, x, y, h, v))''')
rep('''**drp, **wob,''', '''**drp, **wob, **vcor(tr, path, P["s0"], P["s1"]), spd=SPD, spdv=SPDV,''')
VC = '''def vcor(tr, path, a, b):
    ii, _, _ = tr.nearest(path[:, 1], path[:, 2]); s = tr.s[ii]; q = (s >= a) & (s <= b)
    if q.sum() < 2: return dict(vcor=np.nan, vmax=np.nan)
    return dict(vcor=float(path[q, 4].mean()), vmax=float(path[q, 4].max()))


'''
rep('''def run():''', VC + '''def run():''')
(S26 / "msim_spd_1207.py").write_text(src, encoding="utf-8"); print("ok", len(src))
