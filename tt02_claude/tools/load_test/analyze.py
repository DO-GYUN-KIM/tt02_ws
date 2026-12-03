# run_load_test.sh 결과 요약. 사용: python3 analyze.py <출력폴더>
import sys, re, csv, collections, datetime, numpy as np
O = sys.argv[1]
ph = {}
for l in open(f'{O}/phases.txt'):
    t, k = l.split(); ph[k] = float(t)
win = {'A': (ph['A_idle'] + 10, ph['B_start']), 'B': (ph['B_steady'], ph['C_start']), 'C': (ph['C_steady'], ph['END'])}
def inw(t, w): return win[w][0] <= t < win[w][1]
# tegrastats
T = []
for l in open(f'{O}/tegrastats.txt'):
    ts = datetime.datetime.strptime(l[:19], '%m-%d-%Y %H:%M:%S').timestamp()
    ram = re.search(r'RAM (\d+)/(\d+)MB', l); cpu = re.search(r'CPU \[([^\]]+)\]', l).group(1).split(',')
    cs = [float(c.split('%')[0]) if '%' in c else 0.0 for c in cpu]; fq = [float(c.split('@')[1]) for c in cpu if '@' in c]
    g = re.search(r'GR3D_FREQ (\d+)%(?:@\[?(\d+))?', l); p = re.search(r'VDD_IN (\d+)mW', l); tj = re.search(r'tj@([\d.]+)C', l)
    T.append(dict(t=ts, ram=float(ram.group(1)), cpu=np.mean(cs), cmax=max(cs), fq=np.mean(fq) if fq else 0, gpu=float(g.group(1)),
                  gf=float(g.group(2)) if g.group(2) else np.nan, pw=float(p.group(1)), tj=float(tj.group(1))))
print('## 전체 (tegrastats, 1초 간격)\n')
print('| 단계 | 초 | CPU 평균 %(6코어 평균) | CPU p95 % | 가장 바쁜 코어 p95 % | CPU MHz 평균 | GPU 평균 % | GPU p95 % | RAM 평균 MB | RAM 최대 MB | 전력 평균 W | 최고 온도 C |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
S = {}
for w in 'ABC':
    r = [x for x in T if inw(x['t'], w)]
    if not r: continue
    a = lambda k: np.array([x[k] for x in r])
    S[w] = dict(ram=a('ram').mean())
    print(f"| {w} | {len(r)} | {a('cpu').mean():.0f} | {np.percentile(a('cpu'),95):.0f} | {np.percentile(a('cmax'),95):.0f} | {a('fq').mean():.0f} | {a('gpu').mean():.0f} | {np.percentile(a('gpu'),95):.0f} | {a('ram').mean():.0f} | {a('ram').max():.0f} | {a('pw').mean()/1000:.1f} | {a('tj').max():.0f} |")
# 프로세스별
P = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(f'{O}/proc.csv')):
    t = float(r['t'])
    for w in 'ABC':
        if inw(t, w): P[w][(r['label'], r['pid'])].append((float(r['cpu']), float(r['rss_mb'])))
RACE = re.compile(r'camera_proxy|cam_proxy|lane_points|lane_follow|lane_to_drive|^drive$|cmd_mux|enc_proxy|icp|ekf|mission_path|mission_proxy|trt_node|lane_seg|sign_det|probe|ros2 bag|ros2 launch|_ros2_daemon|static_transform')
def agg(w):
    d = collections.defaultdict(lambda: [0.0, 0.0])
    n = (win[w][1] - win[w][0])
    for (lab, pid), v in P[w].items():
        c = sum(x[0] for x in v) / n; m = max(x[1] for x in v)
        d[lab][0] += c; d[lab][1] += m
    return d
for w in 'BC':
    if w not in P: continue
    d = agg(w); race = {k: v for k, v in d.items() if RACE.search(k)}; other = {k: v for k, v in d.items() if not RACE.search(k)}
    print(f'\n## 단계 {w}: 프로세스별 (CPU % = 1코어 100 기준, 전체 6코어 = 600)\n')
    print('| 프로세스 | CPU % | 메모리 MB |'); print('|---|---|---|')
    for k, v in sorted(race.items(), key=lambda x: -x[1][0]):
        if v[0] >= 0.3 or v[1] >= 30: print(f'| {k} | {v[0]:.1f} | {v[1]:.0f} |')
    rc = sum(v[0] for v in race.values()); rm = sum(v[1] for v in race.values())
    oc = sum(v[0] for v in other.values()); om = sum(v[1] for v in other.values())
    print(f'| **대회 노드 합계** | **{rc:.0f}** | **{rm:.0f}** |')
    print(f'| 그 밖(화면, Claude 앱 등) 합계 | {oc:.0f} | {om:.0f} |')
    top = sorted(other.items(), key=lambda x: -x[1][0])[:6]
    print('\n그 밖 상위: ' + ', '.join(f'{k} {v[0]:.0f}%/{v[1]:.0f}MB' for k, v in top))
# 지연
D = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(f'{O}/probe.csv')):
    t = float(r['t'])
    for w in 'BC':
        if inw(t, w): D[w][r['key']].append(float(r['ms']))
print('\n## 처리 시간·지연 (ms): 중앙값 / p95 / 최대 / 개수\n')
keys = sorted(set(k for w in D for k in D[w]))
print('| 항목 | 단계 B | 단계 C |'); print('|---|---|---|')
for k in keys:
    row = []
    for w in 'BC':
        v = np.array(D[w].get(k, []))
        row.append(f'{np.median(v):.1f} / {np.percentile(v,95):.1f} / {v.max():.1f} / {len(v)}' if len(v) else '-')
    print(f'| {k} | ' + ' | '.join(row) + ' |')
for w in 'BC':
    dur = win[w][1] - win[w][0]
    print(f"\n단계 {w} 초당 개수: " + ', '.join(f"{k} {len(D[w][k])/dur:.1f}" for k in ('lane_lat', 'icp_ms', 'lane_seg_gpu', 'sign_det_gpu', 'auto_gap') if k in D[w]))
