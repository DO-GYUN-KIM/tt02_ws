"""회피 녹화 10 Hz 전체 분석 + 그림 (12-03). 사용: python3 avoid_report.py <출력 폴더> <bag>...
녹화마다: <이름>_10hz.csv (LiDAR 스캔 시각마다 모든 값) + <이름>.png (위에서 본 그림, 시간별 값, 카메라 장면)
LiDAR 위치는 녹화 속 스캔·엔코더·조향으로 lidar_odom_core 를 다시 돌려 구함 (녹화에 /odom 이 없어도 됨)."""
import sys, os, glob, math, csv
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, '/home/KNU/tt02_ws_song2/src/tt02_mission_test')
sys.path.insert(0, '/home/KNU/tt02_ws_song2/src/tt02_common')
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from tt02_mission_test.lidar_odom_core import LidarOdom, T, v
from tt02_common.geom import scan_xy
from tt02_common.vehicle import load_yaml
VEH = load_yaml()                       # tt02_bringup/config/vehicle.yaml (12-04 정리 C)

for f in font_manager.findSystemFonts():
    if 'NotoSansCJK' in f or 'NotoSerifCJK' in f:
        font_manager.fontManager.addfont(f)
plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'Noto Serif CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
K0, WB = VEH.enc_m_per_count, VEH.wb
FRONT, REAR, HALF = 0.3225, -0.053, 0.1045
MODE = {0: '시작', 1: '양쪽', 2: '왼쪽', 3: '오른쪽', 4: '유지', 5: '놓침'}


def interp_last(ts, vals, t):
    i = np.searchsorted(ts, t, side='right') - 1
    return vals[i] if i >= 0 else None


def run(out, path):
    name = os.path.basename(path.rstrip('/'))
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=glob.glob(path.rstrip('/') + '/*.mcap')[0], storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    want = ['/scan', '/encoder/hz', '/lane_follow/steer_rad', '/avoid/state', '/avoid/path', '/lane_follow/debug', '/drive/output_us',
            '/lane_to_drive/state', '/camera/image_raw/compressed', '/camera/image_raw']
    r.set_filter(rosbag2_py.StorageFilter(topics=[t for t in want if t in types]))
    D = {k: [] for k in want}
    while r.has_next():
        tp, d, t = r.read_next(); t *= 1e-9
        if tp.startswith('/camera'):
            D[tp].append((t, d)); continue         # 영상은 필요한 장만 나중에 풂
        m = deserialize_message(d, get_message(types[tp]))
        if tp == '/scan': D[tp].append((t, m))
        elif tp == '/avoid/path': D[tp].append((t, np.array([(p.pose.position.x, p.pose.position.y) for p in m.poses])))
        elif hasattr(m.data, '__len__'): D[tp].append((t, np.array(m.data, float)))
        else: D[tp].append((t, float(m.data)))
    for k in D:
        D[k].sort(key=lambda x: x[0])
    t0 = D['/scan'][0][0]
    # ---- LiDAR 위치 다시 계산 + 엔코더만 ----
    ev = [(t, 'e', x) for t, x in D['/encoder/hz']] + [(t, 'd', x) for t, x in D['/lane_follow/steer_rad']] + [(t, 's', x) for t, x in D['/scan']]
    ev.sort(key=lambda x: x[0])
    lo = LidarOdom({}, VEH); dr = np.zeros(3); c_prev = None; steer = 0.0; cnt = 0.0
    rows = []; mapP = []
    st_t = np.array([x[0] for x in D['/avoid/state']]); st_v = [x[1] for x in D['/avoid/state']]
    lf_t = np.array([x[0] for x in D['/lane_follow/debug']]); lf_v = [x[1] for x in D['/lane_follow/debug']]
    ou_t = np.array([x[0] for x in D['/drive/output_us']]); ou_v = [x[1] for x in D['/drive/output_us']]
    lt_t = np.array([x[0] for x in D['/lane_to_drive/state']]); lt_v = [x[1] for x in D['/lane_to_drive/state']]
    for t, k, x in ev:
        if k == 'd':
            steer = x
        elif k == 'e':
            c = float(x[2])
            if c_prev is not None and c >= c_prev:
                ds = (c - c_prev) * K0
                if 0 < ds < 0.2:
                    lo.predict(ds, steer)
                    dy = ds / WB * math.tan(steer); th = dr[2] + dy / 2
                    dr = dr + np.array([ds * math.cos(th), ds * math.sin(th), dy])
            c_prev = c; cnt = c
        else:
            P = scan_xy(x, VEH, 8.0)
            info = lo.on_scan(P)
            Pc = scan_xy(x, VEH, 3.0, self_r=0.05)                     # 차체 가까이까지 (충돌 보기)
            body = (Pc[:, 0] > REAR - 0.03) & (Pc[:, 0] < FRONT + 0.05) & (np.abs(Pc[:, 1]) < HALF + 0.05) & \
                   (np.hypot(Pc[:, 0] - VEH.lidar_x, Pc[:, 1]) > VEH.lidar_self_r)
            corr = (Pc[:, 0] > FRONT) & (Pc[:, 0] < 3.0) & (np.abs(Pc[:, 1]) < 0.22)
            front = float(Pc[corr, 0].min() - FRONT) if corr.any() else np.nan
            G = (T(lo.pose) @ np.c_[P, np.ones(len(P))].T).T[:, :2]
            if len(rows) % 3 == 0:
                mapP.append(G[np.hypot(P[:, 0], P[:, 1]) < 3.5])
            a = interp_last(st_t, st_v, t); lf = interp_last(lf_t, lf_v, t); ou = interp_last(ou_t, ou_v, t); lt = interp_last(lt_t, lt_v, t)
            rows.append(dict(t=t - t0, odom_x=lo.pose[0], odom_y=lo.pose[1], odom_yaw=math.degrees(lo.pose[2]),
                             enc_x=dr[0], enc_y=dr[1], enc_yaw=math.degrees(dr[2]), icp_ok=info['icp_ok'], icp_rms=info['rms'],
                             wall_used=info['wall_used'], wall_dev=info['wall_dev'],
                             mode=a[0] if a is not None else np.nan, s=a[1] if a is not None else np.nan, d=a[2] if a is not None else np.nan,
                             th=math.degrees(a[3]) if a is not None else np.nan, goal=a[4] if a is not None else np.nan,
                             plan_ms=a[5] if a is not None else np.nan, n_soft=a[6] if a is not None else np.nan,
                             steer_cmd=a[8] if a is not None else steer, v_cmd=a[9] if a is not None else np.nan,
                             lane_mode=lf[6] if lf is not None else np.nan, e0=lf[0] if lf is not None else np.nan,
                             psi0=math.degrees(lf[1]) if lf is not None else np.nan,
                             steer_us=ou[0] if ou is not None else np.nan, thr_us=ou[1] if ou is not None else np.nan,
                             v_enc=lt[3] if lt is not None else np.nan, front_gap=front, body_pts=int(body.sum()), enc_m=(cnt - D['/encoder/hz'][0][1][2]) * K0))
    keys = list(rows[0].keys())
    with open(os.path.join(out, name + '_10hz.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(keys); [w.writerow([('%.4f' % rr[k]) if isinstance(rr[k], float) else rr[k] for k in keys]) for rr in rows]
    R = {k: np.array([rr[k] for rr in rows], float) for k in keys}
    # ---- 사건 ----
    av = R['mode'] == 1
    starts = np.nonzero(av & np.r_[True, ~av[:-1]])[0]; ends = np.nonzero(~av & np.r_[False, av[:-1]])[0]
    hits = np.nonzero((R['body_pts'] >= 3) & (R['v_enc'] > -1))[0]
    hit_ev = [i for k, i in enumerate(hits) if k == 0 or hits[k - 1] != i - 1]
    # ---- 카메라 장 ----
    cam = D['/camera/image_raw/compressed'] or D['/camera/image_raw']
    ctopic = '/camera/image_raw/compressed' if D['/camera/image_raw/compressed'] else '/camera/image_raw'
    ct = np.array([x[0] - t0 for x in cam])
    pick = []
    for i in starts[:2]:
        pick += [R['t'][i], R['t'][i] + 1.0, R['t'][i] + 2.0]
    pick += [R['t'][i] for i in hit_ev[:2]]
    pick = sorted(set(round(p, 1) for p in pick))[:6] or list(np.linspace(1, R['t'][-1] - 1, 4))
    frames = []
    for p in pick:
        j = int(np.argmin(np.abs(ct - p))); raw = cam[j][1]
        m = deserialize_message(raw, get_message(types[ctopic]))
        img = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR) if 'compressed' in ctopic else \
            np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)[:, :, ::-1]
        frames.append((p, img[:, :, ::-1]))
    # ---- 그림 ----
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(4, 6, height_ratios=[2.2, 1, 1, 1.3])
    ax = fig.add_subplot(gs[0, :3])
    M = np.vstack(mapP) if mapP else np.zeros((0, 2))
    ax.scatter(M[:, 0], M[:, 1], s=0.3, c='0.6', label='LiDAR 점 (LiDAR 위치로 쌓음)')
    ax.plot(R['odom_x'], R['odom_y'], 'b-', lw=2, label='LiDAR 위치 (ICP+벽)')
    ax.plot(R['enc_x'], R['enc_y'], 'r--', lw=1.5, label='엔코더+조향만 (지금 방식)')
    for i in starts:
        ax.plot(R['odom_x'][i], R['odom_y'][i], 'g^', ms=12)
    for i in ends:
        ax.plot(R['odom_x'][i], R['odom_y'][i], 'ks', ms=9)
    for i in hit_ev:
        ax.plot(R['odom_x'][i], R['odom_y'][i], 'rx', ms=14, mew=3)
    ax.set_aspect('equal'); ax.grid(alpha=.3); ax.legend(loc='best', fontsize=8)
    ax.set_title('위에서 본 그림: ▲ 회피 시작, ■ 회피 끝, × 차체에 물체 닿음(추정)'); ax.set_xlabel('x [m]'); ax.set_ylabel('y [m]')
    ax2 = fig.add_subplot(gs[0, 3:])
    ax2.set_title('회피 계획 경로 (회피 좌표: s 앞, d 왼쪽) 0.5초마다 + 추정 위치')
    for k, (t, P) in enumerate(D['/avoid/path']):
        if len(P) and k % 5 == 0:
            ax2.plot(P[:, 0], P[:, 1], '-', color=plt.cm.viridis(min(1, (t - t0) / max(R['t'][-1], 1))), lw=0.8)
    ax2.plot(R['s'][av], R['d'][av], 'r.', ms=3, label='회피 노드 추정 위치')
    for yv, ls in ((0.78, '-'), (-0.78, '-'), (0.26, ':'), (-0.26, ':')):
        ax2.axhline(yv, color='orange' if ls == '-' else '0.5', ls=ls, lw=1.5 if ls == '-' else 1)
    ax2.set_ylim(-1.0, 1.0); ax2.grid(alpha=.3); ax2.legend(fontsize=8); ax2.set_xlabel('s [m]'); ax2.set_ylabel('d [m]')
    t = R['t']
    def shade(a):
        for i in starts:
            j = ends[ends > i][0] if np.any(ends > i) else len(t) - 1
            a.axvspan(t[i], t[j], color='yellow', alpha=.25)
        for i in hit_ev:
            a.axvline(t[i], color='r', lw=1.5)
    a = fig.add_subplot(gs[1, :3]); a.plot(t, R['v_enc'], label='속도 엔코더 [m/s]'); a.plot(t, R['v_cmd'], label='목표 속도'); a2 = a.twinx(); a2.plot(t, R['thr_us'], 'g', lw=.8, label='스로틀 µs'); a.legend(loc='upper left', fontsize=8); a2.legend(loc='upper right', fontsize=8); shade(a); a.set_title('속도·스로틀 (노랑 = 회피 중, 빨간 선 = 닿음)')
    a = fig.add_subplot(gs[1, 3:]); a.plot(t, np.degrees(R['steer_cmd']), label='조향 명령 [°]'); a2 = a.twinx(); a2.plot(t, R['steer_us'], 'g', lw=.8, label='조향 µs'); a.legend(loc='upper left', fontsize=8); a2.legend(loc='upper right', fontsize=8); shade(a); a.set_title('조향')
    a = fig.add_subplot(gs[2, :3])
    yaw_rel = R['odom_yaw'].copy()
    for i in starts:
        j = ends[ends > i][0] if np.any(ends > i) else len(t)
        yaw_rel[i:j] = R['odom_yaw'][i:j] - R['odom_yaw'][i] + R['th'][i]
    a.plot(t, R['th'], 'r', label='회피 노드가 믿은 방향 [°]'); a.plot(t[av], yaw_rel[av], 'b', label='LiDAR 위치 방향 (시작점 맞춤)'); a.plot(t, R['psi0'], '0.5', lw=.7, label='-차선 방향 값 psi0 [°] (참고)')
    a.set_ylim(-60, 60); a.legend(fontsize=8); shade(a); a.set_title('방향')
    a = fig.add_subplot(gs[2, 3:]); a.plot(t, R['front_gap'], label='앞범퍼~앞 물체 [m] (내 차선 폭)'); a2 = a.twinx(); a2.plot(t, R['plan_ms'], 'm', lw=.8, label='계획 ms'); a2.plot(t, R['n_soft'], 'k', lw=.8, label='길 없음 누적'); a.legend(loc='upper left', fontsize=8); a2.legend(loc='upper right', fontsize=8); shade(a); a.set_title('앞 물체 거리·계획')
    for k, (p, img) in enumerate(frames[:6]):
        a = fig.add_subplot(gs[3, k]); a.imshow(img); a.set_title('%.1f s' % p, fontsize=9); a.axis('off')
    icp = 100 * np.nanmean(R['icp_ok'])
    fig.suptitle('%s | %.0f s, 엔코더 %.1f m, 회피 %d번, 닿음 %d번(추정), ICP 성공 %.0f%%' % (name, t[-1], R['enc_m'][-1], len(starts), len(hit_ev), icp), fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(out, name + '.png'), dpi=80); plt.close(fig)
    # ---- 요약 ----
    segs = []
    for i in starts:
        j = ends[ends > i][0] if np.any(ends > i) else len(t) - 1
        s = slice(i, j + 1)
        dth = np.nanmax(np.abs(R['th'][s] - yaw_rel[s]))
        segs.append('%.1f~%.1fs 시작 앞물체 %.2fm, 길없음 %d, 방향 어긋남 최대 %.0f°, 끝 d %+.2f' % (
            t[i], t[j], R['front_gap'][i], np.nanmax(R['n_soft'][s]) if np.isfinite(R['n_soft'][s]).any() else -1, dth, R['d'][j]))
    print('##', name, '| %.0fs %.1fm | 닿음 %d (%s s) | ICP %.0f%% | %s' % (t[-1], R['enc_m'][-1], len(hit_ev),
          ','.join('%.1f' % t[i] for i in hit_ev[:5]), icp, ' / '.join(segs)))


out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for p in sys.argv[2:]:
    try:
        run(out, p)
    except Exception as e:
        import traceback; traceback.print_exc()
    sys.stdout.flush()
