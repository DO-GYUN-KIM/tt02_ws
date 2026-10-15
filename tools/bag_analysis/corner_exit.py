#!/usr/bin/env python3
"""차선추종 rosbag 읽기 전용 분석: 코너에서 흰선을 놓치는 시각·위치·원인 후보.

로봇을 움직이지 않고, ~/tt02_ws 코드나 tt02.yaml을 바꾸지 않는다. bag을 읽어 결과 폴더에만 쓴다.

하는 일
1. /perception/lane에서 이탈 구간(에피소드) 찾기: valid False, confidence 낮음, lateral_m 점프/큰 값, branch_count>=2
2. 같은 위치 판정: 주행 시작 기준 시각 + /drive_auto 조향 패턴(직전 4 s) 상관으로 run 안/run 사이 대응
3. 에피소드 전후 프레임 PNG: 원본(과노출 빨강) | 왜곡 보정 | BEV(흰 마스크 노랑, 노란선 주황, 넓게 밝은 곳 파랑,
   기록된 미리보기 점, 차 중심/바퀴 선)
4. 인식 vs 반응 구분 수치: 이탈 직전 조향 포화 비율, 직전 횡오차, 점프/끊김, 퓨어 퍼슛 재계산과 실제 조향 차이,
   지연(카메라 stamp->수신, 영상 수신->lane 발행)
5. 여러 bag 비교 표

실행 (Jetson, ROS 환경 source 후. python3 -I 금지: PYTHONPATH가 무시됨)
  python3 corner_exit.py ~/tt02_bags/1014 --bags lane_corner_1413 lane_corner_1419 lane_corner_1424 lane_corner_1428 \
      --ref lane_corner_1428 --out ~/tt02_bags/1014/analysis

마스크/BEV는 각 bag 옆 <bag>.yaml(그 run의 tt02.yaml 사본)의 lane 파라미터와 bag 안 camera_info로 오프라인 재계산한다.
차에서 돌던 코드와 버전이 다르면 마스크가 조금 다를 수 있다 (summary에 적음).
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

LANE_T = '/perception/lane'
AUTO_T = '/drive_auto'
OUT_T = '/drive/output_us'
INFO_T = '/camera/camera_info'
IMG_T = '/camera/image_raw'

DEFAULT_LANE = dict(px_per_cm=2.0, line_max_width_cm=5.0, tophat_min=40, white_v_min=100, white_s_max=60,
                    yellow_h_range=[15, 40], yellow_s_min=35, yellow_v_min=80, lookahead_m=0.5)
DEFAULT_CTRL = dict(wheelbase_m=0.257, max_steer_rad=0.33, steer_gain=1.0, lane_hold_s=0.4)


# ---------------------------------------------------------------- 설정 / bag 읽기

def node_params(cfg, name):
    for k in (name, '/' + name):
        if isinstance(cfg.get(k), dict) and isinstance(cfg[k].get('ros__parameters'), dict):
            return cfg[k]['ros__parameters']
    return {}


def load_run_config(bagdir):
    """<bag>.yaml (run의 tt02.yaml 사본), <bag>.txt (git 해시)."""
    y = bagdir.parent / (bagdir.name + '.yaml')
    t = bagdir.parent / (bagdir.name + '.txt')
    cfg = {}
    if y.exists():
        with open(y) as f:
            cfg = yaml.safe_load(f) or {}
    note = t.read_text(errors='replace').strip() if t.exists() else ''
    return cfg, (str(y) if y.exists() else None), note


def iter_bag(uri, topics):
    """(topic, msg, log_time_ns). rosbag2_py + rclpy 역직렬화."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    err = None
    for sid in ('mcap', ''):
        r = rosbag2_py.SequentialReader()
        try:
            r.open(rosbag2_py.StorageOptions(uri=str(uri), storage_id=sid),
                   rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr'))
            break
        except Exception as e:      # noqa: BLE001
            err = e
    else:
        raise err
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    use = [t for t in topics if t in types]
    if not use:
        return
    r.set_filter(rosbag2_py.StorageFilter(topics=use))
    cls = {t: get_message(types[t]) for t in use}
    while r.has_next():
        item = r.read_next()
        topic, data, t = item[0], item[1], item[2]
        yield topic, deserialize_message(data, cls[topic]), t


def stamp_ns(h):
    return int(h.stamp.sec) * 1_000_000_000 + int(h.stamp.nanosec)


def read_signals(uri):
    """영상 빼고 전부. 시간축은 bag 수신 시각(log time, ns)."""
    lane, auto, out, info = [], [], [], None
    topics_seen = set()
    for topic, m, t in iter_bag(uri, [LANE_T, AUTO_T, OUT_T, INFO_T]):
        topics_seen.add(topic)
        if topic == LANE_T:
            lane.append((t, stamp_ns(m.header), m.valid, m.lateral_m, m.heading_rad, m.curvature,
                         m.lookahead_m, m.lines_seen, m.branch_count, m.confidence))
        elif topic == AUTO_T:
            auto.append((t, m.drive.steering_angle, m.drive.speed))
        elif topic == OUT_T:
            d = list(m.data) + [math.nan, math.nan]
            out.append((t, d[0], d[1]))
        elif topic == INFO_T and info is None:
            info = dict(k=list(m.k), d=list(m.d), width=m.width, height=m.height)
    return make_signals(lane, auto, out, info, topics_seen)


def make_signals(lane, auto, out, info, topics_seen=()):
    def arr(rows, names):
        a = np.array(rows, dtype=float) if rows else np.zeros((0, len(names)))
        return {n: a[:, i] for i, n in enumerate(names)}
    L = arr(lane, ['t', 'stamp', 'valid', 'lat', 'head', 'curv', 'look', 'lines', 'branch', 'conf'])
    L['stamp'] = np.array([r[1] for r in lane], dtype=np.int64)
    L['valid'] = L['valid'] > 0.5
    A = arr(auto, ['t', 'steer', 'speed'])
    O = arr(out, ['t', 'steer_us', 'thr_us'])
    t0 = min([x['t'][0] for x in (L, A, O) if len(x['t'])], default=0.0)
    for x in (L, A, O):
        x['t'] = (x['t'] - t0) * 1e-9          # bag 시작 기준 s
    return dict(lane=L, auto=A, out=O, info=info, t0_ns=t0, topics=set(topics_seen))


# ---------------------------------------------------------------- 영상 처리 (lane_node와 같은 계산)

class Undistorter:
    def __init__(self, K, D, w, h):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.size = (int(w), int(h))
        self.m1, self.m2 = cv2.initUndistortRectifyMap(self.K, np.asarray(D, float).ravel(), None, self.K,
                                                       self.size, cv2.CV_16SC2)

    def __call__(self, img):
        return cv2.remap(img, self.m1, self.m2, cv2.INTER_LINEAR)


class Bev:
    def __init__(self, src_px, dst_cm, ppc, width_cm=120, length_cm=150):
        self.ppc = ppc
        self.size = (int(width_cm * ppc), int(length_cm * ppc))
        dst_px = [self.cm_to_px(x, y) for x, y in dst_cm]
        self.H = cv2.getPerspectiveTransform(np.float32(src_px), np.float32(dst_px))

    def cm_to_px(self, x_cm, y_cm):
        return [self.size[0] / 2 - y_cm * self.ppc, self.size[1] - x_cm * self.ppc]

    def warp(self, img):
        return cv2.warpPerspective(img, self.H, self.size)


class Masks:
    """tt02_perception/line_mask.py (f71154f)와 같은 규칙 + 넓게 밝은 곳(눈부심 후보)."""

    def __init__(self, p):
        ppc = float(p['px_per_cm'])
        k = max(3, int(round(2 * float(p['line_max_width_cm']) * ppc)) | 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        self.p = p

    def __call__(self, bgr):
        p = self.p
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        thin = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, self.kernel) >= p['tophat_min']
        yel_c = (h >= p['yellow_h_range'][0]) & (h <= p['yellow_h_range'][1]) & (s >= p['yellow_s_min'])
        white = thin & (v >= p['white_v_min']) & (s < p['white_s_max']) & ~yel_c
        yellow = thin & yel_c & (v >= p['yellow_v_min'])
        wide = (v >= p['white_v_min']) & ~thin          # 밝은데 선보다 넓음: 반사/눈부심/트랙 밖 바닥
        return white, yellow, wide, v


def decode_image(m):
    h, w, step = m.height, m.width, m.step
    buf = np.frombuffer(bytes(m.data), np.uint8)
    enc = m.encoding.lower()
    if enc in ('rgb8', 'bgr8'):
        img = buf.reshape(h, step)[:, :w * 3].reshape(h, w, 3)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else img.copy()
    if enc in ('mono8', '8uc1'):
        return cv2.cvtColor(buf.reshape(h, step)[:, :w].copy(), cv2.COLOR_GRAY2BGR)
    if enc in ('yuv422_yuy2', 'yuyv', 'yuv422'):
        yuv = buf.reshape(h, step)[:, :w * 2].reshape(h, w, 2)
        code = cv2.COLOR_YUV2BGR_YUY2 if enc != 'yuv422' else cv2.COLOR_YUV2BGR_UYVY
        return cv2.cvtColor(yuv, code)
    raise ValueError('지원 안 하는 영상 인코딩: ' + m.encoding)


class Vision:
    def __init__(self, lane_p, info):
        self.p = lane_p
        self.und = None
        if info and any(info['k']):
            self.und = Undistorter(info['k'], info['d'], info['width'], info['height'])
        src = lane_p.get('bev_src_px')
        dst = lane_p.get('bev_dst_cm')
        self.bev = None
        if src and dst and any(src):
            self.bev = Bev(np.reshape(src, (4, 2)).tolist(), np.reshape(dst, (4, 2)).tolist(),
                           float(lane_p['px_per_cm']),
                           lane_p.get('bev_width_cm', 120), lane_p.get('bev_length_cm', 150))
            ones = np.full((int(info['height']) if info else 480, int(info['width']) if info else 640), 255, np.uint8)
            self.area = self.bev.warp(ones) > 0         # BEV에서 영상이 실제로 있는 곳
        self.masks = Masks(lane_p)

    def process(self, img):
        und = self.und(img) if self.und is not None else img
        r = dict(raw=img, und=und)
        hsv_v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2]
        r['sat_raw'] = float((hsv_v >= 250).mean())
        if self.bev is not None:
            bev = self.bev.warp(und)
            white, yellow, wide, v = self.masks(bev)
            a = self.area
            n = max(1, int(a.sum()))
            r.update(bev=bev, white=white, yellow=yellow, wide=wide,
                     white_px=int((white & a).sum()), yellow_px=int((yellow & a).sum()),
                     wide_frac=float((wide & a).sum()) / n, sat_bev=float(((v >= 250) & a).sum()) / n,
                     meanv_bev=float(v[a].mean()) if a.any() else math.nan)
        return r


# ---------------------------------------------------------------- 신호 분석

def run_window(S, neutral_us):
    """주행 구간: 스로틀 출력이 중립보다 큰 첫/마지막 시각. output_us 없으면 drive_auto speed>0."""
    O, A = S['out'], S['auto']
    on = O['t'][O['thr_us'] > neutral_us + 3] if len(O['t']) else np.zeros(0)
    if not len(on) and len(A['t']):
        on = A['t'][A['speed'] > 0]
    if not len(on):
        L = S['lane']['t']
        return (float(L[0]), float(L[-1])) if len(L) else (0.0, 0.0)
    return float(on[0]), float(on[-1])


def prev_valid_lat(L):
    """각 메시지 직전의 유효 lateral (없으면 nan)."""
    out = np.full(len(L['t']), np.nan)
    last = np.nan
    for i in range(len(L['t'])):
        out[i] = last
        if L['valid'][i]:
            last = L['lat'][i]
    return out


def detect_episodes(S, P):
    L = S['lane']
    n = len(L['t'])
    if not n:
        return []
    pv = prev_valid_lat(L)
    dlat = np.where(L['valid'], np.abs(L['lat'] - pv), np.nan)
    lines_prev = np.r_[L['lines'][:1], L['lines'][:-1]]
    F = dict(invalid=~L['valid'],
             low_conf=L['valid'] & (L['conf'] < P.conf_thr),
             jump=np.nan_to_num(dlat, nan=0.0) > P.jump_m,
             big_lat=L['valid'] & (np.abs(L['lat']) > P.lat_m),
             branch=L['branch'] >= 2)
    trig = np.zeros(n, bool)
    for f in F.values():
        trig |= f
    idx = np.flatnonzero(trig)
    groups = []
    for i in idx:
        if groups and L['t'][i] - L['t'][groups[-1][-1]] <= P.merge_s:
            groups[-1].append(i)
        else:
            groups.append([i])
    eps = []
    for g in groups:
        i0, i1 = g[0], g[-1]
        sl = slice(i0, i1 + 1)
        e = dict(i0=i0, i1=i1, t0=float(L['t'][i0]), t1=float(L['t'][i1]),
                 dur=float(L['t'][i1] - L['t'][i0]) + 1.0 / 30)
        for k, f in F.items():
            e['n_' + k] = int(f[g].sum())
        e['n_lines_change'] = int((L['lines'][sl] != lines_prev[sl]).sum())
        v = L['valid'][sl]
        e['min_conf'] = float(L['conf'][sl].min())
        e['max_abs_lat'] = float(np.abs(L['lat'][sl][v]).max()) if v.any() else math.nan
        e['max_jump_m'] = float(np.nanmax(dlat[sl])) if np.isfinite(dlat[sl]).any() else math.nan
        pre = (L['t'] >= e['t0'] - 1.0) & (L['t'] < e['t0'])
        e['lines_pre'] = float(np.median(L['lines'][pre])) if pre.any() else math.nan
        e['lines_during'] = float(np.median(L['lines'][sl]))
        inv = [i for i in g if F['invalid'][i]] or [i for i in g if F['jump'][i]]
        e['tk'] = float(L['t'][inv[0]]) if inv else e['t0']     # 기준 시각: 첫 끊김/점프, 없으면 시작
        e['score'] = e['n_invalid'] + 3 * e['n_jump'] + 0.5 * e['n_big_lat'] + 0.5 * e['n_low_conf'] + 2 * e['n_branch']
        eps.append(e)
    return eps


def interp_at(t_src, y, t):
    if not len(t_src):
        return np.full(np.shape(t), np.nan)
    return np.interp(t, t_src, y, left=np.nan, right=np.nan)


def pure_pursuit(lat, look, C):
    ld = np.hypot(look, lat)
    alpha = np.arctan2(lat, look)
    s = C['steer_gain'] * np.arctan2(2.0 * C['wheelbase_m'] * np.sin(alpha), ld)
    return np.clip(s, -C['max_steer_rad'], C['max_steer_rad'])


def expected_steer(S, C):
    """drive_auto 시각마다, 그 직전 유효 lane으로 controller 식을 다시 계산 (lane_hold_s 넘으면 nan)."""
    L, A = S['lane'], S['auto']
    tv = L['t'][L['valid']]
    if not len(A['t']) or not len(tv):
        return np.full(len(A['t']), np.nan)
    j = np.searchsorted(tv, A['t'], side='right') - 1
    ok = j >= 0
    jj = np.clip(j, 0, len(tv) - 1)
    age = A['t'] - tv[jj]
    lat = L['lat'][L['valid']][jj]
    look = L['look'][L['valid']][jj]
    e = pure_pursuit(lat, look, C)
    e[~ok | (age > C['lane_hold_s'])] = np.nan
    return e


def classify(e, S, C, stats, P):
    """원인 후보 자동판정 (추정). 수치를 같이 남긴다."""
    A, L = S['auto'], S['lane']
    t0 = e['t0']
    pre = (A['t'] >= t0 - P.pre_s) & (A['t'] < t0)
    st = A['steer'][pre]
    smax = C['max_steer_rad']
    e['steer_pre_mean'] = float(st.mean()) if len(st) else math.nan
    e['sat_pre_frac'] = float((np.abs(st) >= 0.97 * smax).mean()) if len(st) else math.nan
    mid = (A['t'] >= t0) & (A['t'] <= max(e['tk'], t0 + 0.1))
    e['sat_to_loss_frac'] = float((np.abs(A['steer'][mid]) >= 0.97 * smax).mean()) if mid.any() else math.nan
    e['turn'] = ('L' if e['steer_pre_mean'] > 0.05 else 'R' if e['steer_pre_mean'] < -0.05 else 'S') \
        if len(st) else '?'
    lp = (L['t'] >= t0 - P.pre_s) & (L['t'] < t0) & L['valid']
    e['lat_pre_end'] = float(L['lat'][lp][-1]) if lp.any() else math.nan
    e['lat_pre_absmax'] = float(np.abs(L['lat'][lp]).max()) if lp.any() else math.nan
    e['valid_pre_frac'] = float(L['valid'][(L['t'] >= t0 - P.pre_s) & (L['t'] < t0)].mean()) \
        if ((L['t'] >= t0 - P.pre_s) & (L['t'] < t0)).any() else math.nan
    O = S['out']
    e['thr_us_at'] = float(interp_at(O['t'], O['thr_us'], t0)) if len(O['t']) else math.nan
    # 눈부심 지표: 기준 시각(첫 끊김/점프) 앞뒤 0.5 s의 넓게 밝은 면적 / run 중앙값
    e['glare_ratio'] = math.nan
    e['sat_bev_at'] = math.nan
    if stats is not None and len(stats['t']):
        w = (stats['t'] >= e['tk'] - 0.5) & (stats['t'] <= e['tk'] + 0.5)
        base = np.nanmedian(stats['wide_frac'])
        if w.any():
            e['glare_ratio'] = float(np.nanmax(stats['wide_frac'][w]) / max(base, 0.005))
            e['sat_bev_at'] = float(np.nanmax(stats['sat_bev'][w]))
            e['white_px_at'] = float(np.nanmin(stats['white_px'][w]))
            e['white_px_med'] = float(np.nanmedian(stats['white_px']))
    tags = []
    if e['n_jump'] > 0:
        tags.append('인식: 선 위치 점프(다른 선으로 옮겨 탐?)')
    if e['n_invalid'] > 0 and not (e['lat_pre_absmax'] > P.lat_m):
        tags.append('인식: 횡오차 작을 때 선 끊김')
    if e['sat_pre_frac'] >= 0.5 or e['sat_to_loss_frac'] >= 0.5:
        tags.append('조향 한계: 직전 %.0f%% / 시작~끊김 %.0f%% 포화' % (100 * e['sat_pre_frac'],
                                                          100 * np.nan_to_num(e['sat_to_loss_frac'])))
    elif e['lat_pre_absmax'] > P.lat_m * 0.7 and e['valid_pre_frac'] > 0.8:
        tags.append('반응: 선은 보이는데 포화 전 횡오차 증가')
    if e['n_invalid'] > 0 and e['lat_pre_absmax'] > P.lat_m:
        tags.append('기하: 횡오차 큰 상태에서 선을 놓침(시야 밖?)')
    if e['glare_ratio'] >= P.glare_ratio:
        tags.append('밝기: 넓게 밝은 면적 run 중앙값의 %.1f배' % e['glare_ratio'])
    e['auto_tags'] = tags or ['판정 불가']
    return e


def resample(t, y, t_new):
    return interp_at(t, y, t_new)


def norm_corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 10:
        return math.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-9 else math.nan


def steer_series(S, t_start, t_end, hz=10.0):
    tt = np.arange(t_start, t_end, 1.0 / hz)
    return tt, resample(S['auto']['t'], S['auto']['steer'], tt)


def lap_period(S, rw, hz=10.0):
    """run 안 조향 자기상관 최대 지연 (5 s 이상). 한 바퀴 이상 돌았는지 보는 참고값."""
    tt, y = steer_series(S, rw[0], rw[1], hz)
    n = len(y)
    if n < 20 * hz:
        return math.nan, math.nan
    best = (math.nan, -1.0)
    for lag in range(int(5 * hz), int(n * 0.6)):
        c = norm_corr(y[:-lag], y[lag:])
        if np.isfinite(c) and c > best[1]:
            best = (lag / hz, c)
    return best


def signature(S, t0, P, hz=10.0):
    return steer_series(S, t0 - P.sig_pre_s, t0 + P.sig_post_s, hz)[1]


def best_match(sig, S, rw, hz=10.0):
    """sig(조향 조각)가 S의 run 안 어디와 가장 닮았나: (시각, 상관)."""
    tt, y = steer_series(S, rw[0], rw[1], hz)
    m = len(sig)
    best = (math.nan, -1.0)
    for i in range(0, len(y) - m + 1):
        c = norm_corr(sig, y[i:i + m])
        if np.isfinite(c) and c > best[1]:
            best = (float(tt[i]), c)
    return best


# ---------------------------------------------------------------- 영상 패스

def image_pass(uri, vision, want_stamps, stride, lane_stamp_t):
    """영상 한 번 훑기: stride마다 밝기/마스크 통계, want_stamps 프레임은 처리 결과 보관."""
    stats = dict(t=[], stamp=[], sat_raw=[], sat_bev=[], wide_frac=[], white_px=[], yellow_px=[], meanv_bev=[])
    kept, cam_delay, proc_lat = {}, [], []
    t0_ns = None
    k = 0
    for _, m, t in iter_bag(uri, [IMG_T]):
        st = stamp_ns(m.header)
        if st:
            cam_delay.append((t - st) * 1e-9)
        if st in lane_stamp_t:
            proc_lat.append(lane_stamp_t[st] - t * 1e-9)
        need = st in want_stamps
        k += 1
        if not need and (k - 1) % stride:
            continue
        img = decode_image(m)
        r = vision.process(img)
        if need:
            kept[st] = r
        stats['t'].append(t)
        stats['stamp'].append(st)
        for key in ('sat_raw', 'sat_bev', 'wide_frac', 'white_px', 'yellow_px', 'meanv_bev'):
            stats[key].append(r.get(key, math.nan))
    out = {kk: np.array(v, dtype=float) for kk, v in stats.items()}
    out['stamp'] = np.array(stats['stamp'], dtype=np.int64)
    return out, kept, np.array(cam_delay), np.array(proc_lat), k


def color_overlay(img, mask, color, alpha=0.6):
    out = img.copy()
    out[mask] = (alpha * np.array(color) + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def render_panel(r, vision, lane_row, steer, label, C, track_half_cm=8.7):
    h = r['raw'].shape[0]
    hsv_v = cv2.cvtColor(r['raw'], cv2.COLOR_BGR2HSV)[..., 2]
    raw = color_overlay(r['raw'], hsv_v >= 250, (0, 0, 255), 0.7)
    tiles = [raw, r['und'].copy()]
    cv2.putText(tiles[0], 'raw (red = V>=250)', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(tiles[1], 'undistorted', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if 'bev' in r:
        b = r['bev'].copy()
        b = color_overlay(b, r['wide'], (255, 120, 0), 0.35)
        b[r['white']] = (0, 255, 255)
        b[r['yellow']] = (0, 128, 255)
        bev = vision.bev
        u_mid = b.shape[1] // 2
        cv2.line(b, (u_mid, b.shape[0] - 1), (u_mid, b.shape[0] - 30), (255, 255, 255), 1)
        for y in (track_half_cm, -track_half_cm):        # 바퀴 위치 (트랙 폭 절반, CAD 대략값)
            u = int(bev.cm_to_px(0, y)[0])
            cv2.line(b, (u, b.shape[0] - 1), (u, b.shape[0] - 20), (200, 200, 200), 1)
        if lane_row is not None:
            valid, lat, look = lane_row['valid'], lane_row['lat'], lane_row['look']
            u, v = bev.cm_to_px(look * 100, lat * 100)
            if valid:
                cv2.circle(b, (int(u), int(v)), 5, (0, 255, 0), -1)
            else:
                cv2.drawMarker(b, (int(u_mid), int(v)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
        scale = h / b.shape[0]
        b = cv2.resize(b, (int(b.shape[1] * scale), h), interpolation=cv2.INTER_NEAREST)
        tiles.append(b)
    panel = np.hstack(tiles)
    lines = [label]
    if lane_row is not None:
        lines.append('valid=%d lat=%+.3f m conf=%.2f lines=%d branch=%d curv=%+.2f' % (
            lane_row['valid'], lane_row['lat'], lane_row['conf'], lane_row['lines'], lane_row['branch'],
            lane_row['curv']))
    if np.isfinite(steer):
        lines.append('drive_auto steer=%+.3f rad (max %.2f)' % (steer, C['max_steer_rad']))
    if 'white_px' in r:
        lines.append('BEV white_px=%d yellow_px=%d wide_bright=%.1f%% sat=%.2f%%' % (
            r['white_px'], r['yellow_px'], 100 * r['wide_frac'], 100 * r['sat_bev']))
    bar = np.zeros((18 * len(lines) + 8, panel.shape[1], 3), np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(bar, s, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.vstack([bar, panel])


# ---------------------------------------------------------------- 그림

def plot_timeline(path, name, S, eps, stats, rw, C, exp):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    L, A, O = S['lane'], S['auto'], S['out']
    fig, ax = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    ax[0].plot(L['t'], np.where(L['valid'], L['lat'], np.nan), lw=0.8, label='lateral_m (valid)')
    ax[0].plot(L['t'][~L['valid']], np.zeros((~L['valid']).sum()), 'rx', ms=3, label='invalid')
    ax[0].set_ylabel('lateral m')
    ax[0].legend(loc='upper right', fontsize=7)
    ax[1].plot(L['t'], L['conf'], lw=0.8, label='confidence')
    ax[1].plot(L['t'], L['lines'] / 4.0, lw=0.8, label='lines_seen/4')
    ax[1].legend(loc='upper right', fontsize=7)
    ax[2].plot(A['t'], A['steer'], lw=0.8, label='drive_auto steer')
    ax[2].plot(A['t'], exp, lw=0.6, alpha=0.7, label='pure pursuit recomputed')
    for s in (C['max_steer_rad'], -C['max_steer_rad']):
        ax[2].axhline(s, color='k', lw=0.5, ls='--')
    ax[2].set_ylabel('rad (+L)')
    ax[2].legend(loc='upper right', fontsize=7)
    if len(O['t']):
        ax[3].plot(O['t'], O['thr_us'], lw=0.8, label='throttle us')
        ax3b = ax[3].twinx()
        ax3b.plot(O['t'], O['steer_us'], lw=0.6, color='gray', label='steer us')
        ax[3].legend(loc='upper left', fontsize=7)
    if stats is not None and len(stats['t']):
        ts = stats['t']
        ax[4].plot(ts, 100 * stats['wide_frac'], lw=0.8, label='BEV wide-bright %')
        ax[4].plot(ts, 100 * stats['sat_bev'], lw=0.8, label='BEV V>=250 %')
        ax4b = ax[4].twinx()
        ax4b.plot(ts, stats['white_px'], lw=0.6, color='gray', label='white_px')
        ax[4].legend(loc='upper left', fontsize=7)
    for a in ax:
        for e in eps:
            a.axvspan(e['t0'], e['t1'] + 1.0 / 30, color='red', alpha=0.15)
        a.axvline(rw[0], color='g', lw=0.8)
        a.axvline(rw[1], color='g', lw=0.8)
    for e in eps:
        ax[0].text(e['t0'], ax[0].get_ylim()[1], e['id'], fontsize=7, va='top')
    ax[-1].set_xlabel('bag time s (green = drive start/end)')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


def plot_compare(path, runs, ref):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(len(runs), 1, figsize=(14, 2.4 * len(runs)), sharex=True, squeeze=False)
    for a, R in zip(ax[:, 0], runs):
        S, rw = R['S'], R['rw']
        m = (S['auto']['t'] >= rw[0]) & (S['auto']['t'] <= rw[1])
        a.plot(S['auto']['t'][m] - rw[0], S['auto']['steer'][m], lw=0.8)
        for e in R['eps']:
            if e['in_run']:
                a.axvspan(e['t0'] - rw[0], e['t1'] - rw[0] + 0.033, color='red', alpha=0.25)
                a.text(e['t0'] - rw[0], 0.3, e['id'], fontsize=7)
        a.set_ylabel(R['name'].replace('lane_corner_', ''), rotation=0, labelpad=25)
        a.set_ylim(-0.4, 0.4)
    ax[-1, 0].set_xlabel('s since drive start (steer rad, +L; red = episode)')
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- 메인

def fmt(x, f='%.3f'):
    return '-' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f % x)


def analyze_bag(bagdir, outdir, P):
    name = bagdir.name
    cfg, ypath, gitnote = load_run_config(bagdir)
    lane_p = dict(DEFAULT_LANE)
    lane_p.update(node_params(cfg, 'lane'))
    C = dict(DEFAULT_CTRL)
    C.update({k: v for k, v in node_params(cfg, 'controller').items() if k in DEFAULT_CTRL})
    drive_p = node_params(cfg, 'drive')
    ctrl_p = node_params(cfg, 'controller')
    neutral = float(drive_p.get('throttle_neutral_us', 1560.0))
    print(f'[{name}] 신호 읽는 중...', flush=True)
    S = read_signals(bagdir)
    rw = run_window(S, neutral)
    eps = detect_episodes(S, P)
    for i, e in enumerate(eps):
        e['id'] = 'E%02d' % (i + 1)
        e['in_run'] = rw[0] - 0.5 <= e['t0'] <= rw[1] + 0.5
        e['t_run'] = e['t0'] - rw[0]
        e['tk_run'] = e['tk'] - rw[0]
    exp = expected_steer(S, C)
    A = S['auto']
    pp_err = np.abs(A['steer'] - exp)
    L = S['lane']

    # 프레임 고를 에피소드: run 안, 점수 순 상위 N
    chosen = sorted([e for e in eps if e['in_run']], key=lambda e: -e['score'])[:P.max_frames_eps]
    want, frame_plan = set(), []
    for e in chosen:
        for off in P.offsets:
            tq = e['tk'] + off
            if not len(L['t']):
                break
            j = int(np.argmin(np.abs(L['t'] - tq)))
            st = int(L['stamp'][j])
            if st:
                want.add(st)
            frame_plan.append((e, off, j, st))
    stats, kept, cam_delay, proc_lat, n_img = None, {}, np.zeros(0), np.zeros(0), 0
    vision = None
    try:
        vision = Vision(lane_p, S['info'])
        lane_stamp_t = {int(s): float(t) for s, t in zip(L['stamp'], L['t'] + S['t0_ns'] * 1e-9) if s}
        print(f'[{name}] 영상 훑는 중 (stride {P.stride})...', flush=True)
        stats, kept, cam_delay, proc_lat, n_img = image_pass(bagdir, vision, want, P.stride, lane_stamp_t)
    except Exception as ex:      # noqa: BLE001
        print(f'[{name}] 영상 처리 실패: {ex}', file=sys.stderr)
    if stats is not None:
        stats['t'] = (stats['t'] - S['t0_ns']) * 1e-9      # bag 시작 기준 s (lane/auto와 같은 축)
    for e in eps:
        classify(e, S, C, stats, P)

    bag_out = outdir / name
    bag_out.mkdir(parents=True, exist_ok=True)
    frames = []
    for e, off, j, st in frame_plan:
        r = kept.get(st)
        if r is None:
            continue
        row = {k: L[k][j] for k in ('valid', 'lat', 'look', 'conf', 'lines', 'branch', 'curv')}
        steer = float(interp_at(A['t'], A['steer'], L['t'][j])) if len(A['t']) else math.nan
        label = '%s %s  t_bag=%.2f  t_run=%.2f  offset=%+.1fs' % (name, e['id'], L['t'][j], L['t'][j] - rw[0], off)
        img = render_panel(r, vision, row, steer, label, C)
        p = bag_out / ('%s_%+.1fs.png' % (e['id'], off))
        cv2.imwrite(str(p), img)
        frames.append((e['id'], off, str(p)))
    # 에피소드별 BEV만 모은 한 장
    for e in chosen:
        tiles = []
        for e2, off, j, st in frame_plan:
            if e2 is e and st in kept and 'bev' in kept[st]:
                r = kept[st]
                b = r['bev'].copy()
                b = color_overlay(b, r['wide'], (255, 120, 0), 0.35)
                b[r['white']] = (0, 255, 255)
                b[r['yellow']] = (0, 128, 255)
                u, v = vision.bev.cm_to_px(L['look'][j] * 100, L['lat'][j] * 100)
                if L['valid'][j]:
                    cv2.circle(b, (int(u), int(v)), 4, (0, 255, 0), -1)
                cv2.putText(b, '%+.1fs' % off, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                tiles.append(b)
        if tiles:
            cv2.imwrite(str(bag_out / ('%s_sheet_bev.png' % e['id'])), np.hstack(tiles))
    tl = plot_timeline(bag_out / 'timeline.png', name, S, eps, stats, rw, C, exp)
    return dict(name=name, dir=bagdir, S=S, rw=rw, eps=eps, C=C, lane_p=lane_p, drive_p=drive_p, ctrl_p=ctrl_p,
                ypath=ypath, gitnote=gitnote, stats=stats, cam_delay=cam_delay, proc_lat=proc_lat, n_img=n_img,
                pp_err=pp_err, frames=frames, timeline=tl, chosen=[e['id'] for e in chosen])


def cross_match(runs, P):
    """에피소드마다 직전 조향 조각이 다른 run(같은 run 포함) 어디와 닮았는지."""
    rows = []
    for R in runs:
        for e in R['eps']:
            if not e['in_run']:
                continue
            sig = signature(R['S'], e['t0'], P)
            for R2 in runs:
                if R2 is R:
                    continue
                tm, c = best_match(sig, R2['S'], R2['rw'])
                if not np.isfinite(tm):
                    continue
                t_hit = tm + P.sig_pre_s          # 일치 구간에서 이탈 시점에 해당하는 시각
                near = [x for x in R2['eps'] if x['in_run'] and abs(x['t0'] - t_hit) <= P.same_place_s]
                rows.append(dict(src=R['name'], ep=e['id'], src_t_run=e['t_run'], dst=R2['name'],
                                 dst_t_run=t_hit - R2['rw'][0], corr=c,
                                 dst_ep=','.join(x['id'] for x in near) or '-'))
    # 같은 run 안 반복 (바퀴 수가 여러 번이면)
    for R in runs:
        es = [e for e in R['eps'] if e['in_run']]
        for a in range(len(es)):
            for b in range(a + 1, len(es)):
                if es[b]['t0'] - es[a]['t0'] < 5:
                    continue
                c = norm_corr(signature(R['S'], es[a]['t0'], P), signature(R['S'], es[b]['t0'], P))
                rows.append(dict(src=R['name'], ep=es[a]['id'], src_t_run=es[a]['t_run'], dst=R['name'] + '(같은 run)',
                                 dst_t_run=es[b]['t_run'], corr=c, dst_ep=es[b]['id']))
    return rows


def write_outputs(outdir, runs, matches, P):
    cols = ['bag', 'id', 'in_run', 't_bag', 't_run', 'tk_run', 'dur', 'turn', 'n_invalid', 'n_low_conf', 'n_jump', 'n_big_lat',
            'n_branch', 'n_lines_change', 'min_conf', 'max_abs_lat', 'max_jump_m', 'lines_pre', 'lines_during',
            'lat_pre_end', 'lat_pre_absmax', 'valid_pre_frac', 'steer_pre_mean', 'sat_pre_frac', 'sat_to_loss_frac', 'thr_us_at',
            'glare_ratio', 'sat_bev_at', 'score', 'auto_tags']
    with open(outdir / 'events.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for R in runs:
            for e in R['eps']:
                w.writerow([R['name'], e['id'], int(e['in_run']), round(e['t0'], 3), round(e['t_run'], 3),
                            round(e['tk_run'], 3), round(e['dur'], 3), e['turn']] +
                           [e[k] if not isinstance(e[k], float) else round(e[k], 4) for k in cols[8:-1]] +
                           [' / '.join(e['auto_tags'])])
    with open(outdir / 'matches.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['src', 'ep', 'src_t_run', 'dst', 'dst_t_run', 'corr', 'dst_ep'])
        for m in matches:
            w.writerow([m['src'], m['ep'], round(m['src_t_run'], 2), m['dst'], round(m['dst_t_run'], 2),
                        round(m['corr'], 3) if np.isfinite(m['corr']) else '', m['dst_ep']])

    o = ['# 코너 이탈 bag 분석 (자동 생성, 읽기 전용)', '',
         '표기: [측정]=bag 값 그대로, [설정]=run yaml, [자동판정]=스크립트 규칙에 따른 추정(사실 아님).', '',
         '이벤트 기준: valid=False, confidence<%.2f, |Δlateral|>%.2f m(직전 유효값 대비), |lateral|>%.2f m, '
         'branch_count>=2. %.1f s 안에 붙은 것은 한 에피소드.' % (P.conf_thr, P.jump_m, P.lat_m, P.merge_s), '']
    for R in runs:
        S, rw, C = R['S'], R['rw'], R['C']
        L = S['lane']
        o.append('## ' + R['name'])
        o.append('- git/메모: `%s`' % (R['gitnote'].splitlines()[0] if R['gitnote'] else '(txt 없음)'))
        o.append('- [설정] throttle_us=%s speed_mps=%s curvature_slowdown=%s cruise=%s steer_gain=%s lookahead_m=%s '
                 'follow_line=%s' % (R['drive_p'].get('throttle_us'), R['drive_p'].get('speed_mps'),
                                     R['ctrl_p'].get('curvature_slowdown'), R['ctrl_p'].get('cruise_speed_mps'),
                                     R['ctrl_p'].get('steer_gain'), R['lane_p'].get('lookahead_m'),
                                     R['lane_p'].get('follow_line')))
        o.append('- [측정] 주행 구간 (스로틀>중립): bag %.2f~%.2f s (%.1f s). lane %d개, 유효 %.1f%%' % (
            rw[0], rw[1], rw[1] - rw[0], len(L['t']), 100 * L['valid'].mean() if len(L['t']) else 0))
        lp, lc = lap_period(S, rw)
        o.append('- [측정] 조향 자기상관 최대: 지연 %s s, 상관 %s (0.6 이상이면 같은 패턴 반복 = 여러 바퀴 가능성)' % (
            fmt(lp, '%.1f'), fmt(lc, '%.2f')))
        if len(R['cam_delay']):
            cd = R['cam_delay']
            o.append('- [측정] 영상 수신시각-헤더 stamp: 중앙 %.3f s (5~95%%: %.3f~%.3f). 시계 기준이 같은지는 미확인' % (
                np.median(cd), np.percentile(cd, 5), np.percentile(cd, 95)))
        if len(R['proc_lat']):
            pl = R['proc_lat']
            o.append('- [측정] 영상 수신->같은 stamp의 lane 수신: 중앙 %.3f s, 95%% %.3f s (같은 시계, 처리 지연)' % (
                np.median(pl), np.percentile(pl, 95)))
        pe = R['pp_err'][np.isfinite(R['pp_err'])]
        if len(pe):
            o.append('- [측정] drive_auto 조향 vs lane으로 다시 계산한 퓨어 퍼슛: |차이| 중앙 %.3f rad, 95%% %.3f rad '
                     '(작으면 controller는 식대로 반응, 크면 코드/파라미터가 다름)' % (np.median(pe), np.percentile(pe, 95)))
        A = S['auto']
        m = (A['t'] >= rw[0]) & (A['t'] <= rw[1])
        if m.any():
            o.append('- [측정] 주행 중 조향 포화(|steer|>=97%% max) 비율 %.1f%%' % (
                100 * (np.abs(A['steer'][m]) >= 0.97 * C['max_steer_rad']).mean()))
        o.append('- 영상 %d장, 통계는 %d장마다. 타임라인: `%s`' % (R['n_img'], P.stride,
                                                       R['dir'].name + '/timeline.png' if R['timeline'] else '(matplotlib 없음)'))
        o.append('')
        o.append('| id | t_run s | 끊김 t_run | 길이 s | 회전 | invalid | 점프 | max|lat| | 최소 conf | lines 전->중 | 포화 직전/시작~끊김 | 직전 |lat| | 밝기배 | 자동판정 |')
        o.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for e in R['eps']:
            if not e['in_run']:
                continue
            o.append('| %s | %.2f | %.2f | %.2f | %s | %d | %d | %s | %.2f | %s->%s | %s | %s | %s | %s |' % (
                e['id'], e['t_run'], e['tk_run'], e['dur'], e['turn'], e['n_invalid'], e['n_jump'], fmt(e['max_abs_lat']),
                e['min_conf'], fmt(e['lines_pre'], '%.0f'), fmt(e['lines_during'], '%.0f'),
                fmt(e['sat_pre_frac'], '%.2f') + '/' + fmt(e['sat_to_loss_frac'], '%.2f'), fmt(e['lat_pre_absmax']), fmt(e['glare_ratio'], '%.1f'),
                '; '.join(e['auto_tags'])))
        n_out = sum(1 for e in R['eps'] if not e['in_run'])
        if n_out:
            o.append('\n(주행 구간 밖 에피소드 %d개는 events.csv에만)' % n_out)
        if R['frames']:
            o.append('\n프레임 (점수 상위 %s): `%s/<id>_<offset>.png`, BEV 모음 `<id>_sheet_bev.png`' % (
                ','.join(R['chosen']), R['dir'].name))
        o.append('')
    o.append('## 같은 위치 대응 (직전 %.0f s + 이후 %.0f s 조향 조각 상관)' % (P.sig_pre_s, P.sig_post_s))
    o.append('상관 0.8 이상 + 상대 run 같은 자리(±%.1f s)에 에피소드가 있으면 "같은 자리에서 반복" 근거. [측정+추정]' % P.same_place_s)
    o.append('')
    o.append('| 기준 | ep | t_run | 상대 | 상대 t_run | 상관 | 상대 에피소드 |')
    o.append('|---|---|---|---|---|---|---|')
    for mm in matches:
        o.append('| %s | %s | %.1f | %s | %.1f | %s | %s |' % (mm['src'], mm['ep'], mm['src_t_run'], mm['dst'],
                                                            mm['dst_t_run'], fmt(mm['corr'], '%.2f'), mm['dst_ep']))
    o.append('')
    o.append('비교 그림: `compare_steer.png` (주행 시작 기준 조향, 빨강=에피소드)')
    o.append('')
    o.append('BEV 색: 노랑=흰선 마스크, 주황=노란선 마스크, 파랑 반투명=밝은데 선보다 넓은 곳(반사/눈부심 후보), '
             '초록 점=기록된 미리보기 점(lateral_m), 빨강 X=valid False, 아래 흰 세로선=차 중심, 회색=바퀴(±8.7 cm, CAD 대략).')
    o.append('마스크/BEV는 run yaml로 오프라인 재계산 (f71154f line_mask 규칙). 차 위 코드 버전과 다르면 조금 다를 수 있음.')
    (outdir / 'summary.md').write_text('\n'.join(o) + '\n')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root', help='bag들이 있는 폴더 (예: ~/tt02_bags/1014)')
    ap.add_argument('--bags', nargs='+', required=True)
    ap.add_argument('--ref', default=None, help='기준 bag (표 순서 맨 앞)')
    ap.add_argument('--out', default=None, help='결과 폴더 (기본 <root>/analysis)')
    ap.add_argument('--stride', type=int, default=2, help='밝기 통계를 몇 장마다 계산할지')
    ap.add_argument('--conf-thr', type=float, default=0.5)
    ap.add_argument('--jump-m', type=float, default=0.06)
    ap.add_argument('--lat-m', type=float, default=0.15)
    ap.add_argument('--merge-s', type=float, default=0.7)
    ap.add_argument('--pre-s', type=float, default=1.5, help='이탈 직전 창 (포화/횡오차 판정)')
    ap.add_argument('--sig-pre-s', type=float, default=4.0)
    ap.add_argument('--sig-post-s', type=float, default=1.0)
    ap.add_argument('--same-place-s', type=float, default=1.5)
    ap.add_argument('--glare-ratio', type=float, default=2.0)
    ap.add_argument('--max-frames-eps', type=int, default=6, help='bag마다 프레임 뽑을 에피소드 수')
    ap.add_argument('--offsets', type=float, nargs='+', default=[-1.5, -0.8, -0.3, 0.0, 0.3, 0.8])
    a = ap.parse_args(argv)
    return a


def main(argv=None):
    P = parse_args(argv)
    root = Path(P.root).expanduser()
    outdir = Path(P.out).expanduser() if P.out else root / 'analysis'
    outdir.mkdir(parents=True, exist_ok=True)
    names = list(P.bags)
    if P.ref and P.ref in names:
        names.remove(P.ref)
        names.insert(0, P.ref)
    runs = []
    for n in names:
        d = root / n
        if not d.is_dir():
            print(f'bag 폴더 없음: {d}', file=sys.stderr)
            continue
        runs.append(analyze_bag(d, outdir, P))
    if not runs:
        return 1
    matches = cross_match(runs, P)
    plot_compare(outdir / 'compare_steer.png', runs, P.ref)
    write_outputs(outdir, runs, matches, P)
    print('완료:', outdir / 'summary.md')
    return 0


if __name__ == '__main__':
    sys.exit(main())
