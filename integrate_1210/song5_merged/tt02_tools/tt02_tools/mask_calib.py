"""주행 전 흰선/노란선 마스크 값 보정. 주행 중에는 돌지 않는다 (값만 lane_mask.yaml에 저장 -> launch가 tt02.yaml 위에 덮어 읽음).

사용 (차를 트랙 위에 두고, 화면에 흰선과 노란선이 둘 다 보이게):
    ros2 launch tt02_bringup tt02.launch.py auto:=false     # 카메라만 있으면 됨
    ros2 run tt02_tools mask_calib
      SPACE  3초 모으기 (여러 번 누르면 누적. 그 사이 차를 손으로 옮겨 직선/커브를 섞으면 좋음)
      c      모은 프레임 비우기
      s      제안 값 저장 (lane_mask.yaml)
      q/ESC  종료
    오프라인 확인: ros2 run tt02_tools mask_calib --bag ~/tt02_bags/1019/lane_corner_1337 --start 40 --sec 3

자동으로 값을 정하는 방법 (정답 라벨 없이 트랙 구조만 이용):
1. 얇고 주변보다 밝은 것(탑햇) = 선 후보. 문턱은 오츠(Otsu)로 선/바닥을 가른다
2. 선 후보에서 안쪽 픽셀만(가장자리는 매트 색이 섞임) 색을 본다. Lab b(노랑-파랑 축)를 매트 b 기준으로 빼서
   오츠로 흰/노랑 두 무리로 나눈다. 두 무리가 충분히 떨어져 있지 않으면 실패로 보고 저장하지 않는다
3. 각 무리의 HSV 분포(백분위)에 여유를 두어 기존 LineMask 파라미터(white_v_min 등)로 바꾼다
4. 모은 프레임에 현재 값/제안 값을 각각 돌려 LaneDetector의 valid, 틀 맞춤 비율을 나란히 보여 준다
"""
import argparse
import datetime
import os
import shutil
import subprocess
import time

import cv2
import numpy as np
import yaml
from tt02_perception.bev import Bev
from tt02_perception.lane_detect import LaneDetector
from tt02_perception.line_mask import LineMask
from tt02_perception.undistort import Undistorter

KEYS = ['tophat_min', 'white_v_min', 'white_s_max', 'yellow_h_range', 'yellow_s_min', 'yellow_v_min']
SRC_CONFIG = os.path.expanduser('~/tt02_ws/src/tt02_bringup/config')


def share_config():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('tt02_bringup'), 'config')
    except Exception:
        return SRC_CONFIG


def load_params():
    """tt02.yaml의 lane 파라미터 위에 기존 lane_mask.yaml을 덮은 값 (= 지금 주행 때 쓰는 값)."""
    d = share_config()
    p = yaml.safe_load(open(os.path.join(d, 'tt02.yaml')))
    lane = dict(p['lane']['ros__parameters'])
    cam = p.get('/camera/camera', {}).get('ros__parameters', {})
    mask_file = os.path.join(d, 'lane_mask.yaml')
    if not os.path.exists(mask_file):
        mask_file = os.path.join(SRC_CONFIG, 'lane_mask.yaml')   # 아직 빌드 전: src에 만들고 빌드하면 install로 링크됨
    if os.path.exists(mask_file):
        m = yaml.safe_load(open(mask_file)) or {}
        lane.update((m.get('lane') or {}).get('ros__parameters') or {})
    return lane, cam, mask_file


def make_mask(lane, ppc, values=None):
    v = {k: lane[k] for k in KEYS if k in lane}
    v.update(values or {})
    return LineMask(ppc, line_max_width_cm=lane.get('line_max_width_cm', 5.0),
                    tophat_min=v['tophat_min'], v_min=v['white_v_min'], s_max=v['white_s_max'],
                    yellow_h=tuple(v['yellow_h_range']), yellow_s_min=v['yellow_s_min'],
                    yellow_v_min=v['yellow_v_min'])


def otsu(values):
    """1차원 uint8 값 배열의 오츠 문턱."""
    t, _ = cv2.threshold(np.clip(values, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255,
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def pct(a, q):
    return float(np.percentile(a, q))


def propose(frames, valid, kernel):
    """BEV 프레임들 -> (제안 값 dict, 통계 dict) 또는 (None, 실패 이유)."""
    tops, hs, ss, vs, bs, lines, cores, bgs = [], [], [], [], [], [], [], []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        top = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, kernel)
        tops.append(top)
        hs.append(hsv[..., 0]); ss.append(hsv[..., 1]); vs.append(hsv[..., 2])
        bs.append(cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[..., 2].astype(np.int16) - 128)
    top_all = np.concatenate([t[valid] for t in tops])
    t_line = min(80.0, max(15.0, otsu(top_all[top_all > 5])))
    for top, v in zip(tops, vs):
        line = (top >= t_line) & valid
        core = cv2.erode(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # 매트 = 선 바로 옆 띠 (선은 매트 위에 있다). 화면 대부분이 밝은 바닥이어도 매트만 잡힌다
        u8 = line.astype(np.uint8)
        near = cv2.dilate(u8, np.ones((7, 7), np.uint8)) > 0
        ring = cv2.dilate(u8, np.ones((21, 21), np.uint8)) > 0
        bg = valid & ring & ~near
        lines.append(line); cores.append(core); bgs.append(bg)
    cat = lambda arrs, masks: np.concatenate([a[m] for a, m in zip(arrs, masks)])
    if sum(int(c.sum()) for c in cores) < 300:
        return None, '선 픽셀이 너무 적음 (화면에 선이 보이는지 확인)'
    b_ref = float(np.median(cat(bs, bgs)))
    v_bg = cat(vs, bgs)
    db, H, S, V, T = (cat(bs, cores) - b_ref, cat(hs, cores), cat(ss, cores), cat(vs, cores), cat(tops, cores))
    split = otsu(db + 128) - 128
    yel = db > split
    n_y, n_w = int(yel.sum()), int((~yel).sum())
    stats = dict(frames=len(frames), line_px=n_w + n_y, white_px=n_w, yellow_px=n_y, tophat_otsu=round(t_line, 1),
                 mat_v_med=round(float(np.median(v_bg)), 1), mat_b=round(b_ref, 1), b_split=round(split, 1))
    if min(n_y, n_w) < 0.05 * (n_y + n_w):
        return None, '흰선과 노란선이 둘 다 보여야 함 (흰 %d px, 노랑 %d px)' % (n_w, n_y)
    gap = float(np.median(db[yel]) - np.median(db[~yel]))
    stats['b_gap'] = round(gap, 1)
    if gap < 10:
        return None, '흰/노랑 색 차이가 너무 작음 (b 차 %.1f < 10). 조명/카메라 화이트밸런스 확인' % gap
    Hy, Sy, Vy = H[yel], S[yel], V[yel]
    Sw, Vw = S[~yel], V[~yel]
    # 문턱은 "선 최소값 바로 아래"가 아니라 바탕과 선의 가운데쯤에 둔다. 몇 초 데이터에 딱 맞추면
    # 주행 중 밝기가 조금만 바뀌어도 선을 놓친다 (10-19 bag: 같은 흰선 V가 99~205로 출렁임)
    bg_v95 = pct(v_bg, 95)
    mid_v = lambda line_v: bg_v95 + 0.35 * max(0.0, pct(line_v, 5) - bg_v95)
    top_bg = cat(tops, bgs)
    s_w99, s_y5 = pct(Sw, 99), pct(Sy, 5)
    yellow_s_min = (s_w99 + s_y5) / 2                # 흰선 채도와 노란선 채도의 가운데
    new = {
        'tophat_min': int(round(max(pct(top_bg, 99.5) + 5, min(t_line, 0.6 * pct(T, 5))))),
        'white_v_min': int(round(mid_v(Vw))),
        'white_s_max': int(round(min(120, max(yellow_s_min, s_w99 + 10)))),
        'yellow_h_range': [int(max(0, pct(Hy, 2) - 5)), int(min(180, pct(Hy, 98) + 5))],
        'yellow_s_min': int(round(yellow_s_min)),
        'yellow_v_min': int(round(mid_v(Vy))),
    }
    stats.update(mat_V_p95=int(bg_v95), mat_tophat_p99_5=int(pct(top_bg, 99.5)))
    stats.update(white_V_p2_50=[int(pct(Vw, 2)), int(pct(Vw, 50))], white_S_p50_99=[int(pct(Sw, 50)), int(s_w99)],
                 yellow_V_p2_50=[int(pct(Vy, 2)), int(pct(Vy, 50))], yellow_S_p5_50=[int(s_y5), int(pct(Sy, 50))],
                 yellow_H_p2_98=[int(pct(Hy, 2)), int(pct(Hy, 98))])
    return new, stats


def evaluate(frames, mask, bev, lane):
    """프레임들에 마스크 + LaneDetector를 돌려 (valid 비율, 틀 맞춤 비율, 프레임당 흰/노랑 px)."""
    det = LaneDetector(bev, n_windows=lane.get('n_windows', 10), win_half_cm=lane.get('window_half_width_cm', 6.0),
                       lookahead_m=lane.get('lookahead_m', 0.5), line_gap_cm=lane.get('line_gap_cm', 30.0),
                       yellow_gap_cm=lane.get('yellow_gap_cm', 20.0), fit_tol_cm=lane.get('fit_tol_cm', 4.0),
                       fit_min_margin=lane.get('fit_min_margin', 0.4), follow_line=lane.get('follow_line', 'auto'))
    ok = fit = wpx = ypx = 0
    for f in frames:
        w, y = mask.split(f)
        r = det(w, 0, y)
        ok += r.valid; fit += r.fit_ok
        wpx += int((w > 0).sum()); ypx += int((y > 0).sum())
    n = max(1, len(frames))
    return ok / n, fit / n, wpx // n, ypx // n


def overlay(f, mask):
    out = f.copy()
    w, y = mask.split(f)
    out[w > 0] = (0, 255, 255)
    out[y > 0] = (0, 128, 255)
    return out


def camera_warnings(cam):
    """카메라가 자동 노출/자동 화이트밸런스면 주행 중 밝기가 바뀌어 보정 값이 어긋날 수 있다 (읽기만 함)."""
    dev = cam.get('video_device', '/dev/video0')
    try:
        out = subprocess.run(['v4l2-ctl', '-d', dev, '-C', 'auto_exposure,white_balance_automatic,brightness'],
                             capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return []
    c = dict(line.split(':', 1) for line in out.splitlines() if ':' in line)
    c = {k.strip(): v.strip() for k, v in c.items()}
    warn = []
    if c.get('auto_exposure') not in (None, '1'):
        warn.append('자동 노출 켜짐 (auto_exposure=%s): 밝은 바닥/검은 매트를 볼 때마다 밝기가 바뀜' % c['auto_exposure'])
    if c.get('white_balance_automatic') == '1':
        warn.append('자동 화이트밸런스 켜짐: 노랑/흰 색감이 장면 따라 바뀜')
    if c.get('brightness') not in (None, '0'):
        warn.append('brightness=%s (기본 0): 검정이 회색으로 떠서 대비가 줄어듦' % c['brightness'])
    return warn


def save(path, new, stats):
    if os.path.exists(path):
        shutil.copy(path, path + '.prev')
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    lines = ['# mask_calib 자동 생성 (%s). tt02.yaml의 lane 값 위에 덮어 쓴다. 직전 파일은 lane_mask.yaml.prev' % now,
             '# 통계: ' + ', '.join('%s=%s' % kv for kv in stats.items()),
             'lane:', '  ros__parameters:']
    lines += ['    %s: %s' % (k, new[k]) for k in KEYS]
    real = os.path.realpath(path)
    with open(real, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return real


def report(cur_eval, new_eval, new, lane, stats):
    print('\n--- 제안 (%d 프레임) ---' % stats['frames'])
    print('통계:', stats)
    print('%-16s %-12s %-12s' % ('', '현재', '제안'))
    for k in KEYS:
        print('%-16s %-12s %-12s' % (k, lane.get(k), new[k]))
    for name, (ok, fit, w, y) in (('현재', cur_eval), ('제안', new_eval)):
        print('%s: valid %3.0f%%  틀 맞춤 %3.0f%%  프레임당 흰 %5d px  노랑 %5d px' % (name, ok * 100, fit * 100, w, y))


class Calib:
    def __init__(self):
        self.lane, self.cam, self.mask_file = load_params()
        src, dst = self.lane['bev_src_px'], self.lane['bev_dst_cm']
        self.bev = Bev(np.reshape(src, (4, 2)).tolist(), np.reshape(dst, (4, 2)).tolist(), self.lane['px_per_cm'])
        ppc = self.bev.ppc
        self.cur = make_mask(self.lane, ppc)
        k = self.cur.kernel
        self.kernel = k
        full = np.full((480, 640), 255, np.uint8)   # 카메라 해상도 (tt02.yaml camera 640x480)
        self.valid = cv2.erode(self.bev.warp(full), np.ones((9, 9), np.uint8)) > 0
        self.und = None
        self.frames = []
        self.new = None
        self.stats = None

    def set_info(self, msg):
        if self.und is None:
            self.und = Undistorter.from_camera_info(msg) or False

    def to_bev(self, rgb_msg_img):
        img = rgb_msg_img
        if self.und:
            img = self.und(img)
        return self.bev.warp(img)

    def compute(self):
        self.new, self.stats = propose(self.frames, self.valid, self.kernel)
        if self.new is None:
            print('\n실패:', self.stats)
            return
        newmask = make_mask(self.lane, self.bev.ppc, self.new)
        report(evaluate(self.frames, self.cur, self.bev, self.lane),
               evaluate(self.frames, newmask, self.bev, self.lane), self.new, self.lane, self.stats)
        print('s 를 누르면 저장 ->', self.mask_file)

    def panel(self, f, status):
        tiles = [f, overlay(f, self.cur)]
        tiles.append(overlay(f, make_mask(self.lane, self.bev.ppc, self.new)) if self.new else np.zeros_like(f))
        for t, name in zip(tiles, ('BEV', 'current', 'proposed')):
            cv2.putText(t, name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        out = np.hstack(tiles)
        out = cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(out, status, (8, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return out


def read_bag(path, start_s, sec):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=''), rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    r.set_filter(rosbag2_py.StorageFilter(topics=['/camera/image_raw', '/camera/camera_info']))
    t0 = None
    while r.has_next():
        topic, data, t = r.read_next()
        t0 = t if t0 is None else t0
        rel = (t - t0) / 1e9
        if rel > start_s + sec:
            break
        msg = deserialize_message(data, get_message(types[topic]))
        if topic == '/camera/camera_info':
            yield 'info', msg
        elif rel >= start_s:
            yield 'image', msg


def msg_to_bgr(m):
    img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
    return np.ascontiguousarray(img[..., ::-1] if m.encoding == 'rgb8' else img)


def run_bag(args, c):
    for kind, m in read_bag(os.path.expanduser(args.bag), args.start, args.sec):
        if kind == 'info':
            c.set_info(m)
        elif c.und is not None:
            c.frames.append(c.to_bev(msg_to_bgr(m)))
    print('bag 프레임 %d개 (%.1f~%.1f s)' % (len(c.frames), args.start, args.start + args.sec))
    if not c.frames:
        return
    c.compute()
    out = os.path.join(os.getcwd(), 'mask_calib_preview.png')
    cv2.imwrite(out, c.panel(c.frames[len(c.frames) // 2].copy(), 'bag'))
    print('미리보기:', out)
    if args.save and c.new:
        print('저장:', save(c.mask_file, c.new, c.stats))


def run_live(c):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    rclpy.init()
    node = Node('mask_calib')
    latest = {}
    node.create_subscription(CameraInfo, 'camera/camera_info', c.set_info, 1)
    node.create_subscription(Image, 'camera/image_raw', lambda m: latest.__setitem__('img', m), 1)
    collect_until = 0.0
    last_stamp = None
    print('SPACE 3초 모으기 / c 비우기 / s 저장 / q 종료')
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            m = latest.get('img')
            if m is None or c.und is None:
                continue
            f = c.to_bev(msg_to_bgr(m))
            now = time.time()
            stamp = (m.header.stamp.sec, m.header.stamp.nanosec)
            if now < collect_until and stamp != last_stamp:
                c.frames.append(f.copy())
                if now + 0.04 >= collect_until:
                    c.compute()
            last_stamp = stamp
            status = 'collecting...' if now < collect_until else 'frames %d  [SPACE collect, c clear, s save, q quit]' % len(c.frames)
            cv2.imshow('mask_calib', c.panel(f, status))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break
            if key == ord(' '):
                collect_until = now + 3.0
            elif key == ord('c'):
                c.frames, c.new = [], None
                print('비움')
            elif key == ord('s'):
                if c.new:
                    print('저장:', save(c.mask_file, c.new, c.stats), '-> lane 노드를 다시 띄우면 적용')
                else:
                    print('저장할 제안 값이 없음 (먼저 SPACE)')
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    ap = argparse.ArgumentParser(description='주행 전 흰선/노란선 마스크 값 보정')
    ap.add_argument('--bag', help='라이브 대신 bag에서 프레임을 읽음 (화면 없이 미리보기 png 저장)')
    ap.add_argument('--start', type=float, default=0.0, help='bag 시작 시각 (s)')
    ap.add_argument('--sec', type=float, default=3.0, help='bag에서 모을 길이 (s)')
    ap.add_argument('--save', action='store_true', help='bag 모드에서 제안 값을 저장')
    args = ap.parse_args()
    c = Calib()
    for w in camera_warnings(c.cam):
        print('[카메라 주의]', w)
    if not os.path.exists(c.mask_file):
        print('[주의] %s 없음: 저장 후 colcon build 한 번 해야 launch가 읽음' % c.mask_file)
    if args.bag:
        run_bag(args, c)
    else:
        run_live(c)


if __name__ == '__main__':
    main()
