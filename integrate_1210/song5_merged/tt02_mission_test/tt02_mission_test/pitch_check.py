"""그날 카메라 pitch 확인 (12-06, 도균 "세 가지 적용해" 중 3번). 줄자 없이 녹화 하나로.

방법: 직선에서 흰 가로선(서행선·자유속도 선 등)을 지나가며 녹화 -> 장면마다 선까지 카메라 거리와 odom 이동량을 비교.
      맞는 pitch 면 '카메라 거리 + 이동 거리' 가 일정함 (stop_line.fit_pitch). 날짜별 21.0/21.1/23.0° 로 달랐음 [계산 12-06].
사용 (Jetson 또는 학교컴, pip install rosbags):
  ros2 run tt02_mission_test pitch_check <bag 폴더> [--pose pose.csv] [--vehicle vehicle.yaml]
  bag 에 /odom(lidar_odom) 이 있으면 그것을 씀. 없으면 --pose 로 CSV(t,x,y,yaw; t = bag 시각 s) 를 줌.
  필요한 토픽: /camera/image_raw/compressed, /camera/camera_info
출력: 맞춘 pitch, 패스별 pitch, 잔차 cm, 지금 vehicle.yaml 값과 차이. vehicle.yaml 은 고치지 않음 (사람이 확인 후).
"""
import argparse
import math
import sys

import numpy as np

from .stop_line import cross_line, fit_pitch, row_of_x, split_passes


def read_bag(path, img_topic, info_topic, odom_topic, step):
    from rosbags.highlevel import AnyReader
    from pathlib import Path
    imgs, K, D, odom = [], None, None, []
    with AnyReader([Path(path)]) as r:
        cons = [c for c in r.connections if c.topic in (img_topic, info_topic, odom_topic)]
        k = 0
        for c, t, raw in r.messages(connections=cons):
            m = r.deserialize(raw, c.msgtype); ts = t * 1e-9
            if c.topic == info_topic and K is None:
                K = np.array(m.k, float).reshape(3, 3); D = np.array(m.d, float)
            elif c.topic == img_topic:
                k += 1
                if k % step == 0:
                    imgs.append((ts, bytes(m.data)))
            elif c.topic == odom_topic:
                q = m.pose.pose.orientation
                odom.append((ts, m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w)))
    return imgs, K, D, np.array(odom)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('bag'); ap.add_argument('--pose'); ap.add_argument('--vehicle')
    ap.add_argument('--img', default='/camera/image_raw/compressed'); ap.add_argument('--info', default='/camera/camera_info')
    ap.add_argument('--odom', default='/odom'); ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--roi_row', type=int, default=180)
    a = ap.parse_args(argv)
    import cv2
    from tt02_common.vehicle import load_yaml
    from tt02_lane_follow import park_vision
    veh = load_yaml(a.vehicle)
    imgs, K, D, odom = read_bag(a.bag, a.img, a.info, a.odom, a.step)
    if a.pose:
        odom = np.loadtxt(a.pose, delimiter=',', comments='#')
    if K is None or len(imgs) == 0 or len(odom) < 2:
        print(f'자료 부족: 영상 {len(imgs)}장, camera_info {"있음" if K is not None else "없음"}, 자세 {len(odom)}개'); return 1
    T = odom[:, 0]
    def pose(t):
        i = int(np.clip(np.searchsorted(T, t), 1, len(T) - 1)); j = i - 1 if t - T[i - 1] < T[i] - t else i
        return odom[j, 1:4]
    ground = lambda u, v: park_vision.ground_xy(K, veh, u, v)
    t, x, yr, s = [], [], [], []
    acc, prev = 0.0, None
    for ts, data in imgs:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        P = park_vision.white_ground_points(bgr, K, D, ground, a.roi_row)
        L = cross_line(P)
        p = pose(ts); p0 = pose(ts - 0.2)
        if prev is not None:
            acc += (p[0] - prev[0]) * math.cos(p[2]) + (p[1] - prev[1]) * math.sin(p[2])
        prev = p
        d = math.atan2(math.sin(p[2] - p0[2]), math.cos(p[2] - p0[2])) / 0.2
        t.append(ts); x.append(L['x'] if L else np.nan); yr.append(d); s.append(acc)
    t, x, yr, s = map(np.array, (t, x, yr, s))
    passes = split_passes(t, x, yr, s)
    if not passes:
        print('직선에서 흰 가로선을 다가간 구간을 못 찾음'); return 1
    fy, cy = K[1, 1], K[1, 2]
    data = [(row_of_x(x[ix], veh.cam_pitch_deg, fy, cy, veh.cam_h, veh.cam_x), s[ix] - s[ix[0]]) for ix in passes]
    r = fit_pitch(data, fy, cy, veh.cam_h, veh.cam_x)
    print(f'패스 {r["passes"]}개, 장면 {r["n"]}장')
    print(f'맞춘 pitch {r["pitch"]:.2f}° (vehicle.yaml {veh.cam_pitch_deg:.2f}°, 차이 {r["pitch"] - veh.cam_pitch_deg:+.2f}°), 잔차 {r["rms_cm"]:.1f} cm')
    print('패스별 pitch: ' + ', '.join(f'{p:.2f}' for p in r['per_pass']))
    print('vehicle.yaml cam_pitch_deg 는 자동으로 고치지 않음. 패스별 값이 1° 안에서 모이면 바꿀지 정함.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
