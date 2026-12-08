"""체커보드로 BEV 보정. 카메라를 최종 위치에 고정한 뒤 실행한다.

1) 차를 평평한 바닥에 두고, 체커보드를 차 앞 바닥에 평평하게 놓는다
   (보드 가장자리를 차량 전방축과 나란히, 가능하면 좌우 중앙).
2) 원점(앞바퀴 축 중심을 지면에 내린 점)에서 가장 가까운 내부 코너 줄까지 전방 거리를 잰다.
3) 실행:
   ros2 run tt02_tools bev_board --calib <ost.yaml> --pattern 8x6 --square-mm 25 \
       --x-near-cm 30 [--y-center-cm 0] [--image frame.png]
   --image가 없으면 /camera/image_raw에서 한 장 받는다.
출력값을 config/tt02.yaml lane 섹션에 붙여 넣고, 저장된 bev_check.png에서 칸이 정사각형인지 확인한다.
"""
import argparse
import sys

import cv2
import numpy as np
from tt02_perception.bev import Bev
from tt02_perception.undistort import Undistorter


def grab_frame(topic):
    import rclpy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node('bev_board_grab')
    got = []
    node.create_subscription(Image, topic, lambda m: got.append(m), 1)
    for _ in range(100):                      # 최대 약 10초
        rclpy.spin_once(node, timeout_sec=0.1)
        if got:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        sys.exit(f'{topic}에서 영상을 받지 못했다 (카메라 실행, ROS_DOMAIN_ID 확인)')
    return CvBridge().imgmsg_to_cv2(got[-1], 'bgr8')


def corner_grid(corners, cols, rows):
    """코너를 [가까운→먼 줄][영상 왼쪽→오른쪽] 순서의 격자로 정렬한다."""
    g = corners.reshape(rows, cols, 2)
    a1 = g[0, -1] - g[0, 0]
    if abs(a1[1]) > abs(a1[0]):               # 열 방향이 영상 세로 → 보드가 90° 돌아감
        g = g.transpose(1, 0, 2)
    if g[-1, :, 1].mean() > g[0, :, 1].mean():  # 첫 줄이 가장 아래(가까움)가 되게
        g = g[::-1]
    if g[:, -1, 0].mean() < g[:, 0, 0].mean():  # 왼쪽→오른쪽
        g = g[:, ::-1]
    return np.ascontiguousarray(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True, help='camera_calibration ost.yaml')
    ap.add_argument('--pattern', default='8x6', help='내부 코너 수 가로x세로')
    ap.add_argument('--square-mm', type=float, required=True, help='칸 한 변 실측값')
    ap.add_argument('--x-near-cm', type=float, required=True, help='원점→가장 가까운 내부 코너 줄 전방 거리')
    ap.add_argument('--y-center-cm', type=float, default=0.0, help='보드 중심 좌우 위치 (좌측 +)')
    ap.add_argument('--image', help='영상 파일. 없으면 토픽에서 받음')
    ap.add_argument('--topic', default='/camera/image_raw')
    ap.add_argument('--px-per-cm', type=float, default=1.0)
    ap.add_argument('--out', default='bev_check.png')
    a = ap.parse_args()

    cols, rows = (int(v) for v in a.pattern.lower().split('x'))
    und = Undistorter.from_yaml(a.calib)
    raw = cv2.imread(a.image) if a.image else grab_frame(a.topic)
    if raw is None:
        sys.exit(f'영상을 읽지 못했다: {a.image}')
    img = und(raw)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
    if not ok:
        cv2.imwrite('bev_board_fail.png', img)
        sys.exit('체커보드 코너를 찾지 못했다 (bev_board_fail.png 확인: 보드 전체가 보이는지, 반사/그림자)')
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    g = corner_grid(corners, cols, rows)
    n_depth, n_lat = g.shape[:2]

    sq = a.square_mm / 10.0
    i, j = np.mgrid[0:n_depth, 0:n_lat]
    gx = a.x_near_cm + i * sq
    gy = a.y_center_cm + ((n_lat - 1) / 2.0 - j) * sq      # 영상 왼쪽 = 차량 좌측(+y)
    src = g.reshape(-1, 2).astype(np.float32)
    dst = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)

    # 전체 코너로 호모그래피를 맞추고, 바깥 4코너를 그 모델로 다시 투영해 4점으로 넘긴다
    H, _ = cv2.findHomography(dst, src)
    err = np.linalg.norm(cv2.perspectiveTransform(dst[None], H)[0] - src, axis=1)
    quad_dst = dst[[0, n_lat - 1, len(dst) - n_lat, len(dst) - 1]]
    quad_src = cv2.perspectiveTransform(quad_dst[None], H)[0]

    print(f'왜곡 보정 후 화각: HFOV {und.fov_deg()[0]:.1f}°, VFOV {und.fov_deg()[1]:.1f}°')
    print(f'코너 {len(src)}개, 호모그래피 잔차 평균 {err.mean():.2f} px / 최대 {err.max():.2f} px')
    print(f'보드 범위: 전방 {gx.min():.1f}~{gx.max():.1f} cm, 좌우 {gy.min():.1f}~{gy.max():.1f} cm')
    print('\n# config/tt02.yaml lane 섹션에 붙여 넣기')
    print(f'    bev_src_px: {[round(float(v), 2) for v in quad_src.ravel()]}')
    print(f'    bev_dst_cm: {[round(float(v), 2) for v in quad_dst.ravel()]}')
    print(f'    px_per_cm: {a.px_per_cm}')

    bev = Bev(quad_src.tolist(), quad_dst.tolist(), a.px_per_cm)
    vis = bev.warp(img)
    for x, y in dst:
        u, v = bev.cm_to_px(x, y)
        cv2.circle(vis, (int(u), int(v)), 2, (0, 0, 255), -1)
    cv2.imwrite(a.out, vis)
    print(f'\n검증 이미지: {a.out} (빨간 점이 체커보드 코너에 정확히 겹치고 칸이 정사각형이어야 한다)')


if __name__ == '__main__':
    main()
