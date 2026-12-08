"""BEV 보정(수동): 직선 차로 사진에서 4점을 클릭하고, 그 점들의 지면 좌표(cm)를 입력한다.
체커보드가 있으면 bev_board가 더 정확하다. 사진은 왜곡 보정된 영상이어야 한다(lane_node가 보정 후 warp).

사용: ros2 run tt02_tools bev_calib <image.png>
권장 4점: 가까운/먼 거리에서 두 흰선 위의 점 (흰선 간격 30 cm, 거리는 줄자로 측정)
"""
import sys
import cv2

pts = []


def on_click(event, x, y, *_):
    if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append([x, y])
        print(f'point {len(pts)}: ({x}, {y})')


def main():
    img = cv2.imread(sys.argv[1])
    cv2.namedWindow('bev_calib')
    cv2.setMouseCallback('bev_calib', on_click)
    while len(pts) < 4:
        vis = img.copy()
        for p in pts:
            cv2.circle(vis, tuple(p), 5, (0, 0, 255), -1)
        cv2.imshow('bev_calib', vis)
        if cv2.waitKey(30) == 27:
            return
    dst = []
    for i in range(4):
        x, y = input(f'point {i + 1} 지면 좌표 x_cm(전방) y_cm(좌측): ').split()
        dst += [float(x), float(y)]
    src = [v for p in pts for v in p]
    print('\n# config/tt02.yaml lane 섹션에 붙여 넣기')
    print(f'    bev_src_px: {[float(v) for v in src]}')
    print(f'    bev_dst_cm: {dst}')
