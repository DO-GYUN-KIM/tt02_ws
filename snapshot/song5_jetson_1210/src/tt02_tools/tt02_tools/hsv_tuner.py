"""HSV 임계값 트랙바 튜너. 사용: ros2 run tt02_tools hsv_tuner <image.png>"""
import sys
import cv2
import numpy as np


def main():
    img = cv2.imread(sys.argv[1])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cv2.namedWindow('hsv')
    for name, mx, init in [('H lo', 180, 0), ('H hi', 180, 180), ('S lo', 255, 0),
                           ('S hi', 255, 60), ('V lo', 255, 180), ('V hi', 255, 255)]:
        cv2.createTrackbar(name, 'hsv', init, mx, lambda *_: None)
    while True:
        g = [cv2.getTrackbarPos(n, 'hsv') for n in ['H lo', 'S lo', 'V lo', 'H hi', 'S hi', 'V hi']]
        mask = cv2.inRange(hsv, np.array(g[:3]), np.array(g[3:]))
        cv2.imshow('hsv', np.hstack([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        if cv2.waitKey(30) == 27:
            print('lo', g[:3], 'hi', g[3:])
            break
