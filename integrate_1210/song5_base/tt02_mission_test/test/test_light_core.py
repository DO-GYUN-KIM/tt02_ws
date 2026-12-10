"""앞면(오른쪽) 불 색만 고르는지: 왼쪽 옆면 빨강 + 오른쪽 앞면 초록 -> green, 반대 -> red"""
import numpy as np
import cv2
from tt02_mission_test.light_core import front_color


def lamp_img(left, right):
    im = np.full((120, 100, 3), 30, np.uint8)
    col = {'red': (0, 0, 255), 'green': (0, 255, 0)}
    cv2.circle(im, (25, 30), 8, col[left], -1)
    cv2.circle(im, (70, 90), 10, col[right], -1)
    return im


def test_front_is_right():
    assert front_color(lamp_img('red', 'green'), (0, 0, 100, 120))[0] == 'green'
    assert front_color(lamp_img('green', 'red'), (0, 0, 100, 120))[0] == 'red'


def test_no_lamp():
    assert front_color(np.full((50, 30, 3), 30, np.uint8), (0, 0, 30, 50))[0] is None
