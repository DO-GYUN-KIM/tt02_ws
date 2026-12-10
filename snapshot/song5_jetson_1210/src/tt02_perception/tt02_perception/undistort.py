"""렌즈 왜곡 보정. lane_node와 tt02_tools bev_board가 같은 방식(새 카메라 행렬 = K)을 쓴다.

BEV 4점은 반드시 이 클래스로 보정한 이미지 좌표여야 한다.
"""
import cv2
import numpy as np
import yaml


class Undistorter:
    def __init__(self, K, D, width, height):
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.D = np.asarray(D, dtype=np.float64).ravel()
        self.size = (int(width), int(height))
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.D, None, self.K, self.size, cv2.CV_16SC2)

    @classmethod
    def from_camera_info(cls, msg):
        """K가 전부 0이면(미보정) None."""
        if not any(msg.k):
            return None
        return cls(msg.k, msg.d, msg.width, msg.height)

    @classmethod
    def from_yaml(cls, path):
        """camera_calibration이 저장한 ost.yaml 형식."""
        with open(path) as f:
            c = yaml.safe_load(f)
        return cls(c['camera_matrix']['data'], c['distortion_coefficients']['data'],
                   c['image_width'], c['image_height'])

    def fov_deg(self):
        w, h = self.size
        fx, fy = self.K[0, 0], self.K[1, 1]
        return np.degrees(2 * np.arctan(w / (2 * fx))), np.degrees(2 * np.arctan(h / (2 * fy)))

    def __call__(self, img):
        if (img.shape[1], img.shape[0]) != self.size:
            raise ValueError(f'보정 해상도 {self.size}와 영상 {img.shape[1]}x{img.shape[0]}가 다르다')
        return cv2.remap(img, self.map1, self.map2, cv2.INTER_LINEAR)
