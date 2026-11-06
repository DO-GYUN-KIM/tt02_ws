import os
from glob import glob
from setuptools import setup

package_name = 'tt02_tools'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Calibration and measurement helpers (run on laptop or Jetson)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'bev_board = tt02_tools.bev_board:main',
            'bev_calib = tt02_tools.bev_calib:main',
            'hsv_tuner = tt02_tools.hsv_tuner:main',
            'mask_calib = tt02_tools.mask_calib:main',
            'lidar_view = tt02_tools.lidar_view:main',
            'view = tt02_tools.view:main',
        ],
    },
)
