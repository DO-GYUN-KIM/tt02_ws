import os
from glob import glob
from setuptools import setup

package_name = 'tt02_drive'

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
    description='Ackermann command -> steering PWM (Jetson) + throttle (PCA9685), with mux and watchdog',
    license='MIT',
    entry_points={
        'console_scripts': [
            'drive_node = tt02_drive.drive_node:main',
            'encoder_node = tt02_drive.encoder_node:main',
            'cmd_mux_node = tt02_drive.cmd_mux_node:main',
            'teleop_key = tt02_drive.teleop_key:main',
            'teleop_us = tt02_drive.teleop_us:main',
        ],
    },
)
