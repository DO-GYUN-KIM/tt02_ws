import os
from glob import glob
from setuptools import setup

package_name = 'tt02_perception'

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
    description='Camera perception: BEV lane, scene (red zone, brightness, stop line, barrier, sign)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'lane_node = tt02_perception.lane_node:main',
            'scene_node = tt02_perception.scene_node:main',
        ],
    },
)
