import os
from glob import glob
from setuptools import setup

package_name = 'tt02_lidar'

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
    description='LiDAR processing: in-lane obstacle, tunnel walls',
    license='MIT',
    entry_points={
        'console_scripts': [
            'obstacle_node = tt02_lidar.obstacle_node:main',
            'wall_node = tt02_lidar.wall_node:main',
        ],
    },
)
