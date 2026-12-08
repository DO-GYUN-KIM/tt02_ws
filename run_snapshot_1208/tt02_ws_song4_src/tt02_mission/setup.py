import os
from glob import glob
from setuptools import setup

package_name = 'tt02_mission'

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
    description='Course-order mission state machine',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_node = tt02_mission.mission_node:main',
        ],
    },
)
