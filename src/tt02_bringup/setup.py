import os
from glob import glob
from setuptools import setup

package_name = 'tt02_bringup'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),   # 12-04: __pycache__·.bak 이 같이 설치되며 빌드가 깨져서 launch 파일만
    (os.path.join('share', package_name, 'config'), [f for f in glob('config/*') if os.path.isfile(f) and '.bak' not in f and not f.endswith('.prev')]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Launch files and parameters',
    license='MIT',
    entry_points={
        'console_scripts': [
        ],
    },
)
