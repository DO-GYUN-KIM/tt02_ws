"""전체 실행. 센서 드라이버는 외부 패키지(sllidar_ros2, usb_cam)를 쓴다.

예) ros2 launch tt02_bringup tt02.launch.py            # 전체
    ros2 launch tt02_bringup tt02.launch.py auto:=false  # 센서+drive+텔레옵만
"""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'tt02.yaml')
    auto = LaunchConfiguration('auto')

    lidar = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
        get_package_share_directory('sllidar_ros2'), 'launch', 'sllidar_c1_launch.py')))
    # USB 카메라 (Jetson에 ros-jazzy-usb-cam 설치 확인, 2026-10-06). 설정은 tt02.yaml의 camera 섹션
    camera = Node(package='usb_cam', executable='usb_cam_node_exe', name='camera',
                  parameters=[cfg],
                  remappings=[('image_raw', 'camera/image_raw'),
                              ('image_raw/compressed', 'camera/image_raw/compressed'),
                              ('camera_info', 'camera/camera_info')])

    # TF: 장착 위치는 실측 후 입력 (x y z yaw pitch roll)
    tf_laser = Node(package='tf2_ros', executable='static_transform_publisher',
                    arguments=['--x', '0.0', '--y', '0.0', '--z', '0.15',
                               '--frame-id', 'base_link', '--child-frame-id', 'laser'])
    tf_cam = Node(package='tf2_ros', executable='static_transform_publisher',
                  arguments=['--x', '0.0', '--y', '0.0', '--z', '0.25',
                             '--frame-id', 'base_link', '--child-frame-id', 'camera'])

    def n(pkg, exe, name, cond=None):
        return Node(package=pkg, executable=exe, name=name, parameters=[cfg], condition=cond)

    return LaunchDescription([
        DeclareLaunchArgument('auto', default_value='true'),
        lidar, camera, tf_laser, tf_cam,
        n('tt02_drive', 'drive_node', 'drive'),
        n('tt02_drive', 'cmd_mux_node', 'cmd_mux'),
        n('tt02_perception', 'lane_node', 'lane', IfCondition(auto)),
        n('tt02_perception', 'scene_node', 'scene', IfCondition(auto)),
        n('tt02_lidar', 'obstacle_node', 'obstacle', IfCondition(auto)),
        n('tt02_lidar', 'wall_node', 'walls', IfCondition(auto)),
        n('tt02_control', 'controller_node', 'controller', IfCondition(auto)),
        n('tt02_mission', 'mission_node', 'mission', IfCondition(auto)),
    ])
