"""전체 실행. 센서 드라이버는 외부 패키지(sllidar_ros2, usb_cam)를 쓴다.

예) ros2 launch tt02_bringup tt02.launch.py            # 전체
    ros2 launch tt02_bringup tt02.launch.py auto:=false  # 센서+drive+텔레옵만
    ros2 launch tt02_bringup tt02.launch.py lane_only:=true  # 차선 추종만 (lane+controller, mission/LiDAR 처리 없음)
    ros2 launch tt02_bringup tt02.launch.py speed_loop:=false  # 엔코더 속도 폐루프 끄고 예전처럼 throttle_us 표만 (song2 기본은 true)
    기본은 dry_run:=false (실제 PWM). PWM 없이 보려면 dry_run:=true
"""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'tt02.yaml')
    veh = os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'vehicle.yaml')   # 12-04 차 모델 (drive 조향 표)
    # 주행 전 mask_calib(tt02_tools)이 저장한 흰선/노란선 마스크 값. 있으면 tt02.yaml의 lane 값 위에 덮는다
    mask_cfg = os.path.join(get_package_share_directory('tt02_bringup'), 'config', 'lane_mask.yaml')
    lane_extra = [mask_cfg] if os.path.exists(mask_cfg) else []
    auto = LaunchConfiguration('auto')
    lane_only = LaunchConfiguration('lane_only')
    # tt02.yaml의 drive.dry_run 위에 덮는다. 기본 false(실제 PWM), PWM 없이 보려면 dry_run:=true
    dry_run = ParameterValue(LaunchConfiguration('dry_run'), value_type=bool)
    speed_loop = ParameterValue(LaunchConfiguration('speed_loop'), value_type=bool)
    full = PythonExpression(["'", auto, "' == 'true' and '", lane_only, "' != 'true'"])
    # 회피 주행(full)일 때만 drive 스로틀 표를 tt02.yaml의 drive.throttle_us_avoid로 바꾼다
    with open(cfg) as f:
        avoid_thr = yaml.safe_load(f)['drive']['ros__parameters']['throttle_us_avoid']
    lane_on = PythonExpression(["'", auto, "' == 'true' or '", lane_only, "' == 'true'"])

    lidar = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(
        get_package_share_directory('sllidar_ros2'), 'launch', 'sllidar_c1_launch.py')))
    # USB 카메라 (Jetson에 ros-jazzy-usb-cam 설치 확인, 2026-10-06). 설정은 tt02.yaml의 camera 섹션
    # namespace로 image_raw, camera_info, 압축 토픽 전부를 /camera/ 아래에 둔다
    camera = Node(package='usb_cam', executable='usb_cam_node_exe', name='camera',
                  namespace='camera', parameters=[cfg])

    # TF: 장착 위치는 실측 후 입력 (x y z yaw pitch roll)
    tf_laser = Node(package='tf2_ros', executable='static_transform_publisher',
                    arguments=['--x', '0.0', '--y', '0.0', '--z', '0.15',
                               '--frame-id', 'base_link', '--child-frame-id', 'laser'])
    tf_cam = Node(package='tf2_ros', executable='static_transform_publisher',
                  arguments=['--x', '0.0', '--y', '0.0', '--z', '0.25',
                             '--frame-id', 'base_link', '--child-frame-id', 'camera'])

    def n(pkg, exe, name, cond=None, extra=None):
        return Node(package=pkg, executable=exe, name=name, parameters=[cfg, veh] + (extra or []), condition=cond)

    return LaunchDescription([
        DeclareLaunchArgument('auto', default_value='true'),
        DeclareLaunchArgument('lane_only', default_value='false'),
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('speed_loop', default_value='true'),
        lidar, camera, tf_laser, tf_cam,
        n('tt02_drive', 'drive_node', 'drive', UnlessCondition(full), extra=[{'dry_run': dry_run, 'speed_loop': speed_loop}]),
        n('tt02_drive', 'drive_node', 'drive', IfCondition(full),
          extra=[{'dry_run': dry_run, 'speed_loop': speed_loop, 'throttle_us': avoid_thr}]),
        # 엔코더 -> encoder/hz. 속도 폐루프가 켜졌을 때만 (GPIO를 잡으므로 loopcar/enc와 동시에 못 씀)
        n('tt02_drive', 'encoder_node', 'encoder', IfCondition(LaunchConfiguration('speed_loop'))),
        n('tt02_drive', 'cmd_mux_node', 'cmd_mux'),
        n('tt02_perception', 'lane_node', 'lane', IfCondition(lane_on), extra=lane_extra),
        n('tt02_perception', 'scene_node', 'scene', IfCondition(full)),
        n('tt02_lidar', 'obstacle_node', 'obstacle', IfCondition(full)),
        n('tt02_lidar', 'wall_node', 'walls', IfCondition(full)),
        n('tt02_control', 'controller_node', 'controller', IfCondition(full)),
        n('tt02_control', 'controller_node', 'controller', IfCondition(lane_only),
          extra=[{'use_mission': False}]),
        n('tt02_mission', 'mission_node', 'mission', IfCondition(full)),
        # 회피 주행 디버그 창 (LiDAR 위에서 본 그림 + 복도별 장애물). 화면 없는 SSH에서는 이 창만 죽고 주행은 계속됨
        Node(package='tt02_tools', executable='lidar_view', name='lidar_view', condition=IfCondition(full)),
    ])
