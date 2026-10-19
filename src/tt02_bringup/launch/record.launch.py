"""주행 로그 기록: 카메라(압축 권장), 스캔, 인식 결과, 명령."""
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    topics = ['/camera/image_raw', '/scan', '/perception/lane', '/perception/scene',
              '/lidar/obstacle', '/lidar/walls', '/mission/cmd', '/drive', '/drive/output_us',
              '/perception/lane_side', '/control/in_corner', '/mission/target_line']
    return LaunchDescription([ExecuteProcess(cmd=['ros2', 'bag', 'record'] + topics, output='screen')])
