"""주행 로그 기록: 카메라(압축 권장), 스캔, 인식 결과, 명령."""
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    # 12-03: 원본 영상 녹화 금지 (0.9 MB/장, 무거워서 차선 Hz 하락) -> 압축 영상
    topics = ['/camera/image_raw/compressed', '/camera/camera_info', '/scan', '/perception/lane', '/perception/scene',
              '/lidar/obstacle', '/lidar/walls', '/mission/cmd', '/drive', '/drive/output_us',
              '/control/in_corner', '/mission/target_line']
    return LaunchDescription([ExecuteProcess(cmd=['ros2', 'bag', 'record'] + topics, output='screen')])
