"""시험 녹화 (주행 launch와 다른 터미널에서). 끝내려면 Ctrl+C.

  ros2 launch tt02_lane_follow lane_test_record.launch.py name:=lt1125_s2_1
  -> ~/tt02_claude/bags/<name>/ (rosbag) + <name>_tegrastats.txt (1초마다 CPU/GPU 부하)
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution

TOPICS = [
    "/camera/image_raw/compressed", "/camera/camera_info",          # 카메라 원본 (압축)
    "/lane/points", "/lane/proc_ms",                                # 차선 점, 처리 시간
    "/lane_follow/steer_rad", "/lane_follow/speed_mps", "/lane_follow/debug", "/lane_follow/input_stamp",
    "/lane_to_drive/state", "/drive_auto", "/drive", "/drive/output_us",
    "/encoder/hz", "/estop", "/rosout",
]


def generate_launch_description():
    name = LaunchConfiguration("name")
    out = PathJoinSubstitution([os.path.expanduser("~/tt02_claude/bags"), name])
    return LaunchDescription([
        DeclareLaunchArgument("name"),
        ExecuteProcess(cmd=["ros2", "bag", "record", "-o", out] + TOPICS, output="screen"),
        ExecuteProcess(cmd=["tegrastats", "--interval", "1000", "--logfile", [out, "_tegrastats.txt"]], output="log"),
    ])
