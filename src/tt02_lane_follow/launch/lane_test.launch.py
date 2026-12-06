"""2026-11-25 실차 차선추종 1차 시험.

  ros2 launch tt02_lane_follow lane_test.launch.py                         # 단계 1·2: 카메라+차선 계산만 (drive 없음, PWM 없음)
  ros2 launch tt02_lane_follow lane_test.launch.py drive:=true              # 단계 1: drive dry_run (µs 숫자만 확인)
  ros2 launch tt02_lane_follow lane_test.launch.py drive:=true dry_run:=false            # 단계 3: 바퀴 띄우고 조향만 (속도 0)
  ros2 launch tt02_lane_follow lane_test.launch.py drive:=true dry_run:=false run:=true  # 단계 3~5: 스로틀까지
  ros2 launch tt02_lane_follow lane_test.launch.py lane:=false camera:=false drive:=true dry_run:=false   # 바퀴 띄움 벤치: 차선 노드 없이 lane_to_drive+drive만. 목표는 ros2 topic pub 으로
  ros2 launch tt02_lane_follow lane_test.launch.py lane_method:=classical   # 12-06 시험: 학습 모델 대신 영상처리(노란 색 규칙). 기본은 학습 모델 그대로

카메라·drive·cmd_mux 값은 tt02_bringup/config/tt02.yaml, 차선 값은 config/lane_test.yaml.
LiDAR·mission·1차 lane/controller 노드는 켜지 않는다. 엔코더 노드는 이 launch에 없음 (따로 켬).
"""
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def lane_nodes(ctx, cfg, run, LaneArg, veh):
    a = ctx.launch_configurations
    lp = [veh, cfg] + ([{"lane_source": a["lane_source"]}] if a.get("lane_source") else []) \
        + ([{"method": a["lane_method"]}] if a.get("lane_method") else [])   # 12-06: lane_method:=classical (영상처리 시험), 비우면 yaml (trt_seg)
    lf = [veh, cfg, {"enable": run}] + ([{"corner_mode": a["corner"]}] if a.get("corner") else [])
    return [Node(package="tt02_lane_follow", executable="lane_points_node", name="lane_points", parameters=lp,
                 on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(LaneArg)),
            Node(package="tt02_lane_follow", executable="lane_follow_node", name="lane_follow", parameters=lf,
                 on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(LaneArg))]


def generate_launch_description():
    bring = os.path.join(get_package_share_directory("tt02_bringup"), "config", "tt02.yaml")
    cfg = os.path.join(get_package_share_directory("tt02_lane_follow"), "config", "lane_test.yaml")
    veh = os.path.join(get_package_share_directory("tt02_bringup"), "config", "vehicle.yaml")   # 12-04 차 모델 한 곳
    with open(cfg) as f:
        drive_over = yaml.safe_load(f).get("drive_override", {})
    drive_on = LaunchConfiguration("drive")
    LaneArg = LaunchConfiguration("lane")
    dry_run = ParameterValue(LaunchConfiguration("dry_run"), value_type=bool)
    run = ParameterValue(LaunchConfiguration("run"), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument("drive", default_value="false"),
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("run", default_value="false"),
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("lane", default_value="true"),   # false면 차선 인식·추종 노드를 안 켬 (바퀴 띄움 벤치 시험: 목표를 손으로 publish)
        Node(package="usb_cam", executable="usb_cam_node_exe", name="camera", namespace="camera",
             parameters=[bring], on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(LaunchConfiguration("camera"))),
        # 12-03: 켤 때 넘기는 값 (비우면 yaml 값). corner:=inner|inside|center, lane_source:=line|area|hybrid
        DeclareLaunchArgument("corner", default_value=""),
        DeclareLaunchArgument("lane_source", default_value=""),
        DeclareLaunchArgument("lane_method", default_value=""),   # 12-06: classical = 영상처리 노란 선 / 비우면 yaml method (trt_seg, 학습 모델)
        OpaqueFunction(function=lambda ctx: lane_nodes(ctx, cfg, run, LaneArg, veh)),
        Node(package="tt02_lane_follow", executable="lane_to_drive_node", name="lane_to_drive",
             parameters=[veh, cfg], on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(drive_on)),
        Node(package="tt02_drive", executable="drive_node", name="drive",
             parameters=[bring, veh, {"dry_run": dry_run}] + ([drive_over] if drive_over else []),
             on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(drive_on)),
        Node(package="tt02_drive", executable="cmd_mux_node", name="cmd_mux",
             parameters=[bring], on_exit=Shutdown(reason="노드가 죽음: 전체 종료"), condition=IfCondition(drive_on)),
    ])
