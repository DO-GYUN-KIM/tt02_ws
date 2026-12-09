"""12-09 전체 주행 (미션 상태머신). song5 용. mission_test.launch.py 는 그대로 둠 (미션 하나씩 시험).

  ros2 launch tt02_mission_test race.launch.py                         # dry run (PWM 없음)
  ros2 launch tt02_mission_test race.launch.py dry_run:=false          # 바퀴 띄움: 조향만 (속도 0)
  ros2 launch tt02_mission_test race.launch.py dry_run:=false run:=true  # 실주행
  replay:=true = 녹화 재생 (카메라·drive 안 켬)

명령 흐름: lane_follow -> /lane_follow_raw/*, avoid -> /avoid/cmd/*, park -> /park/cmd/*, cone -> /cone/cmd/*
           -> mission_sm (모드에 맞는 것 하나 + 속도 상한) -> /lane_follow/* -> lane_to_drive -> drive
avoid·park 노드 코드는 그대로, 출력 이름만 remap. 둘 다 mission_gate true 로 자기 차례에만 시작.
엔코더·LiDAR 는 따로 켬 (s5sens). 카메라는 camera:=false 면 따로.
"""
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch_ros.actions import Node


def setup(context):
    a = lambda n: context.launch_configurations[n]
    replay = a("replay") == "true"
    dry_run = a("dry_run") == "true"
    run = a("run") == "true"
    bring = os.path.join(get_package_share_directory("tt02_bringup"), "config", "tt02.yaml")
    lane_cfg = os.path.join(get_package_share_directory("tt02_lane_follow"), "config", "lane_test.yaml")
    share = get_package_share_directory("tt02_mission_test")
    cf = lambda n: os.path.join(share, "config", n)
    veh = os.path.join(get_package_share_directory("tt02_bringup"), "config", "vehicle.yaml")
    avoid_y, park_y, mis_y = cf("avoid.yaml"), cf("park.yaml"), cf("mission.yaml")
    rep = [cf("replay_now.yaml")] if replay else []
    with open(lane_cfg) as f:
        drive_over = yaml.safe_load(f).get("drive_override", {})
    down = dict(on_exit=Shutdown(reason="노드가 죽음: 전체 종료 (drive도 꺼짐)"))
    blas1 = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}     # 12-09 부하 측정: lidar_odom 290% -> 26%
    raw = [("/lane_follow/steer_rad", "/lane_follow_raw/steer_rad"), ("/lane_follow/speed_mps", "/lane_follow_raw/speed_mps")]
    to = lambda ns: [("/lane_follow/steer_rad", ns + "/steer_rad"), ("/lane_follow/speed_mps", ns + "/speed_mps")]
    # 흰 가로선 후보를 한 바퀴 내내 (park.yaml 은 주차 모드 뒤에만) -> 선 모델 엔진이 계속 돎. 차선 Hz 확인 필요 (12-09 미측정)
    lp_params = [lane_cfg, park_y, veh, {"park_cands_after_mode": a("cands_always") != "true"}] + rep
    gate = lambda code: {"enable": run, "mission_gate": True, "mission_mode": code}
    nodes = [
        Node(package="tt02_lane_follow", executable="lane_points_node", name="lane_points", parameters=lp_params, **down),
        Node(package="tt02_lane_follow", executable="lane_follow_node", name="lane_follow",
             parameters=[lane_cfg, park_y, veh, {"enable": run}] + rep, remappings=raw, **down),
        Node(package="tt02_mission_test", executable="avoid_node", name="avoid",
             parameters=[avoid_y, veh, gate(1)] + rep, remappings=to("/avoid/cmd"), **down),
        Node(package="tt02_mission_test", executable="park_run_node", name="park",
             parameters=[park_y, veh, gate(3), {"start_active": False}] + rep, remappings=to("/park/cmd"), **down),
        Node(package="tt02_mission_test", executable="cone_node", name="cone", parameters=[mis_y, veh] + rep, **down),
        Node(package="tt02_mission_test", executable="mission_sm_node", name="mission_sm", parameters=[mis_y, veh] + rep, **down),
        Node(package="tt02_mission_test", executable="light_node", name="light", parameters=[mis_y] + rep, **down),
        Node(package="tt02_mission_test", executable="stop_line_node", name="stop_line",
             parameters=[cf("stop_line.yaml"), veh] + rep, **down),
        Node(package="tt02_mission_test", executable="lidar_odom_node", name="lidar_odom",
             parameters=[veh, cf("lidar_odom.yaml")] + rep, additional_env=blas1, **down),
        Node(package="tt02_mission_test", executable="box_det_node", name="box_det",
             parameters=[veh, avoid_y] + ([{"engine": a("det_engine")}] if a("det_engine") else []), **down),
        Node(package="tt02_mission_test", executable="fork_node", name="fork", parameters=[avoid_y], **down),
        Node(package="tt02_lane_follow", executable="entry_line_node", name="entry_line",
             parameters=[veh, lane_cfg, park_y] + rep, **down),
    ]
    if not replay and a("camera") == "true":
        nodes.append(Node(package="usb_cam", executable="usb_cam_node_exe", name="camera", namespace="camera",
                          parameters=[bring], **down))
    if not replay:
        nodes += [
            Node(package="tt02_lane_follow", executable="lane_to_drive_node", name="lane_to_drive", parameters=[veh, lane_cfg], **down),
            Node(package="tt02_drive", executable="drive_node", name="drive",
                 parameters=[bring, veh, {"dry_run": dry_run}] + ([drive_over] if drive_over else [])),
            Node(package="tt02_drive", executable="cmd_mux_node", name="cmd_mux", parameters=[bring], **down),
        ]
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("run", default_value="false"),
        DeclareLaunchArgument("replay", default_value="false"),
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("det_engine", default_value=""),
        DeclareLaunchArgument("cands_always", default_value="true"),   # 흰 가로선 후보 늘 냄 (상태머신 정지선에 필요)
        OpaqueFunction(function=setup),
    ])
