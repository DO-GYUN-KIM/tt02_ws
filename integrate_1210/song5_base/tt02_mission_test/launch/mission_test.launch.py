"""2026-12-01 장애물 회피 / 주차 단독 시험 (미션 상태기계 없이 미션별로 켬).

  ros2 launch tt02_mission_test mission_test.launch.py mission:=avoid                       # dry run: drive dry_run (PWM 없음)
  ros2 launch tt02_mission_test mission_test.launch.py mission:=avoid dry_run:=false          # 바퀴 띄움: 조향만 (속도 0)
  ros2 launch tt02_mission_test mission_test.launch.py mission:=avoid dry_run:=false run:=true  # 실주행
  mission:=park 도 같음. replay:=true 는 bag 재생용 (카메라·drive 안 켬, 압축 영상, 11-24 엔코더 환산).

구성: 카메라 + lane_points + lane_follow(출력 -> /lane_follow_raw/...) + 회피 또는 주차 노드(-> /lane_follow/...)
      + lane_to_drive + drive + cmd_mux. 기존 tt02_lane_follow lane_test.launch.py 와 같은 노드·같은 config를 씀.
엔코더(t2enc)와 LiDAR(t2lidar)는 따로 켬. tt02_bringup tt02.launch.py 는 쓰지 않음.
"""
import os
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown
from launch_ros.actions import Node


def setup(context):
    a = lambda n: context.launch_configurations[n]
    mission = a("mission")
    replay = a("replay") == "true"
    dry_run = a("dry_run") == "true"
    run = a("run") == "true"
    bring = os.path.join(get_package_share_directory("tt02_bringup"), "config", "tt02.yaml")
    lane_cfg = os.path.join(get_package_share_directory("tt02_lane_follow"), "config", "lane_test.yaml")
    share = get_package_share_directory("tt02_mission_test")
    veh = os.path.join(get_package_share_directory("tt02_bringup"), "config", "vehicle.yaml")   # 12-04 차 모델 한 곳 (재생 yaml 이 뒤에서 덮을 수 있게 맨 앞)
    mcfg = os.path.join(share, "config", "avoid.yaml" if mission == "avoid" else "park.yaml")
    rep = [os.path.join(share, "config", "replay_1124.yaml" if a("replay_set") == "1124" else "replay_now.yaml")] if replay else []   # 12-03: now = 12-02 이후 녹화
    with open(lane_cfg) as f:
        drive_over = yaml.safe_load(f).get("drive_override", {})
    raw = [("/lane_follow/steer_rad", "/lane_follow_raw/steer_rad"), ("/lane_follow/speed_mps", "/lane_follow_raw/speed_mps")]
    lp_params = [lane_cfg] + ([mcfg] if mission == "park" else []) + [veh] + rep   # 주차: 흰 가로선 켜기
    if a("lane_source"):
        lp_params = lp_params + [{"lane_source": a("lane_source")}]
    lf_extra = [{"corner_mode": a("corner")}] if a("corner") else []                       # 12-03: 켤 때 넘기기
    m_extra = [{"use_heading": a("heading") == "true"}] if a("heading") in ("true", "false") else []
    down = dict(on_exit=Shutdown(reason="노드가 죽음: 전체 종료 (drive도 꺼짐)"))   # 하나라도 죽으면 launch 전체를 내림 (12-01 lane_points 사고)
    # 12-04 song3: 노드 이름 묶음이 있는 yaml(lane_cfg, mcfg)을 veh(/**) 앞에. ROS 는 같은 이름 묶음을 처음 나온 순서로 적용해서
    # veh 가 먼저면 yaml 의 enable: false 가 launch 의 {"enable": run} 을 덮어씀 -> run 인데 속도 0 (lane_run_1204_152709)
    nodes = [
        Node(package="tt02_lane_follow", executable="lane_points_node", name="lane_points", parameters=lp_params, **down),
        Node(package="tt02_lane_follow", executable="lane_follow_node", name="lane_follow",   # 12-08 주차: park.yaml lane_follow(park_lat_offset)
             parameters=[lane_cfg] + ([mcfg] if mission == "park" else []) + [veh, {"enable": run}] + lf_extra + rep, remappings=raw, **down),
        Node(package="tt02_mission_test", executable="avoid_node" if mission == "avoid" else "park_run_node",
             name="avoid" if mission == "avoid" else "park", parameters=[mcfg, veh, {"enable": run}] + m_extra + rep, **down),
        Node(package="tt02_mission_test", executable="lidar_odom_node", name="lidar_odom",     # 12-03 LiDAR 위치
             parameters=[veh, os.path.join(share, "config", "lidar_odom.yaml")] + rep,
             # 12-09: 작은 행렬뿐이라 BLAS 스레드는 놀면서 CPU 만 먹음 (290% -> 1스레드 29%, ICP 시간 같음; load_1209)
             additional_env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}, **down),
    ]
    if mission == "avoid" and a("det") == "true":   # 12-08: 회피 시작 = YOLO 상자 (avoid.yaml trigger_mode). 끄면 trigger_mode lidar 로 같이 바꿀 것
        d_extra = [{"engine": a("det_engine")}] if a("det_engine") else []
        nodes.append(Node(package="tt02_mission_test", executable="box_det_node", name="box_det",
                          parameters=[veh, mcfg] + d_extra, **down))
        if a("fork") == "true":   # 12-08 갈림길: 표지판 A/B 투표 -> avoid 끝 차선 (avoid.yaml fork_goal) + route_side 발행
            nodes.append(Node(package="tt02_mission_test", executable="fork_node", name="fork",
                              parameters=[mcfg, {"pub_route_side": True}], **down))
    if mission == "park" and a("det") == "true":   # 12-08: 주차 표지판 -> 주차 모드 (park.yaml lane_points park_switch). 설정은 avoid.yaml box_det 그대로
        d_extra = [{"engine": a("det_engine")}] if a("det_engine") else []
        nodes.append(Node(package="tt02_mission_test", executable="box_det_node", name="box_det",
                          parameters=[veh, os.path.join(share, "config", "avoid.yaml")] + d_extra, **down))
    if mission == "park":   # 12-04: 칸 입구선은 따로 (lane_points 안에서 하면 차선 Hz 가 떨어짐)
        nodes.append(Node(package="tt02_lane_follow", executable="entry_line_node", name="entry_line",
                          parameters=[veh, lane_cfg, mcfg] + rep, **down))
    if not replay and a("camera") == "true":   # 12-02: t2sens 가 카메라를 먼저 켜면 camera:=false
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
        DeclareLaunchArgument("mission", default_value="avoid"),   # avoid / park
        DeclareLaunchArgument("dry_run", default_value="true"),
        DeclareLaunchArgument("run", default_value="false"),
        DeclareLaunchArgument("replay", default_value="false"),
        DeclareLaunchArgument("replay_set", default_value="now"),   # now = 12-02 이후 녹화 / 1124 = 11-24 녹화(옛 엔코더)
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("corner", default_value=""),       # inner / inside / center (비우면 yaml)
        DeclareLaunchArgument("heading", default_value=""),      # true / false = 회피 방향 격자 sl3 (비우면 yaml)
        DeclareLaunchArgument("lane_source", default_value=""),  # line / area / hybrid (비우면 yaml)
        DeclareLaunchArgument("det", default_value="true"),      # 12-08: avoid·park 때 YOLO 검출 노드 켜기
        DeclareLaunchArgument("fork", default_value="false"),    # 12-08: 갈림길 노드 켜기 (det:=true 필요, avoid.yaml fork_goal 도 true 로)
        DeclareLaunchArgument("det_engine", default_value=""),   # 비우면 avoid.yaml box_det.engine
        OpaqueFunction(function=setup),
    ])
