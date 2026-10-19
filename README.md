# tt02_ws — TT-02 ROS 2 패키지 뼈대 (초안, 2026-10-06)

**상태:** 대략적인 구조와 노드 뼈대. Python 문법만 확인했고 `colcon build`·실행은 아직 안 해 봤다.
TODO 표시는 실측이나 구현이 필요한 곳이다. 하드웨어 경로·주소·PWM 값은 9~10월 기록값이며 현재 Jetson에서 확인되지 않았다.
`drive`는 기본 `dry_run: true`라 실제 PWM을 내보내지 않는다.

대상 환경(문서 기록 기준, 미확인): Jetson Orin Nano, Ubuntu 24.04, ROS 2 Jazzy.

차량 치수·PWM 값·센서·트랙 정보는 [VEHICLE.md](VEHICLE.md)에 모아 두었다.

## 패키지

| 패키지 | 역할 | 주요 노드 |
|---|---|---|
| tt02_interfaces | 커스텀 메시지 | LaneInfo, Obstacle, Walls, SceneInfo, MissionCmd |
| tt02_drive | 하드웨어 출력 계층. 조향 Jetson PWM, 스로틀 PCA9685 | drive_node(타임아웃 중립, 전후진 전환 시 중립 경유, 단일 프로세스 락), cmd_mux_node(estop > teleop > auto), teleop_key |
| tt02_perception | 카메라 인식 | lane_node(BEV+흰/노란선 마스크+트랙 단면 틀 맞추기+슬라이딩 윈도우, 흰선 하나 추적, 디버그 영상 perception/lane_debug), scene_node(밝기, 빨간 바닥, 정지선·차단기·표지판 자리) |
| tt02_lidar | LiDAR 처리 | obstacle_node(내 차로·옆 차로 복도별 앞쪽 장애물, 옆 통과 창), wall_node(터널 좌우 벽 거리) |
| tt02_control | 주행 제어 | controller_node(pure pursuit, 터널 벽 추종 혼합, 곡률 감속) |
| tt02_mission | 미션 판단 | mission_node(직선 구간 상자 회피: avoid.py 상태머신, 옆 흰선으로 옮겨 타기) |
| tt02_bringup | 실행·설정 | tt02.launch.py, record.launch.py, config/tt02.yaml |
| tt02_tools | 보정 도구 | bev_calib(4점 클릭 → BEV 파라미터), hsv_tuner |

외부 패키지: `sllidar_ros2`(RPLIDAR C1, `sllidar_c1_launch.py`), `usb_cam`(USB 카메라 `/dev/video0`), `ackermann_msgs`.

## 데이터 흐름

```
camera/image_raw ─┬─ lane_node ──── perception/lane ──┬─ controller_node ── drive_auto ─┐
                  └─ scene_node ─── perception/scene ─┤        ▲                          │
scan ─────────────┬─ obstacle_node ─ lidar/obstacle ──┤        │ mission/cmd              ├─ cmd_mux ── drive ── drive_node ── PWM
                  └─ wall_node ──── lidar/walls ──────┴─ mission_node ─ mission/target_line → lane_node      │
                                                                       teleop_key ── drive_teleop ┘
```

## 시작 순서 (제안)

```bash
mkdir -p ~/tt02_ws && cp -r src ~/tt02_ws/      # 또는 git 저장소로 관리
cd ~/tt02_ws/src && git clone https://github.com/Slamtec/sllidar_ros2.git
cd ~/tt02_ws && rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install && source install/setup.bash

ros2 launch tt02_bringup tt02.launch.py auto:=false   # 센서 + drive(dry_run) + mux
ros2 run tt02_drive teleop_key                         # 다른 터미널
ros2 topic echo /drive/output_us                       # 계산된 µs 확인
```

1. `auto:=false`로 센서 토픽(`/scan`, `/camera/image_raw`)과 `drive/output_us` 값부터 확인한다.
2. 바퀴를 띄운 상태에서만 `dry_run: false`로 바꾼다. 실행 중인 다른 PWM 프로세스가 없는지 먼저 확인한다.
3. `bev_board`(또는 `bev_calib`)로 BEV 값을 채운 뒤 `lane_node`를 켠다. 미보정이면 lane_node는 시작하지 않는다.
   차선 추종만 볼 때는 `ros2 launch tt02_bringup tt02.launch.py lane_only:=true` (lane + controller, `cruise_speed_mps` 고정 속도)로 띄우고
   `rqt_image_view /perception/lane_debug`로 선 검출을 본다. 노란 점=흰선 마스크, 초록 선/점=따라가는 흰선/미리보기 점, "jump"=튀어서 버린 프레임.
4. 스로틀 표(`speed_mps`↔`throttle_us`)와 조향 각도 표를 실측해 `tt02.yaml`을 채운다.
