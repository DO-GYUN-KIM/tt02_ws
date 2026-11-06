# TT-02 자율주행 (6조 김도균·송민경)

Tamiya TT-02 RC카에 Jetson Orin Nano, USB 카메라, RPLIDAR C1을 달아
**흰선 하나를 따라가는 차선 추종**과 **LiDAR 상자 회피(따라갈 흰선 바꾸기)**를 하는 ROS 2 코드입니다.
주행평가에 사용한 최종 주행 코드(2026-11-02 최종 시험 주행 저장본)입니다.

- 환경: Jetson Orin Nano, Ubuntu 24.04, ROS 2 Jazzy
- 센서: USB 카메라(YUYV 640×480, 약 30 Hz), RPLIDAR C1(10 Hz)
- 출력: 조향은 Jetson 하드웨어 PWM(물리 pin 33, 500 Hz), 스로틀은 PCA9685 CH0(247 Hz)

## 패키지

| 패키지 | 노드 | 역할 |
|---|---|---|
| `tt02_perception` | `lane_node` | 왜곡 보정 → BEV → tophat 흰선 마스크 → 슬라이딩 윈도우 2차식. 트랙 단면 템플릿 매칭으로 차 밑 흰선 판정 |
| `tt02_lidar` | `obstacle_node` | 추종 흰선 모양을 따라 휜 감지 띠 3개(추종·왼쪽·오른쪽)에서 상자 거리 계산 |
| `tt02_mission` | `mission_node` | 회피 상태 기계(LANE → CHANGE → PASS), 연속 상자 재탐지, 따라갈 흰선·목표 속도 결정 |
| `tt02_control` | `controller_node` | Stanley 조향(근거리 횡오차 + 방향 + 곡률 피드포워드), 곡률 기반 속도, 차선 변경 S자 이동 |
| `tt02_drive` | `cmd_mux_node`, `drive_node` | 명령 선택(비상정지 > 키보드 > 자율), 조향각·속도 단계 → µs 변환, 안전 장치(타임아웃 중립, 전후진 중립 경유, 가속 제한, 상한, 단일 프로세스) |
| `tt02_interfaces` | – | 메시지 정의 (`LaneInfo`, `Obstacle`, `MissionCmd` 등) |
| `tt02_bringup` | – | `tt02.launch.py`, 설정 `config/tt02.yaml`, `config/lane_mask.yaml` |
| `tt02_tools` | – | 보정·확인 도구 (`bev_calib`, `bev_board`, `mask_calib`, `hsv_tuner`, `lidar_view`, `view`) |

## 데이터 흐름

```
camera/image_raw ── lane_node ── perception/lane ──┬── controller_node ── drive_auto ──┐
        ▲                                          │        ▲                          ├─ cmd_mux ── drive ── drive_node ── PWM
        └──────── mission/target_line ─────────────┤        │ mission/cmd              │
scan ── obstacle_node ── lidar/obstacle ───────────┴── mission_node                   teleop / estop ┘
                                    control/in_corner (controller → mission)
```

## 빌드

LiDAR 드라이버 `sllidar_ros2`는 포함하지 않았습니다. `src/`에 따로 받습니다.

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tt02_ws/src && git clone https://github.com/Slamtec/sllidar_ros2.git
cd ~/tt02_ws && rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install && source install/setup.bash
```

## 실행

```bash
ros2 launch tt02_bringup tt02.launch.py                    # 전체 (차선 추종 + 상자 회피)
ros2 launch tt02_bringup tt02.launch.py lane_only:=true    # 차선 추종만
ros2 launch tt02_bringup tt02.launch.py auto:=false        # 센서 + 구동 + 키보드 조종만
ros2 launch tt02_bringup tt02.launch.py dry_run:=true      # PWM 없이 계산값만 발행
```

주의: 기본값 `dry_run:=false`는 실제 PWM을 출력합니다. 처음 시험할 때는 바퀴를 띄우고,
다른 PWM 출력 프로세스가 없는지 먼저 확인합니다 (`ps -ef | grep -Ei 'pwm|drive|teleop'`).

## 주요 설정값 (`src/tt02_bringup/config/tt02.yaml`)

| 구분 | 항목 | 값 |
|---|---|---|
| 구동 | 조향 µs (우 / 중앙 / 좌) | 1345 / 1561 / 1840 |
| 구동 | 스로틀 µs (중립 / 저속 / 고속, 회피 주행) | 1560 / 1654 / 1689 |
| 구동 | 가속 제한, 명령 타임아웃 | 50 µs/s, 0.3 s |
| 차선 | BEV 영역·해상도 | 120 × 150 cm, 2 px/cm |
| 조향 | k_lat / k_h / k_ff, 횡오차 측정 위치 | 2.0 / 0.23 / 0.3, 앞범퍼 12 cm 앞 |
| LiDAR | 방향 보정, 최소 거리, 띠 반폭 | 180°, 0.20 m, 0.18 m |
| 회피 | 시작 거리, 재탐지 거리, 차선 변경 시간 | 1.4 m, 1.2 m, 0.25 s |
| 회피 | 상자 앞 정지 | 사용 안 함 (정지 없이 회피) |

## 테스트

인식·LiDAR·회피 판단의 계산 부분은 ROS 없이 단위 테스트할 수 있습니다.

```bash
cd src/tt02_perception && python3 -m pytest test
cd src/tt02_lidar && python3 -m pytest test
cd src/tt02_mission && python3 -m pytest test
```
