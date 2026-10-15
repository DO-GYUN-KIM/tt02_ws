# TT-02 차량 정보 (2026-10-15 정리)

이 문서는 기록을 모은 것이다. Jetson·차량을 다시 진단한 결과가 아니다.
값마다 출처를 붙였다.

| 표시 | 뜻 |
|---|---|
| **CAD** | 근사 CAD 모델에서 잰 값. 사용자: "대략 맞지만 정확하진 않음" |
| **실측** | 사용자가 차로 직접 잰 값 (날짜 표시) |
| **설정** | 저장소 `src/tt02_bringup/config/tt02.yaml` 등 코드·설정 파일 값 (명령값이지 물리 파형 측정이 아님) |
| **기록** | 이전 실험 기록·대화에 남은 값. 이 저장소에서 다시 확인하지 못함 |
| **추정** | 계산이나 추론으로 얻은 값 |

## 1. 차체 치수

CAD 좌표: -X가 전방, Z가 위.

| 항목 | 값 | 출처 |
|---|---|---|
| 전장 | 375.6 mm | CAD |
| 전폭 | **208.6 mm** (뒷바퀴 바깥면 기준) | CAD |
| 전고 | 145.9 mm (정체 미확인 상단 부품 빼면 약 143.4 mm) | CAD |
| 축거 (wheelbase) | 257.0 mm | CAD. `controller.wheelbase_m: 0.257` 설정과 같음 |
| 윤거 앞 / 뒤 | 173.8 / 182.9 mm | CAD |
| 바퀴 지름 / 폭 | 68.2 / 25.7 mm | CAD |
| 바퀴 중심 높이 | 지면에서 34.1 mm | CAD |
| 최소 회전 지름 | 약 1.5 m (최저속, 좌/우·측정 방식 미확인) | 실측 |
| 최대 조향각 | ±0.33 rad (약 19°) | 추정. 회전 지름 1.5 m와 축거로 역산, `steer_angle_rad`·`max_steer_rad` 설정값 |

## 2. 구동 출력

| 채널 | 연결 | 주파수 | 값 | 출처 |
|---|---|---|---|---|
| 조향 | Jetson 물리 pin 33 | 500 Hz | 우 1345 / 중앙 1600 / 좌 1840 µs | 기록, 설정 `steer_us`와 같음 |
| 스로틀 (ESC) | PCA9685 CH0 (I2C bus 7, 0x40) | 247 Hz | 중립 1560 µs, 상한 1700 µs | 설정. bus 7/0x40은 10-12 `i2cdetect` 기록 |
| Pololu SEL | Jetson 물리 pin 32 | 50 Hz | M(수동) 1500 / S(Jetson) 1900 µs | 기록, 설정과 같음 |

- 설정상 sysfs 경로는 조향 `/sys/class/pwm/pwmchip2/pwm0`, SEL `/sys/class/pwm/pwmchip3/pwm0`이다. 핀과 경로의 대응은 현재 장비에서 확인되지 않았다.
- SEL을 M으로 두는 것은 정지가 아니다. 수신기 신호가 그대로 나간다.
- 예전 값(스로틀 pin 15, 중립 1500 µs, 수신기 AUX로 SEL)은 쓰지 않는다.
- 엔코더가 없어 속도 되먹임이 없다 (개루프 스로틀). 전진↔후진 전환은 중립을 거친다.

### 스로틀 실측

| 항목 | 값 | 출처 |
|---|---|---|
| 바퀴 띄운 상태 전진 시작 | 1612.49 µs | 실측 10-01 |
| 바퀴 띄운 상태 후진 시작 | 1483.88 µs | 실측 10-01 |
| 바닥 텔레옵 최저 / 최고 | 1640 / 1700 µs (배터리 많이 쓴 상태) | 실측 10-14 |
| 주행 표 `throttle_us` | 커밋본 1640 / 1700, 작업 중 파일 1645 / 1680 µs (10-15 사용자 지시) | 설정 |

- 배터리 전압에 따라 속도가 바뀌어 m/s는 재지 않았다. 설정의 `speed_mps` 0.5/1.0은 m/s가 아니라 "저속/고속" 이름표다.
- 후진 표는 없다. 음수 속도 명령은 중립으로 막혀 있다 (`drive_node.py`).

## 3. 센서

### 카메라

| 항목 | 값 | 출처 |
|---|---|---|
| 종류 | USB 카메라, Yahboom 브래킷 (서보 제거, 고정) | 기록 |
| 모델 | 2MP OV2710로 보임 | 추정 |
| 장치 | `/dev/video0` (video0/video1 중 영상 노드 미확인) | 설정 |
| 형식 | YUYV 640×480, 약 29.8 Hz (설정 30.0) | 기록 / 설정 |
| 기울기 | 아래로 약 21° | 기록 |
| 보이는 범위 | 앞 차축 앞 약 21~150 cm | 기록 |
| 내부 보정 | RMS 0.85 px, `config/camera_640x480.yaml` (fx 372.9, fy 494.7, cx 308.6, cy 272.2) | 기록 / 설정 파일 |
| BEV | 폭 120 × 길이 150 cm, 2 px/cm (240×300 px), 원점은 BEV 아래 가운데 | 설정·코드 (`bev.py`, `px_per_cm`) |

### LiDAR

| 항목 | 값 | 출처 |
|---|---|---|
| 모델 | RPLIDAR C1 | 기록 |
| 장치 | `/dev/ttyUSB0`, 460800 bps, Standard 모드, frame `laser` | 설정 (`sllidar_c1_launch.py` 기본값) |
| 주사율 | 약 10 Hz | 기록 |
| 장착 방향 | 미측정 (`lidar_yaw_offset_rad: 0.0` TODO) | 설정 |

IMU와 바퀴 오도메트리는 없다.

### TF (미측정)

`tt02.launch.py`의 `base_link→laser` (z 0.15 m), `base_link→camera` (z 0.25 m)는 자리만 잡은 값이다. 실제 장착 위치는 아직 재지 않았다.

## 4. 컴퓨터와 소프트웨어

| 항목 | 값 | 출처 |
|---|---|---|
| 보드 | Jetson Orin Nano (사용자 `KNU`, 작업공간 `~/tt02_ws`) | 기록 |
| OS / ROS | JetPack 7.2.1, Ubuntu 24.04, ROS 2 Jazzy | 기록 |
| ROS_DOMAIN_ID | 42 | `~/.bashrc` |
| 패키지 | `src/` 아래 tt02_* 8개 + sllidar_ros2 ([README.md](README.md) 참고) | 저장소 |

### 실행

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tt02_ws && colcon build --symlink-install && source install/setup.bash
```

```bash
ros2 launch tt02_bringup tt02.launch.py auto:=false
```

```bash
ros2 launch tt02_bringup tt02.launch.py lane_only:=true
```

```bash
ros2 launch tt02_bringup tt02.launch.py
```

- `auto:=false`: LiDAR + 카메라 + drive + cmd_mux (텔레옵용)
- `lane_only:=true`: 위에 lane + controller 추가 (미션·LiDAR 처리 없음, 고정 속도 `cruise_speed_mps`)
- 인자 없음: 전체 (scene, obstacle, walls, controller, mission 포함)
- 실행 전에 다른 PWM 출력 프로세스가 없는지 확인한다: `ps -ef | grep -Ei 'pwm|pololu|drive|teleop'`. drive_node는 `/tmp/tt02_drive.lock`으로 두 번째 drive를 막지만 다른 프로그램은 못 막는다.

### 정지

- 실행 터미널에서 Ctrl-C: drive_node가 종료하면서 스로틀 중립, 조향 중앙, SEL을 `sel_exit_mode`(기본 M)로 둔다.
- 명령이 0.3 s(`timeout_s`) 넘게 안 오면 drive_node가 스로틀 중립·조향 중앙을 낸다.
- cmd_mux 우선순위: estop > teleop > auto.
- 이 동작은 코드 기준이다. 재부팅 뒤나 프로세스가 비정상 종료될 때 실제 PWM이 어떻게 남는지는 아직 확인되지 않았다.

> **주의:** 현재 `tt02.yaml`의 `drive.dry_run`은 `false`다 (커밋본도 같음). 즉 drive가 뜨면 실제 PWM이 나간다. 처음 확인할 때는 바퀴를 띄운다.

## 5. 트랙 (사용자 설명)

- 검은 바닥, 흰선 두 줄이 30 cm 간격, 각 흰선 바깥 20 cm에 노란선: 노랑-20-흰-30-흰-20-노랑 (cm).
- 차는 흰선 **하나**를 차 밑(양쪽 바퀴 사이)에 두고 따라간다. 가운데를 달리지 않는다.
- 일부 커브는 최소 회전 반지름보다 급하다.

## 6. 아직 모르는 것

- 실제 PWM 파형 (명령값과 물리 파형은 다를 수 있음), 재부팅 뒤 PWM 상태
- 카메라·LiDAR 장착 위치(TF), LiDAR 방향
- 스로틀 µs ↔ 실제 속도, 배터리 전압별 차이
- 조향 µs ↔ 실제 바퀴 각도 (지금 표는 회전 지름에서 역산한 추정)
- 회전 지름 1.5 m의 좌/우, 측정 방법
