# tt02_ws — TT-02 자율주행 RC카 (모빌리티응용설계, 6조 김도균·송민경)

Tamiya TT-02 + Jetson Orin Nano. 센서는 카메라 1대 + RPLIDAR C1 + 바퀴 엔코더(11월 추가). IMU 없음.
환경(Jetson 기록): JetPack 7.2.1, Ubuntu 24.04, ROS 2 Jazzy, `ROS_DOMAIN_ID=42`.

> **이 브랜치(2026-12-03)는 실제 차에서 돌고 있는 코드를 그대로 복사한 것입니다.**
> 그 전 `main`은 10월 뼈대 상태라 차 코드와 많이 달랐습니다. 표시: [측정] [설정] [가정] [미확인].

- 현재 상태·우선순위·평가 일정: [docs/STATUS.md](docs/STATUS.md)
- 주차 미션 인수인계(송민경 담당): [PARKING.md](PARKING.md)
- 시뮬레이터(차 없이 시험): [docs/SIM.md](docs/SIM.md)
- 매일 쓰는 명령표(원본 그대로): [tt02_claude/명령정리.md](tt02_claude/명령정리.md)

## 1. 어디에 무엇이 있나

Jetson에는 세 군데가 있고, 이 repo는 앞의 두 곳을 모은 사본입니다.

| Jetson 경로 | 내용 | 이 repo 안 위치 |
|---|---|---|
| `~/tt02_ws_song2/src/` | **실제 주행 코드** (colcon `--symlink-install` 빌드) | `src/` |
| `~/tt02_claude/` | 명령 모음 `aliases.sh`, `명령정리.md`, 분석·보조 스크립트 `tools/`, 주차 B1 실험 `b1_check/`, 녹화 `bags/`, 모델 `models/` | `tt02_claude/` (bags·models·analysis·videos 제외) |
| `~/tt02_ws/` | 이 git repo (예전 작업 폴더) | 지금 이 repo |

`--symlink-install`이라 Jetson에서 `~/tt02_ws_song2/src/.../config/*.yaml`을 고치면 빌드 없이 launch만 다시 켜면 됩니다. `.py`를 새로 추가하거나 `setup.py`를 고치면 빌드가 필요합니다.

**repo에 넣지 않은 것** (`.gitignore`): rosbag(`*.mcap`, `*.db3`, 수 GB), 모델 파일(`*.engine`, `*.onnx`, `*.pt`), build/install/log, `*.bak*` 백업, numba 캐시.
- 모델 위치(Jetson): `~/tt02_claude/models/trt_1130/lane_seg_v4_fused_fp16.engine`(차선, 지금 사용), `~/tt02_claude/models/trt_1203/area_v2p_fp16.engine`(주행 영역, 시험 중). ONNX 원본은 `~/Downloads/area_v2p.onnx` 등. 엔진은 Jetson(TensorRT 버전)에서만 맞으므로 ONNX로 다시 만들어야 합니다(`tt02_claude/tools/fused/`).
- Google Drive 백업 위치: Drive "모설" 폴더(10월부터 bag 업로드에 사용). 모델·12월 bag의 정확한 Drive 경로는 [미확인] — 도균에게 확인.

## 2. 패키지

| 패키지 | 역할 | 쓰는 노드 (지금 주행 기준) |
|---|---|---|
| `tt02_drive` | 하드웨어 출력. 조향 Jetson PWM(pin 33, 500 Hz), 스로틀 PCA9685 CH0(247 Hz), Pololu SEL(pin 32) | `drive_node`(dry_run 기본, 타임아웃 중립, 엔코더 과속 래치 정지), `cmd_mux_node`, `encoder_node`(`/encoder/hz`), `teleop_key`, `teleop_us` |
| `tt02_lane_follow` | **지금 쓰는 차선 추종** (11-25~). 학습 차선 모델(TensorRT) → 차선 점 → 추종 | `lane_points_node`(`/lane/points`, 주차 땐 `/lane/white_line_dist`), `lane_follow_node`(PP2 + perline 추적기, 코너 방식 center/inside/inner), `lane_to_drive_node` |
| `tt02_mission_test` | **회피·주차 단독 시험** (12-01~). 미션 상태머신 없이 하나씩 켬 | `avoid_node`(격자 DP, numba), `park_run_node`, `lidar_odom_node`(12-03, `/odom`) |
| `tt02_bringup` | 공통 설정 `config/tt02.yaml`(PWM µs 표, 카메라), `camera_640x480.yaml`, 예전 `tt02.launch.py` | — |
| `tt02_interfaces` | 커스텀 메시지 | — |
| `tt02_perception`, `tt02_lidar`, `tt02_control`, `tt02_mission` | 10월판 파이프라인(HSV 차선, pure pursuit, 상태머신 초안). **지금 주행에는 안 씀** | — |
| `tt02_tools` | 보정 도구(BEV 체커보드, HSV, 마스크, LiDAR 보기) | — |

외부: `sllidar_ros2`(RPLIDAR C1, `src/`에 따로 clone, git 제외), `usb_cam`, `ackermann_msgs`.

데이터 흐름(회피·주차 시험 때):
```
camera ─ lane_points ─ /lane/points ─ lane_follow ─ /lane_follow_raw/{steer_rad,speed_mps} ─┐
         └ /lane/white_line_dist (주차)                                                     ├ avoid_node 또는 park_run_node
scan ─────────────────────────────────────────────────────────────────────────────────────┤   └ /lane_follow/{steer_rad,speed_mps}
encoder_node /encoder/hz ─ lidar_odom ─ /odom ─────────────────────────────────────────────┘        └ lane_to_drive ─ drive_auto ─ cmd_mux ─ drive ─ PWM
```
차선만 달릴 때는 lane_follow가 바로 `/lane_follow/*`로 냅니다.

## 3. 빌드

```bash
source /opt/ros/jazzy/setup.bash
cd ~/tt02_ws_song2            # 실제 차 작업 폴더. 이 repo로 새로 만들 땐 src/를 복사하고 sllidar_ros2를 clone
colcon build --symlink-install && source install/setup.bash
```
- **누가 차를 달리는 중이면 빌드·분석 같은 무거운 작업 금지** (Jetson CPU가 빠듯함).
- numba(회피·perline 추적기): `pip install --user numba` (12-02 0.68.1). apt `python3-coverage`가 numba import를 깨뜨린 적 있음.

## 4. 센서 켜기와 주행 명령 (`tt02_claude/aliases.sh`)

처음 한 번: `source ~/tt02_claude/aliases.sh` 를 `~/.bashrc`에 추가. aliases는 `T2_WS=~/tt02_ws_song2`, `T2_BAGS=~/tt02_claude/bags`를 씁니다.

| 순서 | 터미널 | 명령 | 하는 일 |
|---|---|---|---|
| 1 | T1 | `t2sens` | 카메라 + 엔코더 + LiDAR 켜기 (PWM 없음). 확인 `t2check` |
| 2 | T2 | 아래 주행 명령 하나 | 센서 Hz 확인(카메라 ≥20, LiDAR ≥7, 엔코더 ≥30) → 모자라면 안 켬 → **녹화 자동 시작** |
| 3 | T2 | Ctrl+C | 주행·녹화 같이 끔, 녹화 요약(토픽별 개수) 출력 |
| 4 | 아무 곳 | `t2ps` / `t2stop` | 남은 노드 보기 / 전부 끄기 |
| 5 | 아무 곳 | `t2usb 1203` | 그날 녹화를 USB로 복사 |

| 미션 | PWM 없음(계산만) | 바퀴 띄우고 조향만 `!!` | 실주행 `!!` |
|---|---|---|---|
| 차선 | `t2lane` | `t2PWM_lane_steer` | `t2PWM_lane_run [center\|inside\|inner] [area]` |
| 회피 | `t2avoid` | `t2PWM_avoid_steer` | `t2PWM_avoid_run [nosl3]` |
| 주차 | `t2park` | `t2PWM_park_steer` | `t2PWM_park_run` |
| 직진 시험 | — | — | `t2PWM_straight_test 2 0.35` (2 m, 0.35 m/s) |

`!!` = 실제 PWM, `y` 확인 후 바퀴가 돕니다. 실제 launch는:
```bash
ros2 launch tt02_lane_follow lane_test.launch.py drive:=true camera:=false [dry_run:=false] [run:=true]
ros2 launch tt02_mission_test mission_test.launch.py mission:=park camera:=false [dry_run:=false] [run:=true]
```

안전 규칙
- 실제 PWM 시험 전 다른 PWM/ROS 출력 프로세스가 없는지 확인: `ps -ef | grep -Ei 'pwm|pololu|drive|teleop'` (`_t2go`가 자동 확인). 중복 출력은 알려진 문제.
- Pololu SEL을 M(수동)으로 돌리는 것은 **정지가 아닙니다.** 멈출 땐 Ctrl+C 또는 차를 들어 올림.
- 부팅 설정·pinmux·PWM sysfs·전원 설정은 도균 확인 없이 바꾸지 않음.

## 5. 녹화 규칙

- **모든 주행은 카메라(압축)·LiDAR·엔코더를 같이 녹화합니다.** 셋 중 하나라도 없으면 출발도 녹화도 하지 않습니다(`_t2check_sens`).
- 녹화 토픽 목록: `aliases.sh`의 `T2_REC_TOPICS` (카메라 compressed, camera_info, /scan, /encoder/hz, 차선·추종·회피·주차 상태, drive 출력, /rosout).
  - [미확인→할 일] 12-03 기준 `/odom`, `/lidar_odom/state`가 목록에 없습니다. LiDAR odom을 쓰는 주차·회피 분석에 필요하므로 추가 필요.
- 녹화 폴더 `~/tt02_claude/bags/<미션>_<모드>_<MMDD_HHMMSS>[_태그]/` 옆에 그때 쓴 `*_lane_test.yaml`, `*_park.yaml`/`*_avoid.yaml`, `*_tegrastats.txt`, `*_rec.log`가 같이 저장됩니다. 설정 재현은 이 yaml로 합니다.
- 리모컨 수동 주행 녹화: `t2rec 이름`.

### 카메라는 압축 영상이 기본 (도균 규칙 12-03)

- 카메라를 받는 노드(`lane_points`, `tt02_perception` lane/scene, 녹화)는 **`/camera/image_raw/compressed`만** 받습니다. 원본 `/camera/image_raw`(한 장 0.9 MB)는 쓰지 않습니다.
- 이유 [측정 12-03, 차 정지·dry_run]: 원본 영상은 CPU가 바쁘면 노드에 닿기 전에 사라집니다. 부하 없음 29.6 Hz → CPU 3코어 부하 23.9 Hz → 같은 부하에서 원본 구독이 하나 더 있으면 7.9 Hz. 압축 영상은 같은 부하에서도 29.8 Hz. 12-03 오전 차선이 13 Hz였던 원인입니다. 압축으로 바꾼 뒤 녹화 + CPU 3코어 부하에서 차선 29.8 Hz, /drive 29.4 Hz.
- `lane_points`는 yaml에 `image_type: raw`가 있어도 **무시하고 압축으로 받으며 시작할 때 ERROR 로그를 냅니다.** 원본을 꼭 써야 할 때만 `allow_raw: true`(그때도 ERROR 로그).
- 녹화도 원본으로 바꾸지 않습니다(`_t2check_sens` 12-03 수정: 압축 토픽이 잠깐 안 보여도 5번 다시 확인, 원본으로 대체하지 않음).
- 경위: 11-25 실차 1차 시험 패키지(커밋 e336571)에서 코드 기본값은 compressed였지만 `lane_test.yaml`이 `image_type: raw`("JPEG 풀기 안 해서 가벼움")로 덮어썼고, 12-03까지 그대로였습니다. JPEG 풀기는 한 장 약 333 Hz 상당이라 부담이 작습니다 [측정].

## 6. bag 보는 법

```bash
ros2 bag info ~/tt02_claude/bags/park_run_1203_140647          # 길이, 토픽별 개수
ros2 bag play ~/tt02_claude/bags/park_run_1203_140647 --clock   # 재생 (다른 터미널에서 ros2 topic echo /park/state)
ros2 topic echo /park/state --once
```
- **rviz2**: `rviz2` → Fixed Frame `laser`, `/scan` LaserScan 추가, `/camera/image_raw/compressed` Image 추가(compressed transport).
- **Foxglove Studio**(노트북에서 편함): `.mcap` 파일을 그대로 열면 됩니다. 영상·LiDAR·숫자 그래프(`/park/state.data[0]` 등)를 같이 볼 수 있습니다.
- **노드 다시 돌려 보기(차 없이)**: `ros2 launch tt02_mission_test mission_test.launch.py mission:=park replay:=true` + `ros2 bag play ...` (카메라·drive를 켜지 않음).
- 분석 스크립트(`tt02_claude/tools/`):
  - `eval_lidar_odom.py` — 녹화로 LiDAR odom 방향·거리 평가
  - `an_avoid_runs.py` — 회피 run 요약
  - `topic_rate.py`, `car_monitor.py`, `monitor.sh` — 토픽 Hz·부하 보기
  - `enc_meter.py`, `enc_dist_run.py`, `straight_test.py` — 엔코더 환산·직진 시험
  - `replay_bag.sh`, `view_camera.sh`, `icp_timing.py`, `load_test/`, `fused/`(TensorRT 엔진 만들기·비교)

## 7. 아직 이 브랜치에 합치지 않은 원격 브랜치

| 브랜치 | 내용 | 상태 |
|---|---|---|
| `claude/project-thread-n77amx` (143b3f9, 12-01) | `tt02_mission` 신호등 go gate(미션 10) + 설정·테스트 | 차 코드에 없음. 상태머신 작업 때 합칠 것 |
| `claude/project-thread-ebyw9j` (86abd89, 12-02) | `tools/avoid_numba` 회피 numba 벤치·체크리스트 | 내용은 이미 `tt02_mission_test`에 반영됨(lattice_*_nb.py) |

## 8. 하드웨어 값 (Jetson 기록, 실제 차에서 다시 확인하고 쓸 것)

- 조향: pin 33, 500 Hz, 우 1345 / **중앙 1604** (12-02, 10월 1600 → 1561 → 1604) / 좌 1840 µs
- 스로틀: PCA9685 CH0, 247 Hz, 중립 1560 µs. 전진↔후진은 중립을 거쳐야 함
- SEL: pin 32, 50 Hz, M 1500 / S 1900 µs
- 엔코더 환산 `enc_k0` = 0.000887 m/카운트 (12-02)
- 예전 값(스로틀 pin 15, 중립 1500, 수신기 AUX SEL)은 쓰지 않음
