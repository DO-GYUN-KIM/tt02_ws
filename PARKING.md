# 주차 미션 인수인계 (송민경 담당, 2026-12-03 작성)

표시: [측정] 실차·녹화·줄자 / [도면] 대회 맵 PDF / [CAD] / [시뮬] / [설정] / [가정] / [미확인].
날짜가 최신인 기록이 우선입니다. 이 문서는 12-03까지의 기록을 모은 것이고, 차 상태를 다시 확인한 것은 아닙니다.

## 1. 목표

- **주차할 칸: 가로 3칸 중 2번째(가운데), 2줄 중 1번째(차로에 붙은 줄) = "1행 2열"** [도면].
- 위치: 신호등(10번 미션) 다음, 위쪽 2차로 끝, 진행 방향 **오른쪽** [도면].
- 칸 안쪽 50 cm(차로 방향) × 60 cm(깊이) [측정 12-01 줄자, 도면과 같음]. 선 굵기 약 2 cm [도면].
- 1열·3열(양옆 칸)에 상자 장애물. 상자 20 × 30 × 16(높이) cm, 30 cm 면이 차로 방향 [측정 12-01 도균].
- 칸 앞 약 1 m에 차로를 가로지르는 흰 가로선 [도면: 가로선 가운데 → 칸 왼쪽 선 안쪽 0.996 m].
- 차로는 주차 구역 오른쪽 끝에서 약 46 cm 더 가서 막힘 [도면].
- 차: 길이 37.6 cm(뒷축 앞 32.3, 뒤 5.3), 폭 20.9 cm, 휠베이스 0.257 m [CAD], 최소 회전반경(뒷축) 약 0.74 m [bag].
- 감점: "주차 완료 시" 차체와 겹친 선 하나당 −3점. 들어가는 중에 밟는 것은 감점이 아니라고 읽었음 [미확인: 조교 확인 필요]. 비스듬히 서도 만점인지도 [미확인].

## 2. 지금 차에 들어간 방식 (12-01판 + 12-03 odom 옵션)

**전진 한 번 꺾기 + 근거 "카메라 흰 가로선 + LiDAR 옆 칸" 둘 다 + LiDAR 폐루프.** 도균 12-01 결정.

| 상태 | 하는 일 |
|---|---|
| SEARCH | 차선 추종 그대로 달림. 카메라 흰 가로선 거리(`/lane/white_line_dist`)와 LiDAR 오른쪽 옆 칸 상자 두 개(가운데끼리 1.04 ± 0.15 m)로 칸 위치 추정. 차로 방향·옆 위치는 차선 추종 값(e0, psi0)을 씀 |
| TURN | `entry_require` 근거가 모이고 필요한 곡률이 1/`r_plan`(0.90 m)에 닿으면 오른쪽으로 꺾기 시작. LiDAR로 칸을 다시 재며(폐루프) 원호 곡률로 조향. 속도 `v_turn` 0.30 m/s |
| STOP | 칸 가운데가 차체 가운데 옆(`stop_dist` 0.02 m)에 오면 속도 0. 노드를 다시 켤 때까지 0 유지 |

- 끝 자세는 비스듬히(시뮬 평균 54~65°). 90°로 서려면 후진이 필요 [계산].
- 미션 상태머신이 없어서 노드를 켜자마자 SEARCH(`start_active: true`). 실제 대회 코스에서는 신호등 뒤에 주차 모드로 넘어가는 부분이 따로 필요.

### odom(차 위치) — `odom_source`

| 값 | 내용 |
|---|---|
| `internal` (노드 기본값, 12-03 전 모든 주차 run) | 엔코더 거리 × `enc_k0` + **명령** 조향각으로 자전거 모델 적분. 미끄러짐·실제 바퀴각 차이 반영 안 됨 |
| `lidar` (12-03 도균, `park.yaml`에 설정) | `lidar_odom_node`의 `/odom`: 엔코더+조향 예측 → ICP(위치 30 %, 방향 100 % 반영) → 벽 각도로 방향 보정. `/odom`이 끊기면 엔코더로 이어감. 직진 녹화 2회 방향 오차 1° 안 [측정 12-03]. **주차 실주행에서는 아직 한 번도 안 써 봄** |

## 3. B1 "gap-middle" (12-02 도균 선택, **차에는 아직 안 들어감**)

12-01판 LiDAR 칸 찾기는 "물체 덩어리 가운데 두 개의 간격이 1.04 m"를 봅니다. 상자가 여러 조각으로 잡히거나 먼 물체끼리 쌍이 되면 틀립니다(12-02 143627에서 1.0 s 뒤 0.9 m 튀어 즉시 STOP [측정]).

B1은:
- 차로 기준 오른쪽 띠(`lidar_face_r` 0.12~0.55 m + 몸통 `lidar_body_r` 0.35 m) 안의 점만 씀 → 벽·2행 물체 제외
- 띠 안 점을 앞뒤로 늘어놓고 `lidar_split` 0.20 m보다 벌어지면 다른 물체로 나눔
- 이웃한 두 물체 사이 **빈 공간 폭**이 0.55~1.00 m인 쌍 중 0.775에 가장 가까운 쌍 → 빈 공간 가운데 = 칸 앞뒤 위치, 가까운 물체 면 + 칸 깊이 절반 = 칸 깊이
- 한 번 잡은 칸이 `lidar_jump_max` 0.15 m보다 튀면 그 스캔 무시

결과 [계산, 녹화 재생]: **12-01 녹화 5회 모두 칸 찾음, 15 cm 넘게 튄 적 0회**, 잡은 뒤 앞뒤 위치 변화 4~19 cm(EMA). 12-02 143627은 띠 안에 상자가 없어 "칸 없음" — 맞는 동작.

파일: `tt02_claude/b1_check/` (`b1pkg/park_core.py`, `park_run_node.py`, `park.yaml`, `run_b1.py`, 재생 결과 `b1_state.csv`, `b1_replay.log`).
- 실행(차 코드와 떨어져서 dry 재생): `python3 run_b1.py --ros-args --params-file park.yaml` + 다른 터미널 `ros2 bag play <park bag>`.
- **차에 넣을 때 주의:** b1pkg는 12-03 `odom_source`(LiDAR odom) 추가 전 판입니다. `src/tt02_mission_test/tt02_mission_test/park_core.py`, `park_run_node.py`에 B1 부분(`lidar_mode`, `on_lidar_points`, 위 파라미터)을 옮겨 붙이고 `lidar_mode: gap`을 기본으로. `enc_k0`는 0.000887(차판)로.

## 4. 실차 시험 기록과 실패 원인

| 날짜·녹화 | 결과 | 원인 |
|---|---|---|
| 12-01 park_1201_142045_run | 앞 67 s 정지 → 2차 시도 꺾고 STOP, 옆 칸 상자 바로 옆에 멈춤(칸 밖 추정) | 엔코더 노드를 안 켜고 시작 [측정 로그]. 카메라 흰 가로선을 3.27 m로 잘못 잡음(LiDAR와 1.53 m 어긋남) |
| 12-01 142436 / 142525_1 / park2_142625 | SEARCH → TURN → STOP, 최종 방향 −55~−62° [추정] | 칸 선 안이었는지 [미확인] (영상으로 판정 필요). 매번 "camera/lidar disagree 0.15–0.35 m" 경고 |
| 12-01 park3_142705 | TURN 중 옆 칸 주황 상자 정면으로 다가가 사람이 멈춤 [영상, 추정] | [미확인] |
| 12-02 park_1202_143508 | 0.5~0.9 m만 가고 정지 | 엔코더 1709 Hz가 drive 불감대(1600 Hz)를 넘어 **drive 래치 정지** [측정 로그]. 칸 검사에 못 씀 |
| 12-02 park_1202_143627 | 12-01판: 먼 물체 쌍을 칸으로 잡고 바로 STOP. B1 재생: 칸 없음 | 차 오른쪽 0.12~0.55 m 안에 옆 칸 상자가 없었음 [계산, LiDAR]. 상자 배치·출발 차로 [미확인: 도균 확인 요청 중]. noimg 사본만 있어 영상 확인 불가 |
| 12-03 park_run_1203_140647 | 29 s 동안 SEARCH에서 안 넘어감 | [미확인]. 이 run의 park.yaml에는 `odom_source`가 없음 → `internal`로 돌았음 [측정: 녹화 옆 yaml]. `/odom`·`/lidar_odom/state`는 녹화 토픽에 없음 |

## 5. 관련 파일

| 파일 | 내용 |
|---|---|
| `src/tt02_mission_test/tt02_mission_test/park_run_node.py` | 주차 ROS 노드(이름 `park`). `/park/state` 20 Hz |
| `src/tt02_mission_test/tt02_mission_test/park_core.py` | 계산 코어(ROS 없음, 시뮬과 같은 코드) `ParkController` |
| `src/tt02_mission_test/tt02_mission_test/common.py` | 엔코더 거리, 스캔 → 차 기준 점, 차선 값, `/odom` 따라가기 |
| `src/tt02_mission_test/tt02_mission_test/lidar_odom_{core,node}.py` | LiDAR odom |
| `src/tt02_mission_test/config/park.yaml` | **주차 설정 (빌드 없이 고치고 다시 켜면 됨)** |
| `src/tt02_mission_test/config/lidar_odom.yaml` | LiDAR odom 설정 |
| `src/tt02_mission_test/launch/mission_test.launch.py` | `mission:=park` |
| `src/tt02_lane_follow/tt02_lane_follow/lane_points_node.py`, `trt_seg.py` | 흰 가로선 거리 `white_line()`: fused 엔진 검출 상자 중 stop_line(클래스 2, 점수 ≥ 0.4) 가장 가까운 것의 가운데 픽셀 → 바닥 투영 → 뒷축 앞 x [m] |
| `tt02_claude/b1_check/` | B1 |
| `sim/parking_1201/` | 주차 시뮬 ([docs/SIM.md](docs/SIM.md)) |

### 주요 파라미터 (`park.yaml`)

| 키 | 값 | 근거 |
|---|---|---|
| `entry_require` | `both` | 카메라 + LiDAR 둘 다. 카메라가 선을 못 잡으면 `lidar`로 바꿔 시험 |
| `slot_w`, `slot_d` | 0.50, 0.60 | [측정 12-01] |
| `line_to_slot_x0` | 0.996 | [도면] 흰 가로선 가운데 → 칸 왼쪽 선 안쪽 |
| `lane_to_slot_y1` | 0.2725 | [도면] 차로 가운데 → 칸 입구 선 안쪽 |
| `neigh_pitch` ± tol | 1.04 ± 0.15 | [도면] 옆 칸 상자 가운데 사이 |
| `obst_half` | 0.10 | 상자 깊이 20 cm의 반 |
| `r_plan` | 0.90 | [시뮬] 꺾기 시작 반경 |
| `v_turn`, `decel`, `stop_dist` | 0.30, 0.6, 0.02 | [가정] 정지 거리 시험으로 바꿀 것 |
| `closed_loop` | true | 도균 12-01 |
| `lidar_yaw_offset` | π | [기록 10-20] LiDAR 앞 = laser −x |
| `self_filter_r` | 0.18 | 차 자기 몸 점 거르기 [측정 12-01] |
| `white_line_min/max` | 0.30 / 1.40 | 이 밖의 가로선 거리는 버림 [가정] |
| `enc_k0` | 0.000887 | [측정 12-02] |
| `odom_source` | lidar | 12-03 도균. 되돌리기 `internal` |

### `/park/state` (Float32MultiArray 14개)
`[상태(0 WAIT/1 SEARCH/2 TURN/3 STOP), x, y, 방향(rad), 칸x, 칸y, 근거(0 없음/1 LiDAR/2 카메라), 카메라칸 있음, LiDAR칸 있음, 조향, 속도, 남은 앞거리, e0, psi0]`. 좌표는 노드 시작 위치 기준, 왼쪽 +.

### bag 위치
- Jetson `~/tt02_claude/bags/park_*` (위 표의 녹화, 옆에 `*_park.yaml`·`*_lane_test.yaml`).
- 12-01 녹화 사본: 노트북 `C:\Users\DOGYUN\Documents\TT-02\tt02_bags_1201` = 학교컴 `...\TT-02 SECOND PROJECT\tt02_bags_1201`.
- 12-02 영상 뺀 사본(`*_noimg.mcap`)과 12-01 영상 요약 그림: claude.ai 프로젝트 파일(`bags_1201/sheets/`).

## 6. 시험 절차

1. 트랙에 상자 두 개를 1열·3열 칸 입구 쪽에 놓음(30 cm 면이 차로 방향). 출발은 주차 구역 약 2 m 앞, 위쪽 2차로 가운데. 배치·출발 위치를 사진으로 남김.
2. 터미널 1 `t2sens` → "센서 켜짐".
3. 터미널 2 `t2park` (PWM 없음): 로그에 `카메라 흰 가로선`, `LiDAR 옆 칸 장애물 쌍 찾음`, `park 상태 SEARCH -> TURN -> STOP`이 나오는지. 차는 손으로 밀어 움직임.
4. `t2PWM_park_steer` (바퀴 띄움, 속도 0): 꺾는 방향이 오른쪽인지.
5. `t2PWM_park_run` (실주행): 이상하면 들어 올리고 Ctrl+C. 칸에서 서면 정지 유지. 다시 하려면 Ctrl+C 후 다시 실행.
6. 매 run 뒤: 끝 자세 사진(칸 선과 차체가 보이게) + 녹화 요약에서 카메라·LiDAR·엔코더·`/park/state` 개수가 0이 아닌지.
7. 한 번에 값 하나만 바꿉니다(속도·배터리·출발 위치 같게).

## 7. 열린 질문과 다음 할 일 (제안)

1. 12-03 140647이 SEARCH에 머문 이유 — 녹화의 `/park/state` 7·8번(카메라칸/LiDAR칸 있음)과 `/lane/white_line_dist`로 어느 근거가 안 모였는지 확인.
2. B1을 차 코드에 넣기 (3절 주의 참고) → `t2park` dry → 실주행.
3. `odom_source: lidar`로 첫 주차 실주행. 그 전에 `aliases.sh`의 `T2_REC_TOPICS`에 `/odom /lidar_odom/state` 추가.
4. 카메라 흰 가로선: 모델이 주차 앞 가로선을 stop_line으로 잡는지, 칸 선에도 반응하는지 (12-01 3.27 m 오검출). 카메라/LiDAR 15~35 cm 어긋남 원인.
5. 12-01 STOP 자세가 칸 선 안이었는지 영상으로 판정 → 실제 성공률.
6. 엔코더 과속 래치(12-02 143508): 꺾는 중 속도가 불감대를 넘지 않게 `v_turn`/drive 설정 확인.
7. 조교 확인: 비스듬히 서도 만점인지, 진입 중 선 밟기 감점 여부.
8. 후진 주차(B안, 시뮬 96 %)로 바꿀지 — 지금은 전진 유지가 결정. 전진↔후진은 중립을 거쳐야 함.
9. 미션 상태머신에서 신호등 뒤 주차 모드 진입 조건(우선순위 4번, 나중).
