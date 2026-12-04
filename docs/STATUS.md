# 현재 상태와 우선순위 (2026-12-03 기준)

표시: [측정] 실차·녹화 / [시뮬] / [설정] / [미확인]. 날짜가 최신인 기록을 우선합니다.

## 일정과 배점

- **최종 평가: 2026-12-15.**
- 배점 (출처: 프로젝트 파일 `eval/주행평가_기준_1130.pdf`, [기록]). 코스 순서대로:

| # | 구간·미션 | 조건 | 배점 |
|---|---|---|---|
| 1 | 출발 | 5 s 안에 출발 | 5 |
| 2 | slow zone 진입 | 3 s 안에 속도 50 % | 10 |
| 3 | 자유 구간 | — | — |
| 4 | 지그재그 slow zone | | 10 |
| 5 | 횡단보도 | 5 cm 이내 정지 | 10 |
| 6 | box 회피 | 부딪힐 때마다 −5 | 15 |
| 7 | 갈림길 A/B | 표지판대로 | 10 |
| 8 | cone | | 15 |
| 9 | slow + stop | 5 cm 이내 정지 | 10 |
| 10 | 신호등 | 초록 뒤 5 s 안에 출발 | 10 |
| 11 | 주차 | 선 접촉마다 −3 | 10 |
| 12 | 시간 | 순위별 15/12/9/6 | 15 |

공통: 차선 이탈 −3, 복귀 실패는 fail, 시도 5회.

## 우선순위 (도균 12-03 15:15 결정)

1. **차선 추종 + 코너** 안정화
2. **장애물 회피**
3. **주차** (송민경 담당 → [PARKING.md](../PARKING.md))
4. 그 뒤에 미션 상태머신(표지판 YOLO, 신호등, 감속 구역, 횡단보도 정지)으로 묶기

지금 차 코드에는 **미션 상태머신이 없습니다.** 미션마다 따로 켭니다(`t2PWM_lane_run`, `t2PWM_avoid_run`, `t2PWM_park_run`). 신호등 gate는 원격 브랜치 `claude/project-thread-n77amx`에만 있습니다.

## 미션별 상태

| 미션 | 지금 코드 | 최근 실차 결과 | 열린 문제 |
|---|---|---|---|
| 차선·코너 | `tt02_lane_follow`: 학습 차선 TensorRT(fused) → perline 추적기(12-03, numba) → PP2. 코너 방식 `corner_mode` center/inside/inner. 12-03 area 모델(`lane_source: area`) 시험 중 | 12-01: center 2/2 1번 코너 이탈, inner 3/4 상자 구간까지 통과 [측정, n 작음]. 12-03 perline·area 녹화 4개 (`lane_run_1203_*`) | area fused 엔진 적용(12-03 17:50, `area_engine_io: fused`, 녹화 200장 yolo_raw와 영역 IoU 0.998). 압축 입력·녹화·dry_run에서 area 차선 27.6 Hz(yolo_raw 25.6 Hz), CPU 3코어 부하 24.9 Hz(23.0 Hz) [측정]. 이제 lane_points가 거의 100% busy라 다음 한계. 12-03 135426_area는 raw 영상 녹화 버그로 비교 불가(aliases 12-03 수정) |
| 회피 | `tt02_mission_test/avoid_node`: 격자 DP(E) numba, 방향 격자 sl3(기본 on), avoid B(12-03 `psi_gate_deg 10`, `edge_margin 0.05`), `odom_source: lidar` | 12-03 avoid 144046: "nosl3"인데 로그는 sl3, 47 s 동안 회피 안 끝남 [측정]. 실차에서 sl3 numba SystemError → E로 fallback | sl3 오류, nosl3 인자 미적용 |
| 주차 | `park_run_node` 전진 한 번 + 카메라 흰 가로선 + LiDAR 옆 칸, 폐루프 | 12-01 5회 TURN→STOP (칸 안인지 [미확인]), 12-03 140647 SEARCH 29 s 머묾 | [PARKING.md](../PARKING.md) |
| 위치 추정 | `lidar_odom_node`(12-03): 엔코더+조향 예측 → ICP → 벽 각도 보정 → `/odom` | 직진 녹화 2회 방향 오차 1° 안, 처리 중앙 20~34 ms [측정] | `/odom`, `/lidar_odom/state`가 녹화 토픽에 없음 |
| 하드웨어 | 조향 중앙 1604 µs(12-02), `enc_k0` 0.000887 | 1604에서 직진 방향 +1.4/−6° [측정] | 중복 출력 프로세스, 재부팅 후 PWM 유지, 부하별 스로틀 곡선, 센서 TF 보정은 계속 열린 문제 |

## Jetson 부하

12-03 기준 CPU 위주(GPU 여유). 주행 중 Firefox·update-manager를 끄면 카메라 Hz가 20 이상으로 회복됨 [측정 12-03]. 누가 주행 중이면 빌드·bag 분석 금지.

**카메라는 압축 영상이 기본 (도균 규칙 12-03).** 12-03 오전 차선 13 Hz의 원인은 원본 영상(0.9 MB/장)이 CPU 부하에서 손실되는 것이었습니다 [확인됨: 부하 시 원본 23.9 Hz, 원본 구독 2개면 7.9 Hz, 압축 29.8 Hz]. 노드 처리 속도와 DDS 설정(공유메모리 크기, 조각, 전송 방식)은 원인이 아니었습니다 [측정]. 지금은 `lane_points`·perception 노드·녹화가 모두 압축 영상만 받고, `lane_points`는 원본 설정을 무시하며 ERROR를 냅니다(`allow_raw: true`일 때만 원본). 압축 + 녹화 + CPU 3코어 부하에서 차선 29.8 Hz, /drive 29.4 Hz [측정 dry_run]. 자세한 것은 README 5절.

**lane_to_drive 출력 (12-03).** `trigger: steer`: 조향이 들어올 때마다 바로 /drive_auto를 냅니다(전에는 20 Hz 타이머, /drive 상한 19.8 Hz). 재생 시험에서 조향 27.6 Hz → /drive 27.6 Hz [측정]. 되돌릴 때 `trigger: timer`. 다음 한계는 lane_follow(28 Hz 입력에서 CPU 한 코어 100%) [측정].
