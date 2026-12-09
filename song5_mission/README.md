# song5 미션 상태머신 (12-09)

Jetson 에는 아직 안 올림. `install_song5.sh` 는 도균이 말할 때만 (song4 를 복사해 song5 를 새로 만듦, song4 그대로).

## 새 파일
- `sm_core.py` 순서 계산 (ROS 없음). `mission_sm_node.py` 게시판 `/mission/state` + 명령 고르기 + 속도 상한
- `cone_core.py`, `cone_node.py` 콘 사이 LiDAR 주행 (AutoRace cone_follow / cone_lane2 옮김)
- `stop_line*.py`, `pitch_check.py`, `config/stop_line.yaml` = PR #12 그대로 (정지선 거리)
- `config/mission.yaml` 미션 순서·도면 구간·속도. `launch/race.launch.py` 전체 실행

## 고친 파일 (song4 대비)
- `mission_base.py`: `mission_gate`/`mission_mode` 파라미터 + `/mission/state` 구독 + `my_turn()` (기본 false = 예전 동작)
- `avoid_node.py`: 차례가 아니면 회피 시작 판단 안 함 + 갈림길 차선 옮기기 지연/직진 폴백/섬 오등록 수정
- `park_run_node.py`: 차례가 되면 SEARCH 시작
- `setup.py`: 새 노드·config·launch
- **갈림길(미션 7) 수정 (v2, 12-09 녹화 검증 반영)**:
  - `tt02_mission_test/fork_core.py`, `fork_node.py`, `mission_sm_node.py`, `sm_core.py`:
    - `/det/boxes[0]` 의 Float32 시각 뭉개짐(128 s 양자화, `135958` B→A 오판 원인) 제거 → 노드 시계(`self.now()`) 기준 통일
    - 무장 전 오검출 조기 확정 버그 수정, 타임아웃 25 s, 확정(`locked`) 뒤에만 `route_side` 반영
    - 회피 시작/갈림길 확정 시 앞 미션에 묶이지 않고 즉시 `회피+갈림길`로 전이해 `route_side` 3.5~7.8 s 지연 제거
    - 단독 `mission_test.launch.py`에서도 `route_side` 발행
  - `tt02_mission_test/avoid_core.py`, `lattice_dp_nb.py`, `lattice_sl3_nb.py`, `avoid_node.py`, `config/avoid.yaml`:
    - 사진 속 노란 육각형 섬을 표지판(`fork_a/b`)·바닥 글자(`road_a/b`) 또는 중앙 얇은 기둥 LiDAR 로 추정해 가상 장애물로 등록
    - 갈림길 확정 시 목표 차선 가중치(`w_d_fork: 6.0`)로 최대한 일찍 옆 차선 이동, `fork_shift_len: 1.9 m`
    - 계획 거리(`goal`) 안의 LiDAR 점은 `4.8 m` 너머라도 누락 없이 기억
    - `check_path()` 로 LiDAR 장애물·가상 섬·바깥 노란선 3원 여유를 최종 승인 조건에 포함 (미달 시 여유 최대 후보 선택 + 경고 로그)
  - `tt02_lane_follow/area_edges.py`, `lane_points_node.py`: `/lane_follow/route_side` 구독, 갈림길 분기/확장 시 `L`(A)/`R`(B) 방향 영역·경계를 우선 선택

## 이미 만든 song5 에 적용
`bash apply_to_song5.sh` (기존 파일 자동 백업 후 `tt02_mission_test`, `tt02_lane_follow`만 재빌드)

## 시험
`cd src/tt02_mission_test && PYTHONPATH=. python3 -m pytest -q test/` (ROS 없이)
