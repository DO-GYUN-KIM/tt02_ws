# song5 미션 상태머신 (12-09)

Jetson 에는 아직 안 올림. `install_song5.sh` 는 도균이 말할 때만 (song4 를 복사해 song5 를 새로 만듦, song4 그대로).

## 새 파일
- `sm_core.py` 순서 계산 (ROS 없음). `mission_sm_node.py` 게시판 `/mission/state` + 명령 고르기 + 속도 상한
- `cone_core.py`, `cone_node.py` 콘 사이 LiDAR 주행 (AutoRace cone_follow / cone_lane2 옮김)
- `stop_line*.py`, `pitch_check.py`, `config/stop_line.yaml` = PR #12 그대로 (정지선 거리)
- `config/mission.yaml` 미션 순서·도면 구간·속도. `launch/race.launch.py` 전체 실행

## 고친 파일 (song4 대비)
- `mission_base.py`: `mission_gate`/`mission_mode` 파라미터 + `/mission/state` 구독 + `my_turn()` (기본 false = 예전 동작)
- `avoid_node.py`: 차례가 아니면 회피 시작 판단 안 함
- `park_run_node.py`: 차례가 되면 SEARCH 시작
- `setup.py`: 새 노드·config·launch

## 시험
`cd src/tt02_mission_test && PYTHONPATH=. python3 -m pytest -q test/` (ROS 없이)
