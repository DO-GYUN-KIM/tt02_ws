# Jetson Claude용 작업 지시: 회피 계획기 numba 판 적용 (12-02 준비)

도균(비전공자, 한국어 합니다체, 쉬운 말)이 요청한 작업이다. 목표는 회피 노드의 격자 DP 계산을 numba 판으로 바꿀 수 있게 하고, 같은 경로가 나오는지 확인한 뒤 계산 시간을 줄이는 것이다. **차를 움직이지 않는다. PWM을 내지 않는다. 부팅·전원·PWM 설정은 건드리지 않는다.**

## 0. 안전
- `ps -ef | grep -Ei 'pwm|pololu|drive|teleop|lane|avoid' | grep -v grep` 결과를 보고 주행 관련 프로세스가 있으면 멈추지 말고 "지금 주행 중인지" 도균에게 묻는다. 빌드·bag 재생은 주행이 끝났을 때만 한다.
- 기존 동작은 바꾸지 않는다. 새 설정의 기본값은 지금과 같은 python 판이다.

## 1. 파일 받기
`cd ~/tt02_ws && git fetch origin claude/project-thread-ebyw9j && git show FETCH_HEAD:tools/avoid_numba/lattice_dp_nb.py > /tmp/lattice_dp_nb.py` 처럼 가져온다(같은 폴더에 check_numba.sh, README.md). 지금 작업 가지(branch)를 바꾸지 않는다.

## 2. 점검 (읽기만)
`bash check_numba.sh` 결과를 요약 보고한다: numba 설치 여부·버전, numpy 버전과 위치(apt인지 pip인지), 회피 노드 파일 위치, 이미 numba를 쓰는지.

## 3. numba가 없으면
- numpy가 apt(/usr/lib/python3/dist-packages)이면 `sudo apt install python3-numba`가 1순위, pip numpy 2.x이면 apt numba와 안 맞을 수 있으니 `pip install --user --break-system-packages numba`. **sudo나 설치 전에 도균에게 한 줄로 확인받는다.**
- 설치 후 `python3 -c "import numba, numpy; print(numba.__version__, numpy.__version__)"`.

## 4. 노드에 연결
- 회피 노드가 쓰는 계획 함수(시뮬 plan_E를 옮긴 것)를 찾는다. 그 옆에 lattice_dp_nb.py를 두고, config(YAML)에 `planner_impl: python`(기본) / `numba` 선택을 추가한다.
- numba 판 호출은 avoid_sim_1130/planE_nb.py의 plan_Enb와 같은 방식이다: 줄(st)·옆 값(dset)·거리장(edt)·격자 원점과 칸 크기·직전 경로(pS, pD)·가중치·곡률 한계·여유·차체 원 정보를 넘기고 dp → backtrack. 노드에 이미 있는 값(config)을 그대로 쓴다. 새 숫자를 코드에 박지 않는다.
- import 실패 시 자동으로 python 판을 쓰고 로그에 남긴다. 노드 시작 때 빈 거리장으로 한 번 미리 호출해 번역 시간(약 0.15 s)을 주행 전에 끝낸다.

## 5. 같은 답 확인 (bag 재생, PWM 없음)
- 11-24 상자 녹화(12-01에 회피 dry run에 쓴 것)를 재생하며 매 계획마다 두 판을 모두 돌린다.
- 보고: 계획 횟수, 길 있음/없음 불일치 수, 경로 차이 최대값(m), 각 판의 시간 중앙값·상위 5 %·최대(ms), 첫 호출 시간.
- 불일치가 0이고 경로 차이가 1 mm 미만이면 통과.

## 6. 끝
- 통과하면 config 기본값은 그대로 두고, 도균이 `planner_impl: numba`로 바꾸는 한 줄 방법을 알려 준다(빌드 필요 여부 포함).
- 결과를 결론 먼저, 측정/추정 구분해서 짧게 보고한다.

## 7. 추가: 계획 시간 벤치마크 (시뮬만, ROS·PWM 없음)
`cd tools/avoid_numba/bench && python3 jetson_bench.py` (scipy·numba 필요). 주행 중이 아닐 때만. 결과 JSON을 그대로 보고하고, `nproc`, `nvpmodel -q`, 실행 중 다른 노드가 있었는지 함께 적는다.
