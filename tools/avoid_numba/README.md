# 회피 계획기 numba 판 Jetson 적용 준비 (12-02)

목적: Jetson의 회피 계획 시간(12-01 bag 재생 중앙값 21 ms, 최대 149 ms)을 줄인다. 클라우드 PC에서 numba 판은 같은 경로를 내며 중앙값 0.4 ms, 상위 5 % 6.1 ms였다(11-30, 23,952회 비교 차이 0).

## 파일
- `lattice_dp_nb.py`: 격자 DP 핵심(edge_cost, dp, backtrack). avoid_sim 없이 단독 import. 원본은 avoid_sim_1130/planE_nb.py.
- `check_numba.sh`: Jetson 읽기 전용 점검(numba 설치 여부, 회피 코드 위치, 이미 numba를 쓰는지).
- `JETSON_PROMPT.md`: Jetson Claude에게 그대로 줄 작업 지시.

## 적용 순서 (차는 움직이지 않음)
1. check_numba.sh 실행 → numba 유무, 현재 판 확인
2. numba 없으면 설치(도균 확인 후, sudo 필요할 수 있음)
3. 회피 노드에 `planner_impl: python | numba` 설정 추가, 기본 python 유지. numba import 실패 시 자동으로 python 판 사용, 노드 시작 때 한 번 미리 계산(약 0.15 s 번역)
4. 같은 입력으로 두 판을 비교하는 bag 재생 시험: 경로 차이 최대값, 길 있음/없음 불일치 수, 시간(중앙값·상위 5 %·최대)
5. 차이 0이면 config를 numba로 바꿈(빌드 불필요한 YAML). PWM 시험은 별도
