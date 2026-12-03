# 시뮬레이터 사용법 (차 없이 시험)

모든 시뮬 결과는 **[시뮬]** 입니다. 실제 차 결과와 섞어 쓰지 않습니다. 상대 비교(방식 A vs B)에 쓰고, 절대 성공률로 쓰지 않습니다.

## 1. 어디에 있나

| 시뮬 | 위치 | 이 repo에 있나 |
|---|---|---|
| 차선·코너 시뮬 `sim_1124` (트랙 도면, 카메라 모형, 차선 추적기, 제어기 전체) | **학교컴** `D:\도균\2026-2 공부\모빌리티응용설계2\TT-02 SECOND PROJECT\sim_1124` | **없음** (Jetson에서 접근 불가). 도균이 학교컴에서 복사해 `sim/sim_1124/`에 넣어야 함 (아래 3절) |
| 3단계 코너 비교 `lane_sim3_1130` (`human_sim.py`, `sim3.yaml`) | claude.ai 프로젝트 파일 `lane_eval_1130/sim3/` | `sim/lane_sim3_1130/` (단, `run_corner.py`, `world.py`와 `sim_1124`가 있어야 돎) |
| 회피 플래너 비교 `avoid_sim.py` (E 격자 DP / C Frenet / A 차선변경) | 프로젝트 파일 `avoid_sim_1130/` | `sim/avoid_sim_1130/avoid_sim.py` |
| 주차 폐루프 시뮬 (`sim_closed.py`, `park_geom.py`, `montecarlo.py`, `sim_real1124.py`) | 프로젝트 파일 `parking_1201/` | `sim/parking_1201/` |
| 학교컴 사본 녹화 (12-01) | `G:\다른 컴퓨터\학교컴\...\TT-02 SECOND PROJECT\tt02_bags_1201` = 노트북 `C:\Users\DOGYUN\Documents\TT-02\tt02_bags_1201` | 없음 (bag) |

## 2. 실행

Python 3.10+ , `numpy`, `scipy` (회피), `matplotlib`(그림). numba는 선택.

```bash
# 주차 (12-01 계획판 park_core, ros2/tt02_park/ 안의 사본을 씀. 차 코드 park_core와 약간 다름 — PARKING.md 참고)
cd sim/parking_1201
python3 park_geom.py              # 도면 칸 기준 전진/후진 기하 검토
python3 sim_closed.py 600          # 폐루프 전진 만점 확률 (r_plan 0.80~1.00 비교 -> closed_rplan.json)
python3 sim_real1124.py 400        # 11-24 녹화로 잰 칸 치수로 다시 (12-01 줄자 실측 50x60 cm는 도면과 같음 -> 도면판이 유효)

# 회피
cd sim/avoid_sim_1130
python3 avoid_sim.py               # 파일 머리 주석의 플래너 설명·옵션 참고
```

차 코드와 같은 계산 코어를 시뮬에 넣으려면 `src/tt02_mission_test/tt02_mission_test/park_core.py`(차 판)를 `sim/parking_1201/ros2/tt02_park/tt02_park/park_core.py` 자리에 복사해 돌리면 됩니다. 두 판의 설정 키가 다를 수 있으니 `DEFAULT_CFG`부터 비교하세요.

## 3. 학교컴 sim_1124 옮기기 (도균)

학교컴에서 Git Bash 또는 PowerShell:
```bash
git clone https://github.com/DO-GYUN-KIM/tt02_ws.git
cd tt02_ws && git checkout claude/project-thread-j7bnub
# "D:\도균\2026-2 공부\모빌리티응용설계2\TT-02 SECOND PROJECT\sim_1124" 폴더를 sim/sim_1124 로 복사 (bag·영상·npz 큰 파일 제외)
git add sim/sim_1124 && git commit -m "Add sim_1124 lane simulator" && git push
```
Git이 어려우면 sim_1124 폴더를 zip(큰 파일 빼고)으로 Claude 프로젝트에 올려 주면 Claude가 넣습니다.
`sim/lane_sim3_1130/sim3.yaml`의 `sim_dir`는 학교컴 절대경로라, 옮긴 뒤 `sim/sim_1124`로 바꿔야 합니다.

## 4. 지금까지 시뮬에서 나온 것 (요약, 모두 [시뮬])

- 주차: 도면 칸(50×60 cm) 폐루프 전진 만점 약 98~99%(기본 오차), 오차 2배 87~91%. 같은 문서의 단순 비교에서 전진 한 번 85%·40%, 후진 한 번 96%·62%(기본·오차 2배). 출처 `parking_1201/주차_공략_선택지_1201.md`, `녹화분석_1201.md`.
- 회피 E: 기준 무충돌 통과 68%. 크게 흔드는 값은 상자 크기와 위치 오차(2배면 −10%p). 길이 없으면 멈추지 않고 가장 덜 부딪히는 길로 감(정지 = 주행 실패). 출처 `avoid_sim_1130/결과_차없이검증_1130.md`.
- 차선 코너: center vs inside(B) vs inner(F) 비교는 `lane_eval_1130/` 결과와 12-01 실차(center 2/2 이탈, inner 3/4 통과)를 같이 봐야 합니다.
