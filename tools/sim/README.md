# 차선 추종 오프라인 시뮬레이터 (10-20)

차를 못 굴릴 때 제어 방식을 **서로 비교**하려고 만든 간단한 운동학 모델. 절대값(몇 cm)은 실제와 다를 수 있음.
트랙 치수, 실제 속도, 카메라 지연, 서보 속도는 [가정]. 차 코드는 바꾸지 않음.

- `lane_sim.py`: 차량 모델 + lane_detect 흉내(2차식 맞춤) + controller_node.py의 stanley / pure_pursuit 식
- `python3 tools/sim/lane_sim.py`: 기본 설정(10-20 1511 실행값)으로 트랙 4개 돌림
