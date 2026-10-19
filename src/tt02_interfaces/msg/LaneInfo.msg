# 차선 인식 결과 (BEV 기준, 차체 좌표: x 전방, y 좌측, 단위 m)
std_msgs/Header header
bool valid                # 목표 흰선을 찾았는지
float32 lateral_m         # 미리보기 지점에서 목표선의 횡오차 (+ 좌측)
float32 heading_rad       # 목표선 접선 방향
float32 curvature         # 1/m, + 좌회전
float32 lookahead_m       # lateral_m을 잰 전방 거리
uint8 lines_seen          # 보인 흰선 개수
uint8 branch_count        # 윈도우 상단 후보 개수 (2 이상이면 분기 가능성)
float32 confidence        # 0~1, 30 cm 간격 등 치수 검증 결과
int8 own_line             # 따라가는 흰선: +1 왼쪽, -1 오른쪽, 0 아직 모름
float32 centre_lateral_m  # 미리보기 지점에서 트랙 중앙(두 흰선 가운데)의 횡위치 (+ 좌측). own_line이 0이면 의미 없음
