# mission_manager -> controller
std_msgs/Header header
string state              # LANE, AVOID, SPEED_LIMIT, CORNER, TUNNEL, BARRIER_STOP, ROUNDABOUT, FINISH
int8 target_line          # 차선 변경 요청: +1 왼쪽 흰선, -1 오른쪽 흰선, 0 요청 없음(지금 선 유지)
int8 branch_choice        # 분기에서 0: 그대로, +1: 왼쪽 가지, -1: 오른쪽 가지
bool wall_follow          # 터널 벽 추종 사용
float32 speed_mps         # 명목 속도 (drive가 스로틀 표로 변환)
bool stop                 # true면 정지 (중립/브레이크)
