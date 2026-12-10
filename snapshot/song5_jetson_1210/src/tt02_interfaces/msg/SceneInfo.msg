# 카메라 장면 정보 (미션 트리거용)
std_msgs/Header header
float32 brightness        # 0~255 평균 밝기
float32 red_ratio         # 전방 ROI의 빨간 픽셀 비율 (속도 제한 구간)
bool stop_line_seen
float32 stop_line_dist_m  # BEV로 잰 정지선까지 거리
bool barrier_closed
string sign               # "", "exit_now", "one_lap"
float32 sign_confidence
