# LiDAR 전방 물체 (가장 가까운 클러스터)
std_msgs/Header header
bool detected
bool in_lane              # 현재 차로 복도 안인지
float32 x_m               # 차체 기준 전방 거리
float32 y_m               # 차체 기준 횡위치 (+ 좌측)
float32 width_m
float32 bearing_rad       # 0 전방, +pi/2 좌측, 통과 판단용
