# LiDAR 차로별 장애물 (obstacle_node). 복도 = 차 정면으로 곧게 뻗은 띠 (직선에서만 의미 있음)
std_msgs/Header header
bool detected
bool in_lane              # 내 차로 복도 안에 앞쪽 장애물이 있는지
float32 x_m               # 내 차로 앞쪽 가장 가까운 덩어리까지 거리 (LiDAR 기준)
float32 y_m               # 그 덩어리 횡위치 (+ 좌측)
float32 width_m
float32 bearing_rad       # 0 전방, +pi/2 좌측
float32 left_x_m          # 왼쪽 옆 차로(+흰선 간격) 앞쪽 가장 가까운 덩어리 거리, 없으면 -1
float32 right_x_m         # 오른쪽 옆 차로 앞쪽 가장 가까운 덩어리 거리, 없으면 -1
bool left_beside          # 왼쪽 옆 차로, 차 옆 창(뒤범퍼~앞쪽 조금)에 점이 있음 = 상자를 옆으로 지나는 중
bool right_beside
