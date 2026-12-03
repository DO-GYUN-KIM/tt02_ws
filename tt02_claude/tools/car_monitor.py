#!/usr/bin/env python3
"""TT-02 실시간 모니터. 구독만 한다(아무것도 publish 안 함 -> PWM/주행에 영향 없음).

사용:  python3 car_monitor.py            # 5 Hz로 화면 갱신(대시보드)
       python3 car_monitor.py --line     # 한 줄씩 계속 출력(스크롤)
       python3 car_monitor.py --csv ~/tt02_claude/monitor_log.csv   # 값도 파일에 기록
"""
import argparse
import math
import os
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float32MultiArray, Int8
from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import LaserScan
from tt02_interfaces.msg import LaneInfo, MissionCmd, Obstacle

STALE_S = 1.0  # 이 시간 동안 새 메시지가 없으면 '끊김'으로 표시
DEFAULT_CFG = os.path.expanduser('~/tt02_ws/src/tt02_bringup/config/tt02.yaml')
OWN = {1: '왼', -1: '오', 0: '?'}
LIDAR_YAW = 0.0  # main()에서 설정 파일의 obstacle.lidar_yaw_offset_rad 로 덮어씀


def read_lidar_yaw(path):
    try:
        import yaml
        with open(path) as fh:
            return float(yaml.safe_load(fh)['obstacle']['ros__parameters']['lidar_yaw_offset_rad'])
    except Exception:
        return 0.0


class Monitor(Node):
    def __init__(self):
        super().__init__('car_monitor')
        self.d = {}   # 토픽 이름 -> (마지막 메시지, 수신 시각, 최근 수신 시각 목록)
        specs = [
            ('perception/lane', LaneInfo, 10),
            ('lidar/obstacle', Obstacle, 10),
            ('mission/cmd', MissionCmd, 10),
            ('mission/target_line', Int8, 10),
            ('drive_auto', AckermannDriveStamped, 10),
            ('drive', AckermannDriveStamped, 10),
            ('drive/output_us', Float32MultiArray, 10),
        ]
        for name, typ, qos in specs:
            self.create_subscription(typ, name, lambda m, n=name: self.on(n, m), qos)
        self.create_subscription(LaserScan, 'scan', lambda m: self.on('scan', m),
                                 qos_profile_sensor_data)

    def on(self, name, msg):
        t = time.monotonic()
        old = self.d.get(name)
        ts = (old[2] if old else [])
        ts.append(t)
        self.d[name] = (msg, t, [x for x in ts if t - x < 2.0])

    def get(self, name):
        e = self.d.get(name)
        if e is None:
            return None, None, 0.0
        age = time.monotonic() - e[1]
        hz = len(e[2]) / 2.0 if age < 2.0 else 0.0
        return e[0], age, hz


def f(x, fmt='{:+.3f}'):
    return fmt.format(x) if x is not None else '  --  '


def snapshot(node):
    s = {}
    lane, a, hz = node.get('perception/lane')
    s['lane'] = (lane, a, hz)
    s['obs'] = node.get('lidar/obstacle')
    s['mis'] = node.get('mission/cmd')
    s['tgt'] = node.get('mission/target_line')
    s['auto'] = node.get('drive_auto')
    s['drv'] = node.get('drive')
    s['out'] = node.get('drive/output_us')
    s['scan'] = node.get('scan')
    return s


def scan_min_front(scan, half_deg=30.0):
    """정면 +-half_deg 안의 최소 거리(m). 방향 기준은 라이다 장착(yaw)에 따라 다를 수 있어 참고용."""
    if scan is None:
        return None
    best = None
    for i, r in enumerate(scan.ranges):
        if not (scan.range_min < r < scan.range_max):
            continue
        ang = math.degrees(scan.angle_min + i * scan.angle_increment + LIDAR_YAW)
        ang = (ang + 180.0) % 360.0 - 180.0
        if abs(ang) <= half_deg and (best is None or r < best):
            best = r
    return best


def fresh(age):
    return age is not None and age < STALE_S


def render(s):
    L = []
    lane, la, lhz = s['lane']
    if lane is None or not fresh(la):
        L.append('차선  : 메시지 없음/끊김 (lane_node 확인)')
    else:
        v = 'OK ' if lane.valid else '잃음'
        L.append(f'차선  : {v}  횡오차 {lane.lateral_m*100:+6.1f} cm(+좌)  헤딩 {math.degrees(lane.heading_rad):+5.1f}°  '
                 f'곡률 {lane.curvature:+.2f}/m  신뢰 {lane.confidence:.2f}  '
                 f'흰선 {lane.lines_seen}개  추종선 {OWN.get(lane.own_line, lane.own_line)}  [{lhz:.0f} Hz]')
    o, oa, ohz = s['obs']
    if o is None or not fresh(oa):
        L.append('장애물: 메시지 없음/끊김 (obstacle_node 확인)')
    else:
        side = (f'좌차로 {f(o.left_x_m if o.left_x_m >= 0 else None, "{:.2f}")} m{"(옆)" if o.left_beside else ""}  '
                f'우차로 {f(o.right_x_m if o.right_x_m >= 0 else None, "{:.2f}")} m{"(옆)" if o.right_beside else ""}')
        if o.detected:
            L.append(f'장애물: ★내차로  전방 {o.x_m:.2f} m  횡 {o.y_m*100:+5.0f} cm(+좌)  폭 {o.width_m*100:.0f} cm  {side}  [{ohz:.0f} Hz]')
        else:
            L.append(f'장애물: 내차로 없음  {side}  [{ohz:.0f} Hz]')
    sc, sa, shz = s['scan']
    mf = scan_min_front(sc) if fresh(sa) else None
    L.append(f'라이다 : {"정상" if fresh(sa) else "끊김"} [{shz:.0f} Hz]  정면±30°(yaw {math.degrees(LIDAR_YAW):+.0f}° 보정) 최근접 {f(mf, "{:.2f}")} m')
    m, ma, _ = s['mis']
    tgt, ta, _ = s['tgt']
    if m is None or not fresh(ma):
        L.append('미션  : 메시지 없음/끊김 (mission_node 확인 - lane_only면 정상)')
    else:
        tl = {0: '기본 흰선', 1: '왼쪽 흰선', -1: '오른쪽 흰선'}.get(m.target_line, str(m.target_line))
        L.append(f'미션  : 상태 {m.state:<10} 목표선 {tl}  명목속도 {m.speed_mps:.2f}  정지명령 {"예!" if m.stop else "아니오"}')
    au, aa, _ = s['auto']
    if au is not None and fresh(aa):
        L.append(f'제어  : 조향 {math.degrees(au.drive.steering_angle):+5.1f}° ({au.drive.steering_angle:+.3f} rad)  속도명령 {au.drive.speed:.2f}')
    else:
        L.append('제어  : drive_auto 없음/끊김 (controller 확인)')
    out, oua, _ = s['out']
    if out is not None and fresh(oua) and len(out.data) >= 2:
        L.append(f'PWM출력: 조향 {out.data[0]:.0f} µs (우1345/중앙1561/좌1840)  스로틀 {out.data[1]:.0f} µs (중립1560)')
    else:
        L.append('PWM출력: drive/output_us 없음/끊김 (drive 노드 꺼짐?)')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--line', action='store_true', help='화면 지우지 않고 계속 아래로 출력')
    ap.add_argument('--csv', help='이 경로에 값을 기록(5 Hz)')
    ap.add_argument('--hz', type=float, default=5.0)
    ap.add_argument('--config', default=DEFAULT_CFG, help='lidar yaw를 읽을 tt02.yaml (bag 재생 시 bag의 yaml)')
    ap.add_argument('--lidar-yaw', type=float, help='라이다 yaw 오프셋(rad) 직접 지정')
    args = ap.parse_args()
    global LIDAR_YAW
    LIDAR_YAW = args.lidar_yaw if args.lidar_yaw is not None else read_lidar_yaw(args.config)

    rclpy.init()
    node = Monitor()
    csv = None
    if args.csv:
        csv = open(args.csv, 'a', buffering=1)
        csv.write('t,lane_valid,lateral_m,heading_rad,curv,obs_det,obs_x,obs_y,mission_state,target_line,steer_rad,speed_cmd,steer_us,thr_us\n')
    period = 1.0 / args.hz
    nxt = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if time.monotonic() < nxt:
                continue
            nxt = max(nxt + period, time.monotonic())  # 밀렸으면 몰아서 찍지 않음
            s = snapshot(node)
            lines = render(s)
            if args.line:
                print(time.strftime('%H:%M:%S') + '\n  ' + '\n  '.join(lines), flush=True)
            else:
                sys.stdout.write('\033[H\033[J' + time.strftime('TT-02 모니터 %H:%M:%S  (Ctrl+C 종료, 읽기 전용)') + '\n\n' + '\n'.join(lines) + '\n')
                sys.stdout.flush()
            if csv:
                lane = s['lane'][0]; o = s['obs'][0]; m = s['mis'][0]; au = s['auto'][0]; out = s['out'][0]
                csv.write(','.join(str(x) for x in [
                    f'{time.time():.3f}',
                    int(lane.valid) if lane else '', lane.lateral_m if lane else '', lane.heading_rad if lane else '', lane.curvature if lane else '',
                    int(o.detected) if o else '', o.x_m if o else '', o.y_m if o else '',
                    m.state if m else '', m.target_line if m else '',
                    au.drive.steering_angle if au else '', au.drive.speed if au else '',
                    out.data[0] if out and len(out.data) > 1 else '', out.data[1] if out and len(out.data) > 1 else '']) + '\n')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
