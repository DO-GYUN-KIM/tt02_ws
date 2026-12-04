"""조향 서보 끝값 찾기 (12-03, 도균): 차를 들어 올린 상태에서 조향 PWM만 10 µs씩 늘려 봄. 스로틀은 속도 0(중립).
drive 노드를 steer_us [1250, 1604, 1950] / steer_angle_rad [-1, 0, 1] 로 켠 상태에서 /drive 로 직접 명령 (t2steer_limit_test 가 켬).
조작: Enter = 다음 단계(10 µs 더) / b = 한 단계 되돌려 다시 / q 또는 Ctrl+C = 중앙으로 돌리고 끝.
단계마다 hold 초만 그 값을 주고 중앙(1604)으로 돌아감 (서보 과열 방지). 절대 한계 1950 / 1250 µs.
사용: python3 steer_limit_test.py left|right [hold=1.5]"""
import sys, time, select, termios, tty, os, datetime
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped

side = sys.argv[1] if len(sys.argv) > 1 else 'left'
hold = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
CEN, HI, LO = 1604.0, 1950.0, 1250.0
start, step = (1840.0, 10.0) if side == 'left' else (1345.0, -10.0)


def us_to_angle(us):
    return (us - CEN) / (HI - CEN) if us >= CEN else (us - CEN) / (CEN - LO)


rclpy.init(); n = rclpy.create_node('steer_limit_test')
pub = n.create_publisher(AckermannDriveStamped, '/drive', 10)


def send(us, dur):
    end = time.time() + dur
    while time.time() < end:
        m = AckermannDriveStamped(); m.drive.steering_angle = float(us_to_angle(us)); m.drive.speed = 0.0
        pub.publish(m); rclpy.spin_once(n, timeout_sec=0.02); time.sleep(0.03)


def key(timeout):
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if r else None


old = termios.tcgetattr(sys.stdin)
cur = start - step                      # 첫 Enter 에서 start(지금 끝값)부터
tried = []
try:
    tty.setcbreak(sys.stdin.fileno())
    print(f'\n== 조향 끝값 찾기: {side}, 시작 {start:.0f} µs, 한 번에 {abs(step):.0f} µs, 단계마다 {hold:.1f}초 후 중앙 {CEN:.0f}')
    print('   Enter = 다음 / b = 한 단계 전 값 다시 / q = 끝 (바퀴가 더 안 꺾이거나 서보 소리가 나면 b 나 q)\n')
    while True:
        send(CEN, 0.2)
        k = key(0.2)
        if k is None:
            continue
        if k in ('q', 'Q'):
            break
        if k in ('b', 'B'):
            cur = max(min(cur - step, HI), LO) if tried else cur
        elif k in ('\n', '\r', ' '):
            nxt = cur + step
            if nxt > HI or nxt < LO:
                print(f'   !! 절대 한계 {HI:.0f} / {LO:.0f} µs 에 닿음. 더 안 감'); continue
            cur = nxt
        else:
            continue
        tried.append(cur)
        print(f'   >>>>>>>>>>  {cur:.0f} µs  <<<<<<<<<<   ({hold:.1f}초 동안 꺾음)', flush=True)
        send(cur, hold)
        print(f'              중앙 {CEN:.0f} 으로 돌아옴. Enter=다음 {cur + step:.0f} / b=다시 {cur - step:.0f} / q=끝', flush=True)
except KeyboardInterrupt:
    pass
finally:
    send(CEN, 0.5)
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
    n.destroy_node(); rclpy.try_shutdown()
print(f'\n== 끝. 시험한 값: {", ".join("%.0f" % v for v in tried) or "-"}')
try:
    v = input('찾은 끝값 µs (바퀴가 더 안 꺾이기 직전 값, 모르면 Enter): ').strip()
except EOFError:
    v = ''
log = os.path.expanduser('~/tt02_claude/notes/steer_limit_log.txt')
with open(log, 'a') as f:
    f.write(f'{datetime.datetime.now():%Y-%m-%d %H:%M} {side} 시험 {",".join("%.0f" % x for x in tried)} | 찾은 끝값 {v or "미기록"}\n')
print(f'== 기록: {log}  (tt02.yaml steer_us 는 바꾸지 않았음)')
