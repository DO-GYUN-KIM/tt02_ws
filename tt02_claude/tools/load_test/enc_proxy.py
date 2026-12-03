# 엔코더 대리. 진짜 encoder_node 코드(읽기 스레드 + QuadDecoder + 50 Hz 발행)를 그대로 쓰되,
# GPIO 대신 파이프에서 가짜 쿼드러처 에지를 읽는다 (GPIO를 열지 않음: 다른 프로세스와 충돌 없음).
# 에지 공급은 별도 프로세스(enc_feed)가 함 -> 그 CPU는 커널 몫이라 보고 노드 합계에서 뺀다.
# 사용: python3 enc_proxy.py <에지/초, 4X 카운트 기준. 1150 ≈ 1.0 m/s [계산: 1600 ≈ 1.39 m/s]>
import os, sys, time, multiprocessing as mp, rclpy
from tt02_drive import encoder_node as E
from tt02_drive.speed_loop import QuadDecoder

RATE = float(sys.argv[1]) if len(sys.argv) > 1 else 1150.0
LA, LB = 106, 144

def feed(wfd, rate):
    os.nice(0)
    seq = 0; st = [(LB, 1), (LA, 1), (LB, 0), (LA, 0)]   # 전진 00->01->11->10->00
    t0 = time.monotonic(); dt = 1.0 / rate
    while True:
        line, rising = st[seq % 4]; seq += 1
        ev = E.LineEvent(timestamp_ns=time.monotonic_ns(), id=1 if rising else 2, offset=line, seqno=seq, line_seqno=seq)
        os.write(wfd, bytes(ev))
        nxt = t0 + seq * dt; d = nxt - time.monotonic()
        if d > 0: time.sleep(d)

class EncProxy(E.EncoderNode):
    def _open_line(self):
        r, w = os.pipe()
        self.feeder = mp.Process(target=feed, args=(w, RATE), daemon=True, name='enc_feed'); self.feeder.start()
        self.qd = QuadDecoder(self.line, 0, 0, self.direction)
        return r

def main():
    rclpy.init(args=['--ros-args', '-p', f'line:={LA}', '-p', f'line_b:={LB}'])
    n = EncProxy()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
if __name__ == '__main__': main()
