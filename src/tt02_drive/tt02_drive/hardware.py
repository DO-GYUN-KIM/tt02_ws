"""저수준 출력. dry_run=True면 실제 하드웨어를 건드리지 않고 값만 기록한다.

[주의] 아래 경로·주소·주파수는 9~10월 기록값을 기본값으로 넣은 것이다.
현재 Jetson 상태로 검증되지 않았으므로 파라미터 파일에서 확인 후 사용한다.
"""
import time


class JetsonSysfsPwm:
    """Jetson sysfs PWM (예: 물리 pin 33). duty는 µs 단위로 받는다."""

    def __init__(self, chip_path, freq_hz, dry_run=True, logger=None):
        self.chip_path = chip_path          # 예: /sys/class/pwm/pwmchip2/pwm0 (미확인)
        self.period_ns = int(1e9 / freq_hz)
        self.dry_run = dry_run
        self.log = logger

    def _write(self, name, value):
        if self.dry_run:
            return
        with open(f'{self.chip_path}/{name}', 'w') as f:
            f.write(str(value))

    def start(self):
        self._write('period', self.period_ns)
        self._write('enable', 1)

    def set_us(self, pulse_us):
        self._write('duty_cycle', int(pulse_us * 1000))

    def stop(self):
        self._write('enable', 0)


class Pca9685:
    """PCA9685 한 채널. smbus2 사용."""

    MODE1, PRESCALE, LED0_ON_L = 0x00, 0xFE, 0x06

    def __init__(self, bus, address, channel, freq_hz, osc_hz=25_000_000,
                 dry_run=True, logger=None):
        self.address, self.channel, self.freq = address, channel, freq_hz
        self.osc = osc_hz
        self.dry_run = dry_run
        self.log = logger
        self.bus = None
        if not dry_run:
            from smbus2 import SMBus
            self.bus = SMBus(bus)

    def start(self):
        if self.dry_run:
            return
        prescale = round(self.osc / (4096 * self.freq)) - 1
        old = self.bus.read_byte_data(self.address, self.MODE1)
        self.bus.write_byte_data(self.address, self.MODE1, (old & 0x7F) | 0x10)  # sleep
        self.bus.write_byte_data(self.address, self.PRESCALE, prescale)
        awake = old & ~0x10                                # 전원 직후 MODE1=0x11(SLEEP). 깨워야 PWM이 나온다
        self.bus.write_byte_data(self.address, self.MODE1, awake)
        time.sleep(0.005)
        self.bus.write_byte_data(self.address, self.MODE1, awake | 0xA0)  # restart + auto-inc

    def set_us(self, pulse_us):
        counts = int(round(pulse_us * self.freq * 4096 / 1e6))
        counts = max(0, min(4095, counts))
        if self.dry_run:
            return
        reg = self.LED0_ON_L + 4 * self.channel
        self.bus.write_i2c_block_data(self.address, reg, [0, 0, counts & 0xFF, counts >> 8])

    def stop(self):
        self.set_us(0)
