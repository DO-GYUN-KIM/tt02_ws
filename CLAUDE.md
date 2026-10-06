# TT-02 ROS 2 workspace — notes for Claude

Tamiya TT-02 autonomous RC car on a Jetson Orin Nano (user `KNU`, workspace `~/tt02_ws`).
Design discussion happens in the claude.ai project "TT-02"; this repo is the code source of truth.

## Hardware facts (from Sep–Oct 2026 records; re-verify on the device before relying on them)
- Steering: Jetson physical pin 33, 500 Hz, right 1345 / center 1600 / left 1840 µs.
- Throttle: PCA9685 CH0, 247 Hz, neutral 1560 µs. No encoder, open-loop throttle; fwd<->rev needs neutral.
- Pololu mux SEL: physical pin 32, 50 Hz, M(manual) 1500 / S(Jetson) 1900 µs. Selecting M is not a stop.
- Old values (throttle on pin 15, neutral 1500, receiver AUX on SEL) are outdated — do not reuse.
- Sensors: camera (model unconfirmed) + RPLIDAR C1 only. No IMU, no wheel odometry.
- Documented env: JetPack 7.2.1, Ubuntu 24.04, ROS 2 Jazzy.

## Safety rules
- `drive` must stay `dry_run: true` unless the user explicitly asks; wheels off the ground for any real PWM test.
- Before running anything that outputs PWM, check for other PWM/ROS output processes (`ps -ef | grep -Ei 'pwm|pololu|drive|teleop'`).
  Duplicate output processes are a known open problem.
- Do not change boot config, device tree, pinmux, PWM sysfs setup, or power settings without the user's explicit OK.

## Layout
See README.md. Packages: tt02_interfaces, tt02_drive, tt02_perception, tt02_lidar, tt02_control,
tt02_mission, tt02_bringup (launch + config/tt02.yaml), tt02_tools. External: sllidar_ros2 (cloned into src/, git-ignored).

## Build / run
```
source /opt/ros/jazzy/setup.bash
cd ~/tt02_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch tt02_bringup tt02.launch.py auto:=false   # sensors + drive(dry_run) + mux only
```
Values marked TODO in config are placeholders that need measurement.
