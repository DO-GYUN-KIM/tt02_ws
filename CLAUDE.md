# TT-02 ROS 2 workspace — notes for Claude

Tamiya TT-02 autonomous RC car on a Jetson Orin Nano (user `KNU`, workspace `~/tt02_ws`).
Design discussion happens in the claude.ai project "TT-02"; this repo is the code source of truth.

## Hardware facts (from Sep–Oct 2026 records; re-verify on the device before relying on them)
- Steering: Jetson physical pin 33, 500 Hz. Current steer table (µs<->rad) lives ONLY in src/tt02_bringup/config/vehicle.yaml (12-04: right 1335 / center 1602 / left 1860 µs). Older values (1604, 1840, 1345) are outdated. Current project status: docs/STATUS.md.
- Throttle: PCA9685 CH0, 247 Hz, neutral 1560 µs. Wheel encoder since Nov (tt02_drive encoder_node/speed_loop); fwd<->rev needs neutral.
- Pololu mux SEL: physical pin 32, 50 Hz, M(manual) 1500 / S(Jetson) 1900 µs. Selecting M is not a stop.
- Old values (throttle on pin 15, neutral 1500, receiver AUX on SEL) are outdated — do not reuse.
- Sensors: camera + RPLIDAR C1 + wheel encoder (`/encoder/hz`, enc_k0 0.000887 m/count). No IMU.
- Documented env: JetPack 7.2.1, Ubuntu 24.04, ROS 2 Jazzy.

## Safety rules
- `drive` must stay `dry_run: true` unless the user explicitly asks; wheels off the ground for any real PWM test.
- Before running anything that outputs PWM, check for other PWM/ROS output processes (`ps -ef | grep -Ei 'pwm|pololu|drive|teleop'`).
  Duplicate output processes are a known open problem.
- Do not change boot config, device tree, pinmux, PWM sysfs setup, or power settings without the user's explicit OK.

## Layout
See README.md. The code in src/ mirrors the car workspace ~/tt02_ws_song2/src (copied 2026-12-03); tt02_claude/ mirrors ~/tt02_claude (aliases.sh, tools). Active packages: tt02_drive, tt02_lane_follow, tt02_mission_test, tt02_bringup (config). Older October packages:
tt02_perception, tt02_lidar, tt02_control, tt02_mission (not used for driving now). External: sllidar_ros2 (cloned into src/, git-ignored).

## Build / run
```
source /opt/ros/jazzy/setup.bash
cd ~/tt02_ws_song2 && colcon build --symlink-install && source install/setup.bash   # car workspace; no builds while someone is driving
source ~/tt02_claude/aliases.sh
t2sens            # terminal 1: camera + encoder + LiDAR, no PWM
t2lane | t2avoid | t2park   # terminal 2: dry run (no PWM); t2PWM_* variants output real PWM, see README.md
```
Values marked TODO/[가정] in config are placeholders that need measurement.
