#!/usr/bin/env bash
# Jetson 읽기 전용 점검: numba 사용 가능 여부와 지금 회피 노드가 어떤 계획기 판을 쓰는지. 설치·변경 없음.
echo "== 주행 프로세스"; ps -ef | grep -Ei 'pwm|pololu|drive|teleop|lane|avoid' | grep -v grep || echo "(없음)"
echo "== 파이썬"; python3 --version; which python3
echo "== numpy / numba"; python3 -c "import numpy; print('numpy', numpy.__version__, numpy.__file__)"
python3 -c "import numba; print('numba', numba.__version__)" 2>&1 | tail -1
echo "== apt 후보"; apt-cache policy python3-numba 2>/dev/null | head -3
echo "== 회피 코드 위치와 numba 사용 여부"
grep -rlE "plan_E|lattice|avoid" ~/tt02_ws_song2/src --include=*.py 2>/dev/null | head -20
grep -rnE "njit|numba" ~/tt02_ws_song2/src --include=*.py 2>/dev/null | head -10 || true
echo "== 전원 모드"; nvpmodel -q 2>/dev/null | head -2
