"""12-08 song4 속도 빠른 판 (tt02_mission_test mission_test.launch.py 를 그대로 쓰고 fast_song4/fast.yaml 값만 덮음). 인자는 원래 launch 와 같음."""
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "_fast_common.py")
_s = importlib.util.spec_from_file_location("t2fast_common", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)


def generate_launch_description():
    return _m.wrap("tt02_mission_test", "mission_test.launch.py")
